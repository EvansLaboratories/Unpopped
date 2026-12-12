#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Run the local gate under a machine-wide lock of TWO slots, never two gates in one worktree, FIRST COME FIRST SERVED.
# usage: tools/gate-locked.sh [gate.sh arguments]      run the gate when it is this caller's turn
#        tools/gate-locked.sh --status                 print the holders and the queue, take nothing
#
# A slot is an atomic `mkdir` (no flock in Git Bash) with an `owner` file (pid, worktree, start epoch). Slot 1 is $GATE_LOCK_DIR
# (default C:/cb/gate.lock, the path older copies of this script use, so they take part, in slot 1 only), slot N is <that>.N;
# GATE_SLOTS (default 2) sets how many. A slot is STALE, and taken over, when its owner pid is dead or it is older than 3 h
# (GATE_STALE_SECS). The head of the queue waits while a running gate holds its own worktree (they would share ws.log, cpuc.log and
# the build directory), even with a slot free; the callers behind it wait with it, so the order stays the order of arrival.
#
# The queue: every caller first takes a TICKET, an atomic `mkdir $GATE_QUEUE_DIR/<13-digit epoch ms>-<pid>-<worktree>` (default
# C:/cb/gate-queue), and only the lowest LIVE ticket may try the lock, so the order is the order of arrival (the old 30 s poll gave the
# lock to whoever polled first, and a waiter could starve for hours). A ticket is DEAD when its pid is dead (the same `kill -0` the
# stale-lock rule uses: every pid here is an MSYS pid of one of these scripts) or when its heartbeat (touched every poll) is older than
# GATE_TICKET_TTL (default 3 h); the next poller removes a dead ticket and says so, so a crashed waiter cannot block the line. A caller
# drops its ticket when it takes the lock, and on exit, interrupt and termination.
LOCK="${GATE_LOCK_DIR:-C:/cb/gate.lock}"
SLOTS="${GATE_SLOTS:-2}"
QUEUE="${GATE_QUEUE_DIR:-C:/cb/gate-queue}"
WAIT="${GATE_WAIT_SECS:-30}"
STALE="${GATE_STALE_SECS:-10800}"
TTL="${GATE_TICKET_TTL:-10800}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CMD="${GATE_CMD:-bash \"$HERE/gate.sh\" \"\$@\"}"

# the live tickets, oldest first (one name per line); a dead ticket is removed with a log line
live_tickets() {
  local t pid hb now
  now=$(date +%s)
  for t in $(ls -1 "$QUEUE" 2>/dev/null | sort); do
    pid=$(echo "$t" | cut -d- -f2)
    hb=$(cat "$QUEUE/$t/hb" 2>/dev/null || echo 0)
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "gate-locked: removed a dead ticket $t (pid $pid is dead)" >&2; rm -rf "${QUEUE:?}/$t"
    elif [ $((now - hb)) -gt "$TTL" ]; then
      echo "gate-locked: removed a stale ticket $t (no heartbeat for more than ${TTL}s)" >&2; rm -rf "${QUEUE:?}/$t"
    else
      echo "$t"
    fi
  done
}

slot_dirs() {
  local i
  echo "$LOCK"
  for ((i = 2; i <= SLOTS; i++)); do echo "$LOCK.$i"; done
}
# one name for one worktree, however it was spelled (C:/x, /c/x, a subdirectory, another letter case)
wtkey() {
  local d
  d=$(git -C "$1" rev-parse --show-toplevel 2>/dev/null) || d="$1"
  d=$(cd "$d" 2>/dev/null && pwd) || d="$1"
  echo "${d,,}"
}
# remove the slot "$1" when its owner is gone or too old
sweep() {
  local opid ostart
  [ -d "$1" ] || return 0
  opid=$(sed -n 1p "$1/owner" 2>/dev/null)
  if [ -z "$opid" ]; then
    # the owner file is written a moment after mkdir: give a creator a few seconds, then call it stale
    sleep 3
    [ -z "$(sed -n 1p "$1/owner" 2>/dev/null)" ] && { echo "gate-locked: stale lock (no owner), taking over"; rm -rf "${1:?}"; }
    return 0
  fi
  if ! kill -0 "$opid" 2>/dev/null; then echo "gate-locked: stale lock (owner pid $opid is dead), taking over"; rm -rf "${1:?}"; return 0; fi
  ostart=$(sed -n 3p "$1/owner" 2>/dev/null)
  if [ -n "$ostart" ] && [ $(($(date +%s) - ostart)) -gt "$STALE" ]; then echo "gate-locked: stale lock (owner $opid older than ${STALE}s), taking over"; rm -rf "${1:?}"; fi
}

if [ "$1" = "--status" ]; then
  held=0
  for s in $(slot_dirs); do
    [ -d "$s" ] || continue
    held=1
    echo "holder: pid $(sed -n 1p "$s/owner" 2>/dev/null), $(sed -n 2p "$s/owner" 2>/dev/null), running $(( $(date +%s) - $(sed -n 3p "$s/owner" 2>/dev/null || echo 0) ))s"
  done
  [ "$held" = 1 ] || echo "holder: none"
  mkdir -p "$QUEUE"
  q=$(live_tickets); n=0
  echo "queue: $(echo "$q" | grep -c .) waiting"
  for t in $q; do n=$((n + 1)); echo "  $n. $t"; done
  exit 0
fi

mkdir -p "$(dirname "$LOCK")" "$QUEUE"
# the worktree named on the command line (`--worktree X`) or the current directory, as a short file-name-safe label
WT="$PWD"; prev=""
for a in "$@"; do [ "$prev" = "--worktree" ] && WT="$a"; prev="$a"; done
WTABS=$(cd "$WT" 2>/dev/null && pwd || echo "$WT")
WTKEY=$(wtkey "$WT")
LABEL=$(basename "$WT" | tr -c 'A-Za-z0-9._\n' '_' | cut -c1-40)
TICKET="$(date +%s%3N)-$$-$LABEL"

release() {
  rm -rf "${QUEUE:?}/${TICKET:?}"
  local s
  for s in $(slot_dirs); do
    if [ "$(sed -n 1p "$s/owner" 2>/dev/null)" = "$$" ]; then rm -rf "${s:?}"; fi
  done
}
trap release EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# an unusable queue directory (missing, unwritable, or the ticket cannot be made) means NO QUEUE, never "blocked": the caller then
# races for the lock as the old protocol did
HAVE_TICKET=0
if mkdir "$QUEUE/$TICKET" 2>/dev/null; then HAVE_TICKET=1; date +%s > "$QUEUE/$TICKET/hb"; fi

while :; do
  first="$TICKET"
  if [ "$HAVE_TICKET" = 1 ] && [ -d "$QUEUE/$TICKET" ]; then
    date +%s > "$QUEUE/$TICKET/hb"
    live=$(live_tickets)
    # an unreadable listing is "no queue" too
    first=$(echo "$live" | head -n1); [ -n "$first" ] || first="$TICKET"
  fi
  if [ "$first" != "$TICKET" ]; then
    pos=$(echo "$live" | grep -n -x -F "$TICKET" | cut -d: -f1)
    echo "gate-locked: waiting in the queue, position ${pos:-?} of $(echo "$live" | grep -c .), ahead: $first, checking again in ${WAIT}s"
    sleep "$WAIT"; continue
  fi
  # our turn at the head of the line: clear stale slots, then take a free one unless this worktree already runs a gate
  for s in $(slot_dirs); do sweep "$s"; done
  got=""; busy=""; holders=""
  for s in $(slot_dirs); do
    [ -d "$s" ] || continue
    opid=$(sed -n 1p "$s/owner" 2>/dev/null); owt=$(sed -n 2p "$s/owner" 2>/dev/null)
    holders="${holders:+$holders, }pid $opid ($owt)"
    [ -n "$owt" ] && [ "$(wtkey "$owt")" = "$WTKEY" ] && busy="$opid"
  done
  if [ -z "$busy" ]; then
    for s in $(slot_dirs); do
      if mkdir "$s" 2>/dev/null; then got="$s"; break; fi
    done
  fi
  [ -n "$got" ] && break
  why="waiting for the gate lock held by $holders"
  [ -n "$busy" ] && why="waiting for the gate lock: this worktree already runs a gate (pid $busy)"
  echo "gate-locked: $why, next in the queue, checking again in ${WAIT}s"
  sleep "$WAIT"
done
printf '%s\n%s\n%s\n' "$$" "$WTABS" "$(date +%s)" > "$got/owner"
rm -rf "${QUEUE:?}/${TICKET:?}"
echo "gate-locked: lock taken by pid $$ at $(date +%H:%M:%S)"
bash -c "$CMD" _ "$@"
rc=$?
echo "gate-locked: released at $(date +%H:%M:%S), exit $rc"
exit $rc
