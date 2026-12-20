// SPDX-License-Identifier: MIT OR Apache-2.0
//! The mainloop kind as schedule data (CUTLASS 54). Data only: it names a kind an emitter honours or declines by name.

use unpopped::schedule::{MainloopKind, ScheduleField, ScheduleSpec, check_schedule};

fn spec(kind: MainloopKind) -> ScheduleSpec {
    ScheduleSpec {
        mainloop: Some(kind),
        ..ScheduleSpec::default()
    }
}

#[test]
fn a_mainloop_kind_is_a_set_field_named_for_declines() {
    for kind in [
        MainloopKind::CpAsync,
        MainloopKind::Tma,
        MainloopKind::TmaPingpong,
        MainloopKind::TmaCooperative,
    ] {
        let s = spec(kind);
        assert_eq!(s.set_fields(), vec![ScheduleField::Mainloop]);
        assert_eq!(check_schedule(&s), Ok(()));
    }
    assert_eq!(ScheduleField::Mainloop.name(), "mainloop kind");
    assert!(ScheduleSpec::default().set_fields().is_empty());
}

#[test]
fn a_stored_schedule_without_a_mainloop_still_loads_and_the_kind_round_trips() {
    let s: ScheduleSpec = serde_json::from_str("{}").unwrap();
    assert_eq!(s.mainloop, None);
    for kind in [MainloopKind::CpAsync, MainloopKind::TmaPingpong] {
        let t = spec(kind);
        let back: ScheduleSpec = serde_json::from_str(&serde_json::to_string(&t).unwrap()).unwrap();
        assert_eq!(back, t);
    }
}

#[test]
fn two_kinds_are_two_schedules() {
    assert_ne!(spec(MainloopKind::Tma), spec(MainloopKind::TmaPingpong));
}
