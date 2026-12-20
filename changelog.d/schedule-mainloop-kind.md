kind: `ScheduleSpec::mainloop`, the mainloop kind as schedule data
---
**BREAKING** `ScheduleSpec` gains `mainloop: Option<MainloopKind>` (`CpAsync`, `Tma`, `TmaPingpong`, `TmaCooperative`), and `ScheduleField::Mainloop` (name "mainloop kind") appears in `set_fields` when it is set. Data only: an emitter honours the kind or declines it by name; nothing lowers it. A stored schedule without the field loads as unset.
