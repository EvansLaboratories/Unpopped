// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pipeline role, scope and quit as schedule data, and the `PipelineState` value (CUDA 26, Mojo 35). Data only: nothing here
//! waits, signals or runs.

use unpopped::schedule::{
    PipelineQuit, PipelineRole, PipelineScope, PipelineSpec, PipelineState, ScheduleError,
    ScheduleField, ScheduleSpec, check_schedule,
};

fn spec(role: PipelineRole, quit: PipelineQuit) -> ScheduleSpec {
    ScheduleSpec {
        pipeline: Some(PipelineSpec {
            role,
            scope: PipelineScope::Warp,
            quit,
        }),
        ..ScheduleSpec::default()
    }
}

#[test]
fn a_pipeline_part_is_a_set_field_named_for_declines() {
    let s = spec(PipelineRole::Producer, PipelineQuit::Never);
    assert_eq!(s.set_fields(), vec![ScheduleField::Pipeline]);
    assert_eq!(ScheduleField::Pipeline.name(), "pipeline role");
    assert!(ScheduleSpec::default().set_fields().is_empty());
}

#[test]
fn a_non_participant_cannot_quit_but_a_participant_can() {
    let bad = spec(PipelineRole::NonParticipant, PipelineQuit::Early);
    assert_eq!(check_schedule(&bad), Err(ScheduleError::QuitWithoutRole));
    assert_eq!(
        check_schedule(&spec(PipelineRole::NonParticipant, PipelineQuit::Never)),
        Ok(())
    );
    assert_eq!(
        check_schedule(&spec(PipelineRole::Consumer, PipelineQuit::Early)),
        Ok(())
    );
}

#[test]
fn a_stored_schedule_without_a_pipeline_still_loads() {
    let s: ScheduleSpec = serde_json::from_str("{}").unwrap();
    assert_eq!(s.pipeline, None);
    let t = spec(PipelineRole::ProducerConsumer, PipelineQuit::Early);
    let back: ScheduleSpec = serde_json::from_str(&serde_json::to_string(&t).unwrap()).unwrap();
    assert_eq!(back, t);
}

#[test]
fn state_needs_a_stage_and_starts_at_zero() {
    assert_eq!(PipelineState::new(0), None);
    let s = PipelineState::new(3).unwrap();
    assert_eq!((s.stages(), s.index(), s.phase()), (3, 0, 0));
}

#[test]
fn advance_steps_the_index_and_flips_the_phase_on_wrap() {
    let mut s = PipelineState::new(3).unwrap();
    let mut seen = Vec::new();
    for _ in 0..7 {
        seen.push((s.index(), s.phase()));
        s = s.advance();
    }
    assert_eq!(
        seen,
        [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 0)]
    );
}

#[test]
fn one_stage_flips_the_phase_every_advance() {
    let s = PipelineState::new(1).unwrap();
    assert_eq!((s.advance().index(), s.advance().phase()), (0, 1));
    assert_eq!(s.advance().advance(), s);
}
