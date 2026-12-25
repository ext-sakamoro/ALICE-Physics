//! Oracles for `input_log`: a log replayed from the same first state reaches the same `state_digest` as the run it
//! came from, a code carries it whole, and what is not a code is refused without a panic.

use alice_physics_core::input_log::{InputLog, LogError, LogInput};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Blow(i16, i16),
    Rest,
}

impl LogInput for Input {
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::Blow(x, z) => {
                out.push(1);
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&z.to_le_bytes());
            }
            Self::Rest => out.push(2),
        }
    }
    fn read(bytes: &mut &[u8]) -> Option<Self> {
        let (&tag, rest) = bytes.split_first()?;
        *bytes = rest;
        match tag {
            1 => {
                if bytes.len() < 4 {
                    return None;
                }
                let x = i16::from_le_bytes([bytes[0], bytes[1]]);
                let z = i16::from_le_bytes([bytes[2], bytes[3]]);
                *bytes = &bytes[4..];
                Some(Self::Blow(x, z))
            }
            2 => Some(Self::Rest),
            _ => None,
        }
    }
}

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}
fn dt() -> Fix128 {
    fx(1.0 / 60.0)
}

fn world() -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    for k in 0..8 {
        w.add_body(RigidBody::new(
            Vec3Fix::new(fx(f64::from(k)), fx(1.0), fx(0.0)),
            Fix128::ONE,
        ));
    }
    w
}

fn apply(w: &mut PhysicsWorld, i: &Input) {
    if let Input::Blow(x, z) = *i {
        w.apply_radial_impulse(
            Vec3Fix::new(fx(f64::from(x) * 0.1), fx(0.0), fx(f64::from(z) * 0.1)),
            fx(6.0),
            fx(5.0),
        );
    }
}

fn plan() -> Vec<(u64, Input)> {
    vec![
        (0, Input::Rest),
        (5, Input::Blow(10, 3)),
        (5, Input::Blow(-4, 7)),
        (40, Input::Rest),
        (300, Input::Blow(30, -30)),
    ]
}

/// The run itself, input by input, as it happened
fn live() -> ([u8; 32], InputLog<Input>) {
    let mut w = world();
    let mut log = InputLog::new();
    let inputs = plan();
    let mut next = 0;
    for step in 0..360u64 {
        while next < inputs.len() && inputs[next].0 == step {
            apply(&mut w, &inputs[next].1);
            log.record(step, inputs[next].1).expect("in order");
            next += 1;
        }
        w.step(dt()).expect("nothing in this scene is refused");
    }
    (w.state_digest(), log)
}

#[test]
fn a_replay_reaches_the_digest_of_the_run_it_came_from() {
    let (want, log) = live();
    let mut w = world();
    log.replay(&mut w, 360, dt(), apply)
        .expect("nothing in this scene is refused");
    assert_eq!(w.state_digest(), want);
}

#[test]
fn without_the_inputs_the_digest_is_another() {
    let (want, _) = live();
    let mut w = world();
    InputLog::<Input>::new()
        .replay(&mut w, 360, dt(), apply)
        .expect("nothing in this scene is refused");
    assert_ne!(w.state_digest(), want);
    // and one input changed
    let mut other = InputLog::new();
    other.record(5, Input::Blow(11, 3)).expect("in order");
    let mut w = world();
    other
        .replay(&mut w, 360, dt(), apply)
        .expect("nothing in this scene is refused");
    assert_ne!(w.state_digest(), want);
}

#[test]
fn an_input_after_the_last_step_is_given_after_it() {
    let mut log = InputLog::new();
    log.record(10, Input::Blow(1, 0)).expect("in order");
    let mut w = world();
    let mut given = 0;
    log.replay(&mut w, 3, dt(), |_, _| given += 1)
        .expect("nothing in this scene is refused");
    assert_eq!(given, 1);
    // the last step was the third: the input did not run a step more
    let mut plain = world();
    for _ in 0..3 {
        plain.step(dt()).expect("nothing in this scene is refused");
    }
    assert_eq!(w.state_digest(), plain.state_digest());
}

#[test]
fn a_step_before_the_last_is_refused() {
    let mut log = InputLog::new();
    log.record(5, Input::Rest).expect("first");
    log.record(5, Input::Rest).expect("same step");
    assert_eq!(log.record(4, Input::Rest), Err(LogError::Backwards));
    assert_eq!(log.entries().len(), 2);
}

#[test]
fn a_code_carries_the_log_and_the_digest_and_replays_to_the_same_bits() {
    let (want, log) = live();
    let code = log.to_code(&want);
    assert!(
        code.bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "{code}"
    );
    let (head, back) = InputLog::<Input>::from_code(&code).expect("a code");
    assert_eq!(head, [want[0], want[1], want[2], want[3]]);
    assert_eq!(back, log);
    let mut w = world();
    back.replay(&mut w, 360, dt(), apply)
        .expect("nothing in this scene is refused");
    assert_eq!(w.state_digest(), want);
}

#[test]
fn an_empty_log_has_a_code_too() {
    let log = InputLog::<Input>::new();
    let code = log.to_code(&[7; 32]);
    let (head, back) = InputLog::<Input>::from_code(&code).expect("a code");
    assert_eq!(head, [7; 4]);
    assert_eq!(back.entries().len(), 0);
}

#[test]
fn large_steps_survive_a_code() {
    let mut log = InputLog::new();
    log.record(u64::from(u32::MAX) + 5, Input::Rest)
        .expect("in order");
    log.record(u64::MAX, Input::Blow(-1, 1)).expect("in order");
    let (_, back) = InputLog::<Input>::from_code(&log.to_code(&[0; 32])).expect("a code");
    assert_eq!(back, log);
}

#[test]
fn what_is_not_a_code_is_refused() {
    let (want, log) = live();
    let good = log.to_code(&want);
    for bad in [
        "",
        "-",
        "abc",
        "not a code",
        "zzzzzzzz-!!!!",
        "aaaaaaa-AAAA",
        "gggggggg-AAAA",
        "aaaaaaaa",
    ] {
        assert_eq!(
            InputLog::<Input>::from_code(bad),
            Err(LogError::NotACode),
            "{bad:?}"
        );
    }
    // cut off anywhere it must be either refused or a shorter log, and never panic
    for k in 0..good.len() {
        let _ = InputLog::<Input>::from_code(&good[..k]);
    }
    // bytes that say a step far past the end of a u64
    let huge = format!("{}-{}", "00000000", "_".repeat(40));
    assert_eq!(InputLog::<Input>::from_code(&huge), Err(LogError::NotACode));
    // the steps of a code can only go forward, so one that overflows is refused
    let mut log = InputLog::new();
    log.record(u64::MAX, Input::Rest).expect("in order");
    log.record(u64::MAX, Input::Rest).expect("in order");
    let (_, back) = InputLog::<Input>::from_code(&log.to_code(&[0; 32])).expect("a code");
    assert_eq!(back.entries().len(), 2);
}

#[test]
fn bytes_are_an_input_and_a_code_carries_them() {
    let mut log = InputLog::<Vec<u8>>::new();
    log.record(3, vec![1, 2, 3]).expect("in order");
    log.record(9, Vec::new()).expect("in order");
    log.record(9, vec![0xAB; 300]).expect("in order");
    let (_, back) = InputLog::<Vec<u8>>::from_code(&log.to_code(&[0; 32])).expect("a code");
    assert_eq!(back, log);
    // a length past the end of the bytes
    let code = format!("00000000-{}", letters(&[0, 200, 1, 1, 2]));
    assert_eq!(
        InputLog::<Vec<u8>>::from_code(&code),
        Err(LogError::NotACode)
    );
    // a length that does not fit
    let mut long = vec![0];
    long.extend_from_slice(&[0xff; 12]);
    let code = format!("00000000-{}", letters(&long));
    assert_eq!(
        InputLog::<Vec<u8>>::from_code(&code),
        Err(LogError::NotACode)
    );
}

/// Raw bytes as the letters of a code, written apart from the code's own writer
fn letters(bytes: &[u8]) -> String {
    const L: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = c.iter().fold(0u32, |n, b| (n << 8) | u32::from(*b)) << (8 * (3 - c.len()));
        for k in 0..=c.len() {
            out.push(char::from(L[((n >> (18 - 6 * k)) & 63) as usize]));
        }
    }
    out
}

#[test]
fn steps_that_run_past_the_end_are_refused() {
    let mut b = vec![0xff; 9];
    b.push(0x01); // u64::MAX
    b.push(2);
    b.push(1); // one more
    b.push(2);
    let code = format!("00000000-{}", letters(&b));
    assert_eq!(InputLog::<Input>::from_code(&code), Err(LogError::NotACode));
    // the same bytes without the last gap are a log, so it is the sum that is refused
    let ok = format!("00000000-{}", letters(&b[..11]));
    assert_eq!(
        InputLog::<Input>::from_code(&ok)
            .expect("a code")
            .1
            .entries()
            .len(),
        1
    );
}

#[test]
fn a_letter_alone_at_the_end_is_refused() {
    assert_eq!(
        InputLog::<Input>::from_code("00000000-A"),
        Err(LogError::NotACode)
    );
    let log = InputLog::<Input>::new();
    assert!(InputLog::<Input>::from_code(&log.to_code(&[0; 32])).is_ok());
}

// ── The second form: what a code is replayed against (generation, first state, steps) ───────────────────────────

use alice_physics_core::input_log::{Coded, ReplayBudget, ReplayError, ReplayHeader, Verdict};

const STEPS: u64 = 360;

fn budget() -> ReplayBudget {
    ReplayBudget { max_steps: STEPS }
}

/// The live run's header and log, its header made from a fresh first state
fn live_v2() -> (ReplayHeader, InputLog<Input>) {
    let (reached, log) = live();
    (ReplayHeader::of(&world(), dt(), STEPS, &reached), log)
}

#[test]
fn a_second_form_code_carries_every_field_and_the_log() {
    let (header, log) = live_v2();
    let code = log.to_code_v2(&header);
    assert!(code.starts_with("v2."), "{code}");
    let (coded, back) = InputLog::<Input>::from_code_any(&code).expect("a code");
    assert_eq!(coded, Coded::V2(header));
    assert_eq!(back, log);
    // every field takes part: a code with one field changed reads back with that field changed
    let other = ReplayHeader {
        steps: header.steps + 1,
        ..header
    };
    let (coded, _) = InputLog::<Input>::from_code_any(&log.to_code_v2(&other)).expect("a code");
    assert_eq!(coded, Coded::V2(other));
}

#[test]
fn a_first_form_code_reads_as_the_first_form() {
    // written by the first form before the second existed: digest head de ad be ef, one rest at step 3
    let (coded, log) = InputLog::<Input>::from_code_any("deadbeef-AwI").expect("a code");
    assert_eq!(
        coded,
        Coded::V1 {
            reached: [0xde, 0xad, 0xbe, 0xef]
        }
    );
    assert_eq!(log.entries(), &[(3, Input::Rest)]);
    let mut one = InputLog::new();
    one.record(3, Input::Rest).expect("in order");
    let mut d = [0u8; 32];
    d[..4].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
    assert_eq!(one.to_code(&d), "deadbeef-AwI");
}

#[test]
fn a_checked_replay_from_the_same_first_state_is_the_same() {
    let (header, log) = live_v2();
    let mut w = world();
    assert_eq!(
        log.replay_checked(&mut w, &header, dt(), budget(), apply),
        Ok(Verdict::Same)
    );
}

#[test]
fn one_changed_input_is_diverged() {
    let (header, _) = live_v2();
    let mut other = InputLog::new();
    for (step, input) in plan() {
        let input = if input == Input::Blow(10, 3) {
            Input::Blow(11, 3)
        } else {
            input
        };
        other.record(step, input).expect("in order");
    }
    let mut w = world();
    assert_eq!(
        other.replay_checked(&mut w, &header, dt(), budget(), apply),
        Ok(Verdict::Diverged)
    );
}

/// A world with other rules (one more solver iteration) is another generation, and no step runs
#[test]
fn other_rules_are_another_generation_and_no_step_runs() {
    let (header, log) = live_v2();
    let mut w = PhysicsWorld::new(PhysicsConfig {
        iterations: PhysicsConfig::default().iterations + 1,
        ..PhysicsConfig::default()
    });
    for k in 0..8 {
        w.add_body(RigidBody::new(
            Vec3Fix::new(fx(f64::from(k)), fx(1.0), fx(0.0)),
            Fix128::ONE,
        ));
    }
    let before = w.state_digest();
    let mut given = 0;
    assert_eq!(
        log.replay_checked(&mut w, &header, dt(), budget(), |_, _| given += 1),
        Ok(Verdict::OtherGeneration)
    );
    assert_eq!(w.state_digest(), before);
    assert_eq!(given, 0);
}

/// A step length one raw unit longer is another generation
#[test]
fn a_step_length_one_unit_longer_is_another_generation() {
    let (header, log) = live_v2();
    let longer = Fix128::from_raw(dt().hi, dt().lo.wrapping_add(1));
    assert_ne!(longer, dt());
    let mut w = world();
    assert_eq!(
        log.replay_checked(&mut w, &header, longer, budget(), apply),
        Ok(Verdict::OtherGeneration)
    );
    assert_ne!(
        ReplayHeader::generation_of(&world(), longer),
        ReplayHeader::generation_of(&world(), dt())
    );
}

/// Same rules, one body moved by one raw unit: another first state, and no step runs
#[test]
fn a_moved_body_is_another_first_state_and_no_step_runs() {
    let (header, log) = live_v2();
    let mut w = world();
    let x = w.bodies[0].position.x;
    w.bodies[0].position.x = Fix128::from_raw(x.hi, x.lo.wrapping_add(1));
    let before = w.state_digest();
    assert_eq!(
        log.replay_checked(&mut w, &header, dt(), budget(), apply),
        Ok(Verdict::FirstStateDiffers)
    );
    assert_eq!(w.state_digest(), before);
}

/// The generation is compared before the first state: both differing reads as another generation
#[test]
fn the_generation_is_compared_before_the_first_state() {
    let (header, log) = live_v2();
    let other = ReplayHeader {
        generation: [header.generation[0] ^ 1, 0, 0, 0],
        first: [header.first[0] ^ 1, 0, 0, 0],
        ..header
    };
    let mut w = world();
    assert_eq!(
        log.replay_checked(&mut w, &other, dt(), budget(), apply),
        Ok(Verdict::OtherGeneration)
    );
}

#[test]
fn a_code_past_the_budget_is_refused_before_anything_runs() {
    let (header, log) = live_v2();
    let tight = ReplayBudget {
        max_steps: STEPS - 1,
    };
    let mut w = world();
    let before = w.state_digest();
    assert_eq!(
        log.replay_checked(&mut w, &header, dt(), tight, apply),
        Err(ReplayError::OverBudget {
            steps: STEPS,
            max: STEPS - 1
        })
    );
    assert_eq!(w.state_digest(), before);
    assert_eq!(
        log.replay_v1_checked(&mut w, STEPS, header.reached, dt(), tight, apply),
        Err(ReplayError::OverBudget {
            steps: STEPS,
            max: STEPS - 1
        })
    );
    assert_eq!(w.state_digest(), before);
}

#[test]
fn a_first_form_code_is_the_same_or_cannot_tell() {
    let (header, log) = live_v2();
    let mut w = world();
    assert_eq!(
        log.replay_v1_checked(&mut w, STEPS, header.reached, dt(), budget(), apply),
        Ok(Verdict::Same)
    );
    let mut w = world();
    let wrong = [
        header.reached[0] ^ 1,
        header.reached[1],
        header.reached[2],
        header.reached[3],
    ];
    assert_eq!(
        log.replay_v1_checked(&mut w, STEPS, wrong, dt(), budget(), apply),
        Ok(Verdict::V1CannotTell)
    );
}

#[test]
fn what_is_not_a_second_form_code_is_refused() {
    let (header, log) = live_v2();
    let good = log.to_code_v2(&header);
    let body = good.split_once('-').expect("a body").1;
    let g = |h: &str| format!("{h}-{body}");
    for bad in [
        g("v2."),
        g("v2.0011223"),
        g("v2.00112233.44556677.360"),
        g("v2.00112233.44556677.360.8899aabb.00"),
        g("v2.0011223x.44556677.360.8899aabb"),
        g("v2.00112233.4455667X.360.8899aabb"),
        g("v2.00112233.44556677.0360.8899aabb"),
        g("v2.00112233.44556677.+360.8899aabb"),
        g("v2.00112233.44556677..8899aabb"),
        g("v2.00112233.44556677.18446744073709551616.8899aabb"),
        g("v2.00112233.44556677.360.8899AABB"),
        "v2.00112233.44556677.360.8899aabb".to_string(),
    ] {
        assert_eq!(
            InputLog::<Input>::from_code_any(&bad),
            Err(LogError::NotACode),
            "{bad}"
        );
    }
    // the largest step count reads back
    let max = ReplayHeader {
        steps: u64::MAX,
        ..header
    };
    let (coded, _) = InputLog::<Input>::from_code_any(&log.to_code_v2(&max)).expect("a code");
    assert_eq!(coded, Coded::V2(max));
}

/// The generation of a fixed world and step length: pins the bytes the hash reads and their order
// recorded from CI under PHYSICS_SEMANTICS_ID 12b69825… (x86_64 / arm64 Linux, the same on every job)
// re-pinned under PHYSICS_SEMANTICS_ID 0cbaea9d… (942b47c5, the try_step entries removed) and world snapshot version 12 (ff017ecf, a cloth's constraint rest values): the identifier and the version in the header moved; the same tree with the identifier set back to 12b69825…, WORLD_SNAPSHOT_VERSION to 11 and no appended rest lists gives the previous pin bit for bit
// re-pinned under PHYSICS_SEMANTICS_ID da946cdb… (the mpm2d walls pin added and the fluid pbf pin re-recorded): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID 9008e203… (the Law output pin binding_api added; no stepped bit moved): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID bdb72ddc… (the pin fluid friction added): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID 40110118… (the pin held drops added): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID 2529705a… (the pin fluid pair balance added, the pin law output: binding_api moved): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID e91ee3f1… (the pin fluid ground resistance added): the identifier in the header moved, nothing else
const GENERATION_OF_THE_TEST_WORLD: [u8; 4] = [103, 225, 68, 34];

#[test]
fn the_generation_of_a_fixed_world_is_pinned() {
    let g = ReplayHeader::generation_of(&world(), dt());
    println!("generation of the test world: {g:02x?}");
    assert_eq!(g, GENERATION_OF_THE_TEST_WORLD);
}
