//! Time of one step of a bimetal strip (`bimetal_strip::BimetalStripParticipant`) in a world of
//! its own, by the number of elements, with shut and with held ends, in still air and with a loss
//! that sets the step, and the time of its shape, which is worked out outside the steps.
//!
//! No two temperatures beside each other are equal, so heat flows between all elements.
//!
//! Run: `cargo run --release --example bimetal_strip_step_time`

use alice_physics_core::bimetal_strip::{BimetalStripConfig, BimetalStripParticipant, StripLayer};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};
use std::time::Instant;

/// World steps timed in each scene
const STEPS: usize = 400;

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

/// Sorted times: the median and the 95th percentile.
fn middle_and_high(mut times: Vec<f64>) -> (f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[times.len() * 95 / 100])
}

/// Time one scene: steps of the strip in a world step, whether its ends are held, and the loss.
fn scene(
    name: &str,
    elements: usize,
    (each, held, loss): (i64, bool, i64),
) -> Result<(), Box<dyn std::error::Error>> {
    let int = Fix128::from_int;
    let layer = |expansion: i64, conductivity: i64| StripLayer {
        thickness: Fix128::from_ratio(5, 10_000),
        modulus: int(150_000_000_000),
        expansion: Fix128::from_ratio(expansion, 1_000_000),
        conductivity: int(conductivity),
        capacity: int(3_500_000),
    };
    let strip = BimetalStripParticipant::new(&BimetalStripConfig {
        layers: [layer(12, 50), layer(19, 110)],
        length: Fix128::from_ratio(1, 10),
        coil: Fix128::from_ratio(7, 3),
        loss: int(loss),
        bonded_at: int(20),
        air: Fix128::from_ratio(-50, 3),
        pace: Fix128::ONE,
        ends: if held {
            [
                Some(Fix128::from_ratio(1000, 7)),
                Some(Fix128::from_ratio(-200, 7)),
            ]
        } else {
            [None; 2]
        },
        temperatures: (0..elements)
            .map(|i| Fix128::from_ratio((i as i64 * 7 + 3) % 11 * 40, 3))
            .collect(),
    })?;
    let mut drawn = Vec::with_capacity(STEPS);
    let mut turned = Fix128::ZERO;
    for _ in 0..STEPS {
        let start = now();
        let shape = strip.shape();
        drawn.push((now() - start).as_secs_f64() * 1e6);
        turned = shape.last().ok_or("a shape without points")?.angle;
    }
    if turned.is_zero() {
        return Err("the strip did not bend".into());
    }
    let h = strip.step_length() * int(each);
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let index = world
        .add_participant_typed(strip)
        .map_err(|e| format!("register: {e:?}"))?;
    let mut times = Vec::with_capacity(STEPS);
    for _ in 0..STEPS {
        let start = now();
        world.step(h).map_err(|e| format!("step: {e:?}"))?;
        times.push((now() - start).as_secs_f64() * 1e6 / each as f64);
    }
    let steps = world
        .with_participant_mut::<BimetalStripParticipant, _>(index, |b| b.steps())
        .map_err(|e| format!("{e:?}"))?;
    if steps != STEPS as u64 * each as u64 {
        return Err(format!("{elements} elements took {steps} steps").into());
    }
    let ((median, p95), (shape, shape_p95)) = (middle_and_high(times), middle_and_high(drawn));
    println!(
        "{name}|elements={elements}|each={each}|held={held}|loss={loss}|median={median:.3}|p95={p95:.3}|shape={shape:.2}|shape_p95={shape_p95:.2}"
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut refused = 0;
    // the last three are not for the fit: they show whether it holds for other sizes
    for (name, elements) in [
        ("STRIP", 8_usize),
        ("STRIP", 16),
        ("STRIP", 32),
        ("STRIP", 64),
        ("STRIP", 128),
        ("STRIP", 256),
        ("STRIP-OTHER", 12),
        ("STRIP-OTHER", 48),
        ("STRIP-OTHER", 200),
    ] {
        for one in [
            (1_i64, false, 10_i64),
            (1, true, 10),
            (10, false, 10),
            (10, true, 10),
            (50, false, 10),
            (50, true, 10),
            (50, true, 0),
            (50, true, 4000),
        ] {
            // a scene that fails is named, and the others are still measured
            if let Err(why) = scene(name, elements, one) {
                println!("REFUSED|{name}|{elements}|{one:?}|{why}");
                refused += 1;
            }
        }
    }
    if refused > 0 {
        return Err(format!("{refused} scenes were not measured").into());
    }
    Ok(())
}
