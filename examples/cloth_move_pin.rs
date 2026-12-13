//! A pinned corner carried along a path with `Cloth::move_pin`: each frame the corner is
//! given its next point as the pin's target, the step takes it there, and the record of
//! targets is cleared by the step. Beside it a twin whose corner is written to the same
//! points directly: the step does not read the targets yet, so both end on the same bits.
//! A third twin moves its corner with `Cloth::teleport_pins` (no swept path); the count of
//! such moves is in `SelfContactStats::pin_teleports`.
//!
//!     cargo run --release --example cloth_move_pin
//!
//! Author: Moroya Sakamoto

use alice_physics_core::cloth::Cloth;
use alice_physics_core::{Fix128, Vec3Fix};

fn sheet() -> Cloth {
    let one = Fix128::ONE;
    let mut c = Cloth::new_grid(Vec3Fix::ZERO, one, one, 5, 5, Fix128::from_ratio(1, 10));
    c.config.gravity = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-98, 10), Fix128::ZERO);
    c.pin(0);
    c.pin(4);
    c
}

fn main() {
    let dt = Fix128::from_ratio(1, 60);
    let (mut moved, mut written, mut teleported) = (sheet(), sheet(), sheet());
    let start = moved.positions[4];
    let step = Vec3Fix::new(Fix128::from_ratio(1, 100), Fix128::ZERO, Fix128::ZERO);
    for frame in 1..=30i64 {
        let to = start + step * Fix128::from_int(frame);
        moved.move_pin(4, to).expect("particle 4 is pinned");
        written.positions[4] = to;
        teleported.teleport_pins(&[(4, to)]);
        if frame == 1 {
            println!(
                "targets before the first step: {:?}",
                moved.pin_moves().len()
            );
        }
        moved.step(dt);
        written.step(dt);
        teleported.step(dt);
        assert!(moved.pin_moves().is_empty(), "the step clears the targets");
    }
    println!(
        "corner after 30 frames: x = {:.4} (start {:.4})",
        moved.positions[4].x.to_f64(),
        start.x.to_f64()
    );
    println!(
        "middle of the sheet: y = {:.6}",
        moved.positions[12].y.to_f64()
    );
    println!(
        "moved and directly written end on the same bits: {}",
        moved.state_bytes() == written.state_bytes()
    );
    assert_eq!(
        teleported.self_contact_stats().pin_teleports,
        30,
        "one teleport per frame"
    );
    println!(
        "teleported twin: {} teleports, corner x = {:.4}",
        teleported.self_contact_stats().pin_teleports,
        teleported.positions[4].x.to_f64()
    );
}
