//! Writes the two stored states of `tests/world_snapshot_xv_b79b260a.rs`.
#[path = "xv_b79b260a_scene.rs"]
mod scene;
use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::{PhysicsWorld, PHYSICS_SEMANTICS_ID};
use scene::{AFTER, BEFORE};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn report(w: &PhysicsWorld, step: usize) {
    let s = w.participant_state(0).expect("the fluid");
    let p = FluidParticipant::particles(&s).expect("particles");
    let low = p.iter().map(|q| q.0.y.to_f64()).fold(f64::MAX, f64::min);
    let to_bodies: Vec<f64> = (0..3)
        .map(|k| {
            let at = 20 + 48 * 3 + 16 * k;
            i64::from_le_bytes(s[at..at + 8].try_into().unwrap()) as f64
                + u64::from_le_bytes(s[at + 8..at + 16].try_into().unwrap()) as f64 / 2f64.powi(64)
        })
        .collect();
    println!(
        "step {step} lowest {low:.4} ball {:.4} to_bodies {to_bodies:?} sphere {:.4} fault {:?}",
        w.bodies[11].position.y.to_f64(),
        w.bodies[1].position.y.to_f64(),
        w.fault()
    );
}
fn main() {
    let mut w = scene::scene();
    println!("semantics {}", hex(&PHYSICS_SEMANTICS_ID));
    println!("law {}", hex(&w.law_id(&PHYSICS_SEMANTICS_ID)));
    for k in 0..BEFORE + AFTER {
        if k == BEFORE {
            std::fs::write("a.bin", w.snapshot_world()).expect("a.bin");
        }
        report(&w, k);
        assert_eq!(w.step(scene::dt()), Ok(()));
    }
    report(&w, BEFORE + AFTER);
    std::fs::write("b.bin", w.snapshot_world()).expect("b.bin");
}
