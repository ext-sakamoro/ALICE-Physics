//! Stones to the places of a wall: six stones lying in a pile are paired with six places in a row so that the sum of
//! squared distances is the least (`assign::assign_min_sq`), held there (`Holds::form_matched`) and settle at their
//! places under their weight.
//!
//! Checked as it runs: the pairing's sum against every other pairing (720 permutations, none is less, and the ones
//! equal to it come after it in lexicographic order), and every stone at its place within 1 mm after 4 s
//! (critically damped at ω = 6 rad/s). The full oracles are `tests/analytic_assign.rs` and `tests/analytic_holds.rs`.
//!
//! ```bash
//! cargo run --example holds_form_matched
//! ```
//!
//! Author: Moroya Sakamoto

use alice_physics_core::holds::Holds;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};

const DT: f64 = 1.0 / 60.0;

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

fn sum(stones: &[Vec3Fix], places: &[Vec3Fix], p: &[usize]) -> Fix128 {
    p.iter().enumerate().fold(Fix128::ZERO, |s, (i, &j)| {
        let d = stones[i] - places[j];
        s + ((d.x * d.x + d.y * d.y) + d.z * d.z)
    })
}

fn next_permutation(p: &mut [usize]) -> bool {
    let n = p.len();
    let mut i = n - 1;
    while i > 0 && p[i - 1] >= p[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while p[j] <= p[i - 1] {
        j -= 1;
    }
    p.swap(i - 1, j);
    p[i..].reverse();
    true
}

fn main() {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: v(0.0, -9.81, 0.0),
        ..PhysicsConfig::default()
    });
    // a pile, and a wall's row of places a metre up
    let pile = [
        v(0.25, 0.0, 0.0),
        v(-0.5, 0.0, 0.5),
        v(1.0, 0.0, -0.25),
        v(-1.25, 0.0, 0.0),
        v(0.5, 0.0, 0.75),
        v(0.0, 0.0, -1.0),
    ];
    let places: Vec<Vec3Fix> = (0..6).map(|k| v(f64::from(k) - 2.5, 1.0, 2.0)).collect();
    let bodies: Vec<usize> = pile
        .iter()
        .map(|&p| w.add_body(RigidBody::new(p, Fix128::ONE)))
        .collect();
    let hands = Holds::new(&mut w);
    let pairing = hands
        .form_matched(&mut w, &bodies, &places, Fix128::from_int(6))
        .expect("six stones, six places");
    println!("pairing (stone -> place): {pairing:?}");

    let least = sum(&pile, &places, &pairing);
    let mut p: Vec<usize> = (0..6).collect();
    let mut checked = 0;
    loop {
        let s = sum(&pile, &places, &p);
        assert!(s >= least, "{p:?} sums less than the pairing");
        assert!(
            s > least || p >= pairing,
            "{p:?} ties and comes before the pairing"
        );
        checked += 1;
        if !next_permutation(&mut p) {
            break;
        }
    }
    assert_eq!(checked, 720);
    println!(
        "least sum {:.4} m², checked against {checked} pairings",
        least.to_f64()
    );

    for _ in 0..240 {
        w.step(Fix128::from_f64(DT))
            .expect("nothing in this scene is refused");
    }
    for (k, &b) in bodies.iter().enumerate() {
        let at = w.bodies[b].position;
        let to = places[pairing[k]];
        let miss = (at - to).length().to_f64();
        println!("stone {k} at place {}: {miss:.6} m away", pairing[k]);
        assert!(miss < 1e-3, "stone {k} is {miss} m from its place");
    }
}
