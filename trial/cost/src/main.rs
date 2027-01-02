//! Time of one whole world step before and after the change, in one program: both libraries
//! step the same scene in turn, frame by frame, and the one that goes first changes every
//! frame. Three rounds; a scene's figure is the middle round's.
//!
//!   COST|<scene>|before=<ms>|after=<ms>|share=<after / before>|rounds=<the three shares>
//!
//! Every figure is the median over the timed frames of a round. A share above 1.1 is red.
//! Whether the step is over the limit in milliseconds (the argument) is printed beside it.

use std::time::Instant;

/// What a scene is made of.
#[derive(Clone, Copy)]
struct Scene {
    name: &'static str,
    /// Bodies along each side and up.
    side: i64,
    up: i64,
    boxes: bool,
    rebound: f64,
    /// Frames before the timed ones, and timed ones.
    settle: usize,
    timed: usize,
}

const fn scene(name: &'static str, side: i64, up: i64, boxes: bool) -> Scene {
    Scene {
        name,
        side,
        up,
        boxes,
        rebound: 0.3,
        settle: 180,
        timed: 120,
    }
}

const SCENES: [Scene; 8] = [
    scene("one ball", 1, 1, false),
    scene("column of five", 1, 5, false),
    scene("pile of 27", 3, 3, false),
    scene("pile of 125", 5, 5, false),
    scene("pile of 343", 7, 7, false),
    Scene {
        rebound: 0.0,
        ..scene("pile of 343, no rebound", 7, 7, false)
    },
    Scene {
        settle: 0,
        ..scene("pile of 343, falling", 7, 7, false)
    },
    scene("27 boxes", 3, 3, true),
];

macro_rules! library {
    ($name:ident) => {
        mod $name {
            use super::Scene;
            use $name::math::{Fix128, Vec3Fix};
            use $name::plane_collider::PlaneCollider;
            use $name::shape::Shape;
            use $name::solver::{PhysicsWorld, RigidBody, SolverConfig};
            use $name::static_collider::StaticCollider;

            fn fx(x: f64) -> Fix128 {
                Fix128::from_f64(x)
            }

            /// Bodies 1 m wide, a little apart and shifted from layer to layer, over a floor
            /// with four walls.
            pub fn world(s: Scene) -> PhysicsWorld {
                let mut w = PhysicsWorld::new(SolverConfig::default());
                let wall = 0.55 * s.side as f64 + 0.1;
                for (x, y, z, d) in [
                    (0.0, 1.0, 0.0, 0.0),
                    (1.0, 0.0, 0.0, -wall),
                    (-1.0, 0.0, 0.0, -wall),
                    (0.0, 0.0, 1.0, -wall),
                    (0.0, 0.0, -1.0, -wall),
                ] {
                    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
                        Vec3Fix::new(fx(x), fx(y), fx(z)),
                        fx(d),
                    )));
                }
                let middle = 0.5 * (s.side - 1) as f64;
                for j in 0..s.up {
                    let shift = 0.03 * (j % 3) as f64;
                    for i in 0..s.side {
                        for k in 0..s.side {
                            let at = Vec3Fix::new(
                                fx(1.05 * (i as f64 - middle) + shift),
                                fx(0.55 + 1.1 * j as f64),
                                fx(1.05 * (k as f64 - middle) - shift),
                            );
                            let mut body = RigidBody::new_dynamic(at, Fix128::ONE);
                            body.restitution = fx(s.rebound);
                            let id = w.add_body_with_radius(body, fx(0.5));
                            if s.boxes {
                                let half = Vec3Fix::new(fx(0.5), fx(0.5), fx(0.5));
                                assert!(w.set_body_shape(id, &Shape::Box { half_extents: half }));
                            }
                        }
                    }
                }
                w
            }

            pub fn step(w: &mut PhysicsWorld) {
                w.step(Fix128::from_ratio(1, 60))
                    .expect("nothing is refused");
            }
        }
    };
}

library!(before);
library!(after);

fn middle(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn timed(f: impl FnOnce()) -> f64 {
    let start = Instant::now();
    f();
    start.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let limit: f64 = std::env::args()
        .nth(1)
        .map_or(0.0, |a| a.parse().expect("ms"));
    let mut red = 0;
    for s in SCENES {
        let mut rounds = Vec::new();
        for _ in 0..3 {
            let (mut a, mut b) = (before::world(s), after::world(s));
            for _ in 0..s.settle {
                before::step(&mut a);
                after::step(&mut b);
            }
            let (mut old, mut new) = (Vec::new(), Vec::new());
            for frame in 0..s.timed {
                if frame % 2 == 0 {
                    old.push(timed(|| before::step(&mut a)));
                    new.push(timed(|| after::step(&mut b)));
                } else {
                    new.push(timed(|| after::step(&mut b)));
                    old.push(timed(|| before::step(&mut a)));
                }
            }
            let (old, new) = (middle(old), middle(new));
            rounds.push((new / old, old, new));
        }
        rounds.sort_by(|x, y| x.0.total_cmp(&y.0));
        let (share, old, new) = rounds[1];
        let over = share > 1.1;
        red += u32::from(over);
        println!(
            "COST|{}|before={old:.4}|after={new:.4}|share={share:.3}|rounds={:.3} {:.3} {:.3}|{} {limit} ms|{}",
            s.name,
            rounds[0].0,
            rounds[1].0,
            rounds[2].0,
            if new > limit { "over" } else { "within" },
            if over { "RED" } else { "ok" }
        );
    }
    println!("COST scenes {}, red {red}", SCENES.len());
    std::process::exit(i32::from(red > 0));
}
