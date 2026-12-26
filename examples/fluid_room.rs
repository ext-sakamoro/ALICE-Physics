//! The room a gathered block of 250 particles on a level floor takes: the most bytes held while the body is made and
//! while it is stepped 600 times, counted at the allocator, for the crate's step in doubles (`type`) and for the one in
//! fixed point with a floor of `half` metres to each side (`fixed`).
use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_f64::FluidF64;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
struct Counting;
// SAFETY: every call goes to the system's allocator as it came; beside it two numbers are counted
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Relaxed) + layout.size();
        MOST.fetch_max(held, Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        System.dealloc(at, layout);
    }
}
#[global_allocator]
static COUNTING: Counting = Counting;

fn report(what: &str) {
    println!(
        "ROOM {what} held {} most {} bytes",
        HELD.load(Relaxed),
        MOST.load(Relaxed)
    );
    MOST.store(HELD.load(Relaxed), Relaxed);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dt = Fix128::from_ratio(1, 60);
    let mut places: Vec<[f64; 3]> = Vec::new();
    for i in 0..250 {
        let at = [i % 5, i / 25, i / 5 % 5].map(|n| f64::from(n) * 0.053);
        places.push([at[0], at[1] + 0.03, at[2]]);
    }
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let config: FluidConfig = FluidF64::config();
    report("before");
    match &args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["type"] => {
            let speeds = vec![[0.0; 3]; 250];
            let mut body = FluidF64::new(&config, &floor, Fix128::ZERO, &places, &speeds)
                .expect("a body this law takes");
            report("type made");
            for _ in 0..600 {
                body.step(dt).expect("nothing refused");
            }
            report("type 600 steps");
            println!("END {:?}", body.places()[0]);
        }
        ["fixed", half] => {
            let half: i64 = half.parse().expect("whole metres");
            let side = Fix128::from_int(half);
            let three = Fix128::from_ratio(159, 1000);
            let fix = |p: &[f64; 3]| {
                Vec3Fix::new(
                    Fix128::from_f64(p[0]),
                    Fix128::from_f64(p[1]),
                    Fix128::from_f64(p[2]),
                )
            };
            let mut body = Fluid::new(places.iter().map(fix).collect(), config)
                .with_sdf_body(
                    floor,
                    Vec3Fix::new(-side, -three, -side),
                    Vec3Fix::new(side, three, side),
                )
                .expect("a field without walls");
            report("fixed made");
            for _ in 0..60 {
                body.step(dt).expect("no walls");
            }
            report("fixed 60 steps");
            println!("END {:?}", body.positions[0].y.to_f64());
        }
        _ => panic!("type, or fixed and whole metres"),
    }
}
