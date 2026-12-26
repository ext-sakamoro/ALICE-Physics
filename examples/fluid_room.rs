//! The room 250 particles on a level floor take, counted at the allocator: the bytes held and the most held at once.
//!
//! `type` and a pull toward the middle (1/s^2): the crate's step in doubles, the block gathered by that pull. It comes to
//! rest, is made anew from that state, then hops, lands hard, is held at 0.5 m and let fall, four times over; every part
//! has its own most, and beside it the pairs nearer than the kernel, since the solver's room grows with them.
//! `fixed` and `half` metres: the step in fixed point with a floor of `half` metres to each side. Nothing gathers that
//! one: the block runs apart, and its room is that of the floor's map.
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

const N: usize = 250;
const DT: f64 = 1.0 / 60.0;

/// the pairs nearer than the kernel and the farthest way from the middle
fn shape(x: &[[f64; 3]]) -> (usize, f64) {
    let m = middle(x);
    let far = |a: &[f64; 3], b: &[f64; 3]| {
        let d = [0, 1, 2].map(|c| a[c] - b[c]);
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    let mut pairs = 0;
    for (i, a) in x.iter().enumerate() {
        pairs += x[i + 1..]
            .iter()
            .filter(|b| far(a, b) < 0.106 * 0.106)
            .count();
    }
    (
        pairs,
        x.iter().map(|a| far(a, &m)).fold(0.0, f64::max).sqrt(),
    )
}

fn middle(x: &[[f64; 3]]) -> [f64; 3] {
    [0, 1, 2].map(|c| x.iter().map(|p| p[c]).sum::<f64>() / x.len() as f64)
}

/// The body with what a page adds to its speeds; `dv` is made once, so nothing here takes room while it is counted
struct Pulled {
    body: FluidF64,
    pull: f64,
    dv: Vec<[f64; 3]>,
}
impl Pulled {
    /// `steps` steps, at the height `up` when there is one, up to the first touch of the floor when `touch`; reports
    fn go(&mut self, what: &str, steps: usize, up: Option<f64>, touch: bool) {
        let (mut most, mut wide) = (0, 0.0_f64);
        let mut n = 0;
        let mut flown = false;
        while n < steps {
            let (x, v) = (self.body.places(), self.body.speeds());
            let (m, u) = (middle(x), middle(v));
            let hand = up.map_or(0.0, |y| ((y - m[1]) * 45.0 - 6.7 * u[1]).clamp(-15.0, 15.0));
            let gain = [self.pull, 0.55 * self.pull, self.pull];
            for (dv, (x, v)) in self.dv.iter_mut().zip(x.iter().zip(v)) {
                *dv = [0, 1, 2].map(|c| {
                    let a = (m[c] - x[c]) * gain[c] + if c == 1 { hand } else { 0.0 };
                    (v[c] + a * DT).clamp(-4.2, 4.2) - v[c]
                });
            }
            self.body.add_speeds(&self.dv).expect("finite speeds");
            self.body
                .step(Fix128::from_ratio(1, 60))
                .expect("nothing refused");
            n += 1;
            let (pairs, far) = shape(self.body.places());
            most = most.max(pairs);
            wide = wide.max(far);
            let floor = self.body.places().iter().any(|p| p[1] < 0.01);
            flown |= !floor;
            if touch && flown && floor {
                break;
            }
        }
        report(what);
        println!("SHAPE {what} steps {n} most_pairs {most} farthest_from_middle_m {wide:.3}");
        assert!(wide < 0.6, "{what}: not one gathered body");
        assert!(!touch || (flown && n < steps), "{what}: no touch");
    }
}

fn gathered(config: &FluidConfig, floor: &SdfCollider, places: &[[f64; 3]], pull: f64) {
    let speeds = vec![[0.0; 3]; N];
    let dv = vec![[0.0; 3]; N];
    report("before");
    let new = |x: &[[f64; 3]], v: &[[f64; 3]]| {
        FluidF64::new(config, floor, Fix128::ZERO, x, v).expect("a body this law takes")
    };
    let body = new(places, &speeds);
    report("made");
    let mut b = Pulled { body, pull, dv };
    b.go("settling", 600, None, false);
    let (x, v) = (b.body.places().to_vec(), b.body.speeds().to_vec());
    drop(b.body);
    report("body away");
    b.body = new(&x, &v);
    report("made at rest");
    b.go("rest", 60, None, false);
    for _ in 0..4 {
        for (dv, p) in b.dv.iter_mut().zip(b.body.places()) {
            let f = 0.55 + 0.45 * (p[1] / 0.18).min(1.0);
            *dv = [0.0, 2.4 * f, 0.0];
        }
        b.body.add_speeds(&b.dv).expect("finite speeds");
        b.go("hop", 90, None, true);
        b.go("landing of the hop", 20, None, false);
        b.go("held", 120, Some(0.5), false);
        b.go("fall", 90, None, true);
        b.go("landing of the fall", 20, None, false);
        b.go("rest", 60, None, false);
    }
}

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
    for i in 0..N as i32 {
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
        ["type", pull] => {
            let pull: f64 = pull.parse().expect("a number");
            // as in the times: the whole viscosity, a pull downward of 7.6 m/s^2
            let mut config = config;
            config.viscosity = Fix128::ONE;
            config.gravity = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO);
            gathered(&config, &floor, &places, pull);
            #[cfg(target_arch = "wasm32")]
            println!(
                "PAGES {} bytes of memory asked for by the whole program",
                core::arch::wasm32::memory_size::<0>() * 65_536
            );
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
        _ => panic!("type and a pull, or fixed and whole metres"),
    }
}
