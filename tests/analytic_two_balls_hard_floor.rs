//! A heavy ball falls on a light one that lies on a hard floor: does the rigid
//! contact make energy? Nothing in the scene can give, so the floor stays as it is.
//!
//! # Scene
//!
//! World step 1/60 s, 8 or 16 substeps, `g = 9.81`, no damping, no bounce (restitution
//! 0), friction 0.3, default backend (XPBD, one pass). The lower ball (1 kg, 5 cm) rests
//! for ten world steps. Then the upper ball (2, 4 or 8 kg of the same stuff) is put
//! straight above it with a gap of 0.1, 1, 3 or 7 mm and a speed of 1, 3 or 5 m/s down.
//! 60 world steps.
//!
//! # Expectation
//!
//! Motion (spin included) plus height of both balls never rises above its value at the
//! start: without bounce a contact only takes, and the free step `v += g h, x += v h`
//! itself loses `m g² h² / 2` in every substep.
//!
//! # Tolerance, fixed before the first run
//!
//! A product or quotient in `Fix128` is off by at most `u = 2⁻⁶⁴`. A substep writes a
//! place with at most `K = 32` of them and turns a change of place into speed with `1/h`,
//! so the speed is off by at most `K u / h` and the energy by `M (v / h + g) K u`, with
//! `v` the fastest speed of the scene. Over `n` substeps, all with one sign:
//! `n M (v / h + g) K u` (below 1e-10 J in every row).
//!
//! The contact is a very stiff spring (default compliance `α`, 2e-10 m/N for a pair). What
//! the floor's spring holds at the start under the resting ball, `α (m g)² / 2` (1e-8 J),
//! isn't in the sum and may come back: it's added. A spring that is pressed later takes
//! its energy from the balls first.
//!
//! # What is counted
//!
//! The push on a ball in a substep is its change of momentum plus `m g h`. The part the
//! contact gave by place is its multiplier over `h` (`cached_lambda / h`), the rest was
//! given to the speed afterwards. A third kind gives no speed at all: a ball found inside
//! another body at a new contact is set outside it. It's the place the ball has beyond
//! `x + v h`, counted apart and worth `m g` times the way up. The world is stepped one substep at a time to see this;
//! the same row is run with all substeps in one step and has to end every step on the
//! same bits.
//!
//! # Two bars that don't ask in which order the pushes came
//!
//! The floor can swallow in the same substep what the pair made, and the total then stays
//! under its start. So two more things have to hold in every substep:
//!
//! - (a) the total doesn't rise, but for what the two springs held: at most `2 E`
//! - (b) where the pair pushed, it doesn't part afterwards, as there is no bounce:
//!   `μ v² / 2 <= E`, `v` the speed at which the two leave each other and
//!   `μ = m₁ m₂ / (m₁ + m₂)`
//!
//! `E` is the most one spring can hold, from its give and the blow alone, never from a run:
//! the whole blow in one substep. The upper ball (`M` kg on 1 kg) meets the lower at no more
//! than `V = √(v² + 2 g gap) + g h`, the push is at most `P = M V + (M + 1) g h`, the force
//! `F = P / h`, and `E = α F² / 2`. At 8 kg, 1 m/s and 8 substeps that is 1.6e-3 J.
//!
//! By hand, a contact that passes: 8 kg at 1 m/s falls on 1 kg on the floor and all is
//! stopped at once. The pair's push is 8 N s, the floor's 8, and 4 J are lost. Nothing
//! rises, nothing parts.
//!
//! # The pair's own books (printed, no bar)
//!
//! A push `P` between two balls that part at `v_rel` before it changes their motion by
//! `P v_rel + P² / (2 μ)` (the heights of the two cancel). One push booked after another,
//! that isn't a bar: in the example above it gives the pair +28 J and the floor -32. With
//! the speeds before and after, `P (v before + v after) / 2`, it is -4 and 0.
//!
//! Order within a substep, read from the solver: (1) free step, (2) places, every contact
//! once in the order of `contact_constraints`, (3) speeds from the places, (4) speeds, in
//! the same order, one pass. The pair is found before the static floor, so it comes first
//! in (2) and in (4) and both figures are exact: by place with the speeds of the free step,
//! by speed with the speeds after (3), where the floor's push by place is already in. The
//! list's order is checked in every substep. The sum of all parts (free step, pair, floor,
//! balls set without a speed) is held against the change of the total.

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_CONTACT_COMPLIANCE, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::solver::{ContactConstraint, PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const G: f64 = 9.81;
/// Load (upper mass in units of the lower ball's) and the upper radius `0.05 ∛load`.
const UPPER: [(i64, f64); 3] = [
    (2, 0.062_996_052_494_743_66),
    (4, 0.079_370_052_598_409_98),
    (8, 0.1),
];
const LOW_R: f64 = 0.05;
const REST_STEPS: usize = 10;
const STEPS: usize = 60;
/// Ten orders above the rounding of a push, ten below any push of the scene.
const A_PUSH: f64 = 1e-10;

/// 2⁻⁶⁴, the last place of `Fix128`.
const ULP: f64 = 1.0 / (65_536.0 * 65_536.0 * 65_536.0 * 65_536.0);

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn up(y: Fix128) -> Vec3Fix {
    Vec3Fix::new(Fix128::ZERO, y, Fix128::ZERO)
}

/// The floor and the lower ball, rested.
fn floor_and_lower(substeps: usize, dt: Fix128, calls: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: up(Fix128::from_ratio(-981, 100)),
        substeps,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        up(Fix128::ONE),
        Fix128::ZERO,
    )));
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, fx(0.3), Fix128::ZERO));
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, fx(0.3), Fix128::ZERO);
    w.material_table
        .set_pair_override(m, m, fx(0.3), Fix128::ZERO);
    let b = w.add_body_with_radius(
        RigidBody::new_dynamic(up(fx(LOW_R)), Fix128::ONE),
        fx(LOW_R),
    );
    w.set_body_material(b, m);
    for _ in 0..calls {
        w.step(dt).expect("nothing in this scene is refused");
    }
    w
}

fn add_upper(w: &mut PhysicsWorld, load: i64, radius: f64, gap: f64, v: f64) {
    let at = w.bodies[0].position.y + fx(LOW_R) + fx(radius) + fx(gap);
    let mut ball = RigidBody::new_dynamic(up(at), Fix128::from_int(load));
    ball.velocity = up(fx(-v));
    let b = w.add_body_with_radius(ball, fx(radius));
    let m = w.body_materials[0];
    w.set_body_material(b, m);
}

/// Motion plus height (from the floor's plane) of every ball, in joule.
fn energy(w: &PhysicsWorld) -> f64 {
    w.bodies
        .iter()
        .map(|b| {
            let m = 1.0 / b.inv_mass.to_f64();
            let i = 1.0 / b.inv_inertia.x.to_f64();
            let (v, s) = (b.velocity, b.angular_velocity);
            0.5 * m * v.dot(v).to_f64()
                + 0.5 * i * s.dot(s).to_f64()
                + m * G * b.position.y.to_f64()
        })
        .sum()
}

#[derive(Clone, Copy, Default)]
struct Kinds {
    place: usize,
    speed: usize,
    place_ns: f64,
    speed_ns: f64,
}

impl Kinds {
    fn note(&mut self, place: f64, speed: f64) {
        if place.abs() > A_PUSH {
            self.place += 1;
            self.place_ns += place;
        }
        if speed.abs() > A_PUSH {
            self.speed += 1;
            self.speed_ns += speed;
        }
    }
}

/// What a push `p` between two balls parting at `v_rel` adds to their motion.
fn pair_gain(p: f64, v_rel: f64, m1: f64, m2: f64) -> f64 {
    p * v_rel + p * p * (m1 + m2) / (2.0 * m1 * m2)
}

/// The most one contact spring can hold (J): the whole blow in one substep of `h` seconds.
/// A ball of `load` kg falls at `v` over `gap` on one of 1 kg on the floor.
fn most_held(load: f64, v: f64, gap: f64, h: f64) -> f64 {
    let meets = (v * v + 2.0 * G * gap).sqrt() + G * h;
    let push = load * meets + (load + 1.0) * G * h;
    let force = push / h;
    0.5 * 2.0 * DEFAULT_CONTACT_COMPLIANCE.to_f64() * force * force
}

/// Bar (a): the total rose in a substep by more than the two springs can have held.
fn rises(change: f64, held: f64, rounding: f64) -> bool {
    change > 2.0 * held + rounding
}

/// What two balls leaving each other at `apart` have in that motion (J).
fn parting(apart: f64, m1: f64, m2: f64) -> f64 {
    let away = apart.max(0.0);
    0.5 * m1 * m2 / (m1 + m2) * away * away
}

/// Bar (b): after a push without bounce the pair parts with more than its spring can have held.
fn parts(energy: f64, held: f64, rounding: f64) -> bool {
    energy > held + rounding
}

/// Gains of the pair contact in joule: all together, and the positive ones alone.
#[derive(Clone, Copy, Default)]
struct Gain {
    net: f64,
    up: f64,
}

impl Gain {
    fn note(&mut self, e: f64) {
        self.net += e;
        self.up += e.max(0.0);
    }
}

struct Row {
    start: f64,
    /// Highest value over the start.
    over: f64,
    /// Largest rise within one substep, and the substep it happened in.
    rise: (f64, usize),
    /// All rises together.
    rises: f64,
    end: f64,
    /// Fastest way up of the upper ball.
    back: f64,
    pair: Kinds,
    floor: Kinds,
    /// Balls set elsewhere without a speed: how often, and the height energy of it.
    set: (usize, f64),
    /// Steps that ended on other bits than the same step done in one call.
    other_bits: usize,
    /// The pair's own energy, by place and by speed.
    made: [Gain; 2],
    /// The positive part of it in the first 60 substeps, and after them.
    early_late: [f64; 2],
    /// What the pair's spring held, summed.
    held: f64,
    /// The most one spring can hold, from its give and the blow.
    most_held: f64,
    /// Largest energy of parting after a push of the pair, and its substep.
    parted: (f64, usize),
    /// Substeps in which the pair pushed.
    pushed: usize,
    /// Substeps with the floor ahead of the pair in the list.
    floor_first: usize,
    /// Largest gap between the sum of the parts and the change of the total.
    unbooked: f64,
    tolerance: f64,
    lines: Vec<String>,
}

/// One row; `plant` throws the upper ball up with 0.1 J more, once, right before that
/// substep (it has to lie still then).
fn run(load: i64, radius: f64, v: f64, gap: f64, substeps: usize, plant: Option<usize>) -> Row {
    let dt = Fix128::from_ratio(1, 60);
    let h = dt / Fix128::from_int(substeps as i64);
    let (hf, lf) = (h.to_f64(), load as f64);
    let mut w = floor_and_lower(1, h, REST_STEPS * substeps);
    add_upper(&mut w, load, radius, gap, v);
    let mut whole = plant.is_none().then(|| {
        let mut o = floor_and_lower(substeps, dt, REST_STEPS);
        add_upper(&mut o, load, radius, gap, v);
        o
    });
    let n = STEPS * substeps;
    let alpha = 2.0 * DEFAULT_CONTACT_COMPLIANCE.to_f64();
    let spring = 0.5 * alpha * G * G;
    let fastest = (v * v + 2.0 * G * gap).sqrt();
    let start = energy(&w);
    let mut r = Row {
        start,
        over: f64::NEG_INFINITY,
        rise: (f64::NEG_INFINITY, 0),
        rises: 0.0,
        end: start,
        back: f64::NEG_INFINITY,
        pair: Kinds::default(),
        floor: Kinds::default(),
        set: (0, 0.0),
        other_bits: 0,
        made: [Gain::default(); 2],
        early_late: [0.0; 2],
        held: 0.0,
        most_held: most_held(lf, v, gap, hf),
        parted: (0.0, 0),
        pushed: 0,
        floor_first: 0,
        unbooked: 0.0,
        tolerance: spring + n as f64 * (1.0 + lf) * (fastest / hf + G) * 32.0 * ULP,
        lines: Vec::new(),
    };
    for k in 0..n {
        if plant == Some(k) {
            let now = w.bodies[1].velocity.y.to_f64();
            assert!(
                now.abs() < 0.01,
                "the ball lies still before the plant: {now}"
            );
            w.bodies[1].velocity = up(fx((now * now + 0.2 / lf).sqrt()));
        }
        let was = [w.bodies[0].position.y, w.bodies[1].position.y];
        let before = [w.bodies[0].velocity.y, w.bodies[1].velocity.y];
        w.step(h).expect("nothing in this scene is refused");
        let push = |i: usize, m: f64| m * ((w.bodies[i].velocity.y - before[i]).to_f64() + G * hf);
        let (on_upper, on_lower) = (push(1, lf), push(0, 1.0));
        let (mut by_pair, mut by_floor) = (0.0, 0.0);
        let is_pair = |c: &ContactConstraint| c.body_a < 2 && c.body_b < 2;
        let first = |pair: bool| {
            let mut all = w.contact_constraints.iter();
            all.position(|c| is_pair(c) == pair)
        };
        if let (Some(pair), Some(floor)) = (first(true), first(false)) {
            r.floor_first += usize::from(floor < pair);
        }
        for c in &w.contact_constraints {
            assert!(
                c.restitution.is_zero(),
                "the scene is meant to have no bounce"
            );
            let place = (c.cached_lambda / h).to_f64();
            if is_pair(c) {
                by_pair += place;
            } else {
                by_floor += place;
            }
        }
        let mut parts = -0.5 * (1.0 + lf) * (G * hf) * (G * hf);
        let mut set_by = [0.0; 2];
        for (i, (m, place)) in [(1.0, by_floor - by_pair), (lf, by_pair)]
            .into_iter()
            .enumerate()
        {
            let free = (before[i].to_f64() - G * hf + place / m) * hf;
            let set = (w.bodies[i].position.y - was[i]).to_f64() - free;
            parts += m * G * set;
            set_by[i] = set;
            if set.abs() > A_PUSH {
                r.set.0 += 1;
                r.set.1 += m * G * set;
            }
        }
        r.pair.note(by_pair, on_upper - by_pair);
        r.floor.note(by_floor, on_upper + on_lower - by_floor);
        // the pair by place, the floor by place, the pair by speed, the floor by speed
        let (pair_speed, floor_speed) = (on_upper - by_pair, on_upper + on_lower - by_floor);
        let [mut low, mut high] = before.map(|v| v.to_f64() - G * hf);
        let place = pair_gain(by_pair, high - low, 1.0, lf);
        (low, high) = (low - by_pair, high + by_pair / lf);
        parts += place + by_floor * low + 0.5 * by_floor * by_floor + G * hf * by_floor;
        low += by_floor;
        let speed = pair_gain(pair_speed, high - low, 1.0, lf);
        low -= pair_speed;
        parts += speed + floor_speed * low + 0.5 * floor_speed * floor_speed;
        r.made[0].note(place);
        r.made[1].note(speed);
        r.early_late[usize::from(k >= 60)] += place.max(0.0) + speed.max(0.0);
        if on_upper > A_PUSH {
            r.pushed += 1;
            let leaves = (w.bodies[1].velocity.y - w.bodies[0].velocity.y).to_f64();
            let energy = parting(leaves, 1.0, lf);
            if energy > r.parted.0 {
                r.parted = (energy, k);
            }
        }
        let force = by_pair / hf;
        r.held += 0.5 * alpha * force * force;
        let e = energy(&w);
        let change = e - r.end;
        r.unbooked = r.unbooked.max((change - parts).abs());
        if change > r.rise.0 {
            r.rise = (change, k);
        }
        r.rises += change.max(0.0);
        r.over = r.over.max(e - start);
        r.end = e;
        r.back = r.back.max(w.bodies[1].velocity.y.to_f64());
        let near_plant = plant.is_some_and(|p| k + 3 >= p && k <= p + 3);
        if k < 24 || near_plant {
            r.lines.push(format!(
                "    {k:3} E {e:11.6} change {change:+.3e} | upper v {:+.4} lower v {:+.4} y {:.6} | pair by place {by_pair:.4e} by speed {:.4e} | floor by place {by_floor:.4e} by speed {:.4e} N s | pair made {place:+.3e} by place {speed:+.3e} by speed | set without speed lower {:+.4e} upper {:+.4e} m | overlap of the balls before {:+.4e} m, of lower and floor {:+.4e} m | parts {parts:+.6e}",
                w.bodies[1].velocity.y.to_f64(),
                w.bodies[0].velocity.y.to_f64(),
                w.bodies[0].position.y.to_f64(),
                on_upper - by_pair,
                on_upper + on_lower - by_floor,
                set_by[0],
                set_by[1],
                LOW_R + radius - (was[1] - was[0]).to_f64(),
                LOW_R - was[0].to_f64(),
            ));
        }
        if let Some(o) = whole.as_mut().filter(|_| (k + 1) % substeps == 0) {
            o.step(dt).expect("nothing in this scene is refused");
            let same = w.bodies.iter().zip(&o.bodies).all(|(a, b)| {
                (a.position, a.velocity, a.angular_velocity)
                    == (b.position, b.velocity, b.angular_velocity)
            });
            r.other_bits += usize::from(!same);
        }
    }
    r
}

#[test]
fn the_rigid_contact_makes_no_energy_with_a_heavy_ball_on_a_light_one() {
    let mut red = Vec::new();
    let mut rows = 0;
    let mut other_bits = 0;
    let mut floor_first = 0;
    let mut unbooked = 0.0f64;
    let (mut over, mut rose, mut parted) = (0, 0, 0);
    for (load, radius) in UPPER {
        let mut kinds = [Kinds::default(); 2];
        for substeps in [8, 16] {
            for v in [1.0, 3.0, 5.0] {
                for gap in [1e-4, 1e-3, 3e-3, 7e-3] {
                    let r = run(load, radius, v, gap, substeps, None);
                    rows += 1;
                    other_bits += r.other_bits;
                    floor_first += r.floor_first;
                    unbooked = unbooked.max(r.unbooked);
                    let name = format!(
                        "load {load} {v} m/s gap {:.1} mm {substeps:2} substeps",
                        gap * 1e3
                    );
                    let [by_place, by_speed] = r.made;
                    let rise_red = rises(r.rise.0, r.most_held, r.tolerance);
                    let part_red = parts(r.parted.0, r.most_held, r.tolerance);
                    let is_red = r.over > r.tolerance || rise_red || part_red;
                    assert!(r.pushed > 0, "{name}: the pair never pushed");
                    over += usize::from(r.over > r.tolerance);
                    rose += usize::from(rise_red);
                    parted += usize::from(part_red);
                    println!(
                        "{name} | start {:9.5} J, highest over it {:+.3e} (allowed {:.1e}), end {:9.5} | largest rise in a substep {:+.3e} (substep {}), all rises {:.3e} | upper back up at {:+.4} m/s | pair: {} by place {:.3} N s, {} by speed {:.3} N s | floor: {} by place {:.3}, {} by speed {:.3} | set without speed {} ({:+.3e} J) | steps on other bits {} | PAIR MADE by place net {:+.3e} up {:.3e}, by speed net {:+.3e} up {:.3e} J, up in the first 60 substeps {:.3e}, after them {:.3e} (its spring held {:.1e}) | floor first {} | unbooked {:.1e} | one spring holds at most {:.2e} J | parted with {:.3e} J (substep {}) after {} pushes{}{}{}",
                        r.start, r.over, r.tolerance, r.end, r.rise.0, r.rise.1, r.rises, r.back,
                        r.pair.place, r.pair.place_ns, r.pair.speed, r.pair.speed_ns,
                        r.floor.place, r.floor.place_ns, r.floor.speed, r.floor.speed_ns,
                        r.set.0,
                        r.set.1,
                        r.other_bits,
                        by_place.net,
                        by_place.up,
                        by_speed.net,
                        by_speed.up,
                        r.early_late[0],
                        r.early_late[1],
                        r.held,
                        r.floor_first,
                        r.unbooked,
                        r.most_held,
                        r.parted.0,
                        r.parted.1,
                        r.pushed,
                        if rise_red { " RISES" } else { "" },
                        if part_red { " PARTS" } else { "" },
                        if is_red { " RED" } else { "" },
                    );
                    if is_red || (gap < 2e-4 && substeps == 8) {
                        for l in &r.lines {
                            println!("{l}");
                        }
                    }
                    if is_red {
                        red.push(name);
                    }
                    for (sum, one) in kinds.iter_mut().zip([r.pair, r.floor]) {
                        sum.place += one.place;
                        sum.speed += one.speed;
                    }
                }
            }
        }
        for (what, k) in ["between the balls", "on the floor"].iter().zip(kinds) {
            println!(
                "load {load}, contacts {what}: {} by place{}, {} by speed{}",
                k.place,
                if k.place == 0 {
                    " (NOT TESTED BY PLACE)"
                } else {
                    ""
                },
                k.speed,
                if k.speed == 0 {
                    " (NOT TESTED BY SPEED)"
                } else {
                    ""
                },
            );
        }
    }
    println!(
        "rows {rows}, red {}: over the start {over}, rises in a substep {rose}, parts after a push {parted}",
        red.len()
    );
    assert_eq!(rows, 72);
    assert_eq!(other_bits, 0, "one substep at a time isn't the step's own");
    assert_eq!(floor_first, 0, "the floor was solved before the pair");
    assert!(
        unbooked < 1e-9,
        "the parts don't add up to the total: {unbooked:e}"
    );
    assert!(
        red.is_empty(),
        "energy above the start, a rise in a substep or a pair that parts, in {red:#?}"
    );
}

/// The bar can turn red: both balls lie still, laid on from 0.1 mm, and the upper one is
/// thrown up once with 0.1 J. The same scene without it stays under the bar.
#[test]
fn a_planted_tenth_of_a_joule_is_seen() {
    let still = run(8, 0.1, 0.0, 1e-4, 8, None);
    let thrown = run(8, 0.1, 0.0, 1e-4, 8, Some(300));
    for (name, r) in [("still", &still), ("thrown", &thrown)] {
        println!(
            "{name}: over the start {:+.3e} J (allowed {:.1e}), largest rise {:+.3e} J in substep {}",
            r.over, r.tolerance, r.rise.0, r.rise.1
        );
        for l in r.lines.iter().skip(24) {
            println!("{l}");
        }
    }
    assert!(still.over <= still.tolerance);
    assert!(thrown.over > thrown.tolerance);
    // bar (a), through the run. The scene without the throw isn't asked here: a contact set
    // apart by place lets it rise too, and that's what the test of all rows is red for
    assert!(rises(thrown.rise.0, thrown.most_held, thrown.tolerance));
    // oracle: the rise by hand, from the masses 1 and 8 kg, g h and the plant alone.
    // At rest the overlap over h is what hands the weight over: o = 9 g h with the pair's
    // mass u = 8/9 kg. The ball leaves at v = sqrt(0.2 / 8), so the overlap still pushes
    // with p = u (o - v) and gives u (o^2 - v^2) / 2. The free step takes 9 (g h)^2 / 2.
    // The floor stops the lower ball with q = g h + p and gives q (g h - q / 2).
    let gh = G / 480.0;
    let (u, o, v) = (8.0 / 9.0, 9.0 * gh, (0.2_f64 / 8.0).sqrt());
    let q = gh + u * (o - v);
    let due = 0.1 + 0.5 * u * (o * o - v * v) - 4.5 * gh * gh + q * (gh - 0.5 * q);
    // Left out above: the contacts' give, 2 c F with F at most the weight of both. It shifts
    // a push by u or 1 kg times that over h, in the pair and at the floor, before and now.
    let give = 2.0 * DEFAULT_CONTACT_COMPLIANCE.to_f64() * 9.0 * G;
    let allowed = 4.0 * give * 480.0 * o;
    println!("rise by hand {due:.9} J, allowed {allowed:.1e}");
    assert_eq!(thrown.rise.1, 300);
    assert!((thrown.rise.0 - due).abs() < allowed);
    // What no push, no drop and no set-back accounts for is the plant, all of it.
    assert!(still.unbooked < 1e-9);
    assert!((thrown.unbooked - 0.1).abs() < 1e-9);
}

/// Both bars by hand, free of any contact: green where all is stopped at once, red with a
/// fault. A ball of `load` kg meets 1 kg on the floor at `v` and goes back at a share of it.
#[test]
fn the_bars_pass_a_right_contact_and_see_a_wrong_one() {
    let rounding = 1e-10;
    // the change in one substep without a gap: motion after less motion before
    let change = |load: f64, v: f64, back: f64| 0.5 * load * (back * back - v * v);
    let mut seen = 0;
    for (load, substeps) in [(8.0, 8.0), (4.0, 16.0), (2.0, 8.0)] {
        let h = 1.0 / (60.0 * substeps);
        let held = most_held(load, 1.0, 0.0, h);
        assert!(!rises(change(load, 1.0, 0.0), held, rounding));
        assert!(!parts(parting(0.0, 1.0, load), held, rounding));
        // the pair's push a tenth too large: the upper ball goes back at a tenth of its
        // speed. The total still falls, so (a) doesn't see it and (b) has to
        let too_much = parting(0.1, 1.0, load);
        println!(
            "load {load}, {substeps} substeps: a tenth too much is {:.2} of what is allowed",
            too_much / held
        );
        assert!(!rises(change(load, 1.0, 0.1), held, rounding));
        assert!(parts(too_much, held, rounding));
        // 0.1 J put in while the two fall freely: that step alone takes (M + 1) (g h)^2 / 2
        let falls = -0.5 * (load + 1.0) * (G * h) * (G * h);
        assert!(!rises(falls, held, rounding));
        assert!(rises(falls + 0.1, held, rounding));
        seen += 1;
    }
    assert_eq!(seen, 3);
    // 8 kg at 1 m/s, 8 substeps: V = 1 + 9.81 / 480, P = 8 V + 9 * 9.81 / 480 = 8.3474 N s,
    // F = 480 P = 4006.8 N, E = 1e-10 F^2 = 1.6054e-3 J
    let held = most_held(8.0, 1.0, 0.0, 1.0 / 480.0);
    assert!((held - 1.6054e-3).abs() < 1e-7, "{held:e}");
    // at 16 substeps the spring may hold what a tenth too much gives: no teeth there
    let held = most_held(8.0, 1.0, 0.0, 1.0 / 960.0);
    assert!(!parts(parting(0.1, 1.0, 8.0), held, rounding));
}

/// The pair's figure can turn positive: 8 kg and 1 kg that no longer approach but still lie
/// in each other by what 1 m/s covers in a substep (1/480 s), set apart by place. The push
/// `μ d / h` is `μ` times 1 m/s, and the motion it makes out of nothing is `μ / 2`, 4/9 J.
/// The same overlap met at 1 m/s takes 4/9 J instead.
#[test]
fn a_pair_set_apart_by_place_makes_energy() {
    let h = 1.0 / 480.0;
    let mu = 8.0 / 9.0;
    let p = mu * (1.0 * h) / h;
    let (still, met) = (pair_gain(p, 0.0, 1.0, 8.0), pair_gain(p, -1.0, 1.0, 8.0));
    println!("set apart at rest {still:+.6} J, met at 1 m/s {met:+.6} J");
    assert!((still - 4.0 / 9.0).abs() < 1e-12);
    assert!((met + 4.0 / 9.0).abs() < 1e-12);
}
