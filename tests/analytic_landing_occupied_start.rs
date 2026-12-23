//! Oracles for a drop whose step starts inside a landing target (`ParticleSystem::step_with_landing` and
//! `step_with_run_off`).
//!
//! A drop already inside a shape is in contact when the step begins: it lands at once (time 0), put on the
//! surface nearest where it is, not at a point of its path further in.
//!
//! - a start 0.5 to 7 mm inside a 14 cm box, at a face, on the plane between two faces (an edge's medial plane),
//!   on the line between three (a corner's), and just off those, lands at time 0 within the derived bound of the
//!   surface, for an exact normal and for one blended by a central difference
//! - after such a landing a drop resting on the top stays on the surface: its depth never grows, step by step
//! - a start deeper than `max_travel` is refused, not landed by one projection from a point further in
//! - drops starting outside land exactly as before (pinned digest of every event, compared count > 0)
//! - a start inside a query target (no distance, no gradient) lands exactly as before (pinned digest)

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::particle::{
    LandingEvent, LandingRefusal, LandingTarget, Particle, ParticleEmitter, ParticleSystem, RunOff,
    SettleFailure, LANDING_BISECTIONS, START_PROJECTIONS,
};
use alice_physics_core::rng::DeterministicRng;
use alice_physics_core::sdf_collider::ClosureSdf;
use sha2::{Digest, Sha256};

/// Half extents of the box: 14 cm across, as a letter stroke of the site is deep
const H: [f32; 3] = [0.07, 0.07, 0.07];

fn box_distance(p: [f32; 3], h: [f32; 3]) -> f32 {
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    let o = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
    (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt() + q[0].max(q[1]).max(q[2]).min(0.0)
}

/// The exact gradient: toward the nearest point outside, the nearest face's axis inside (the lowest axis on a tie)
fn box_gradient(p: [f32; 3], h: [f32; 3]) -> (f32, f32, f32) {
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    let s = [p[0].signum(), p[1].signum(), p[2].signum()];
    let o = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
    let l = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
    if l > 0.0 {
        return (o[0] / l * s[0], o[1] / l * s[1], o[2] / l * s[2]);
    }
    let a = if q[0] >= q[1] && q[0] >= q[2] {
        0
    } else if q[1] >= q[2] {
        1
    } else {
        2
    };
    let mut n = [0.0f32; 3];
    n[a] = s[a];
    (n[0], n[1], n[2])
}

/// The normal from a central difference 2 mm across, as a field read only by its value gives it: on an edge's or a
/// corner's medial plane the difference spans two or three faces and the normal is their mean
fn stencil_normal(p: [f32; 3], h: [f32; 3]) -> (f32, f32, f32) {
    let e = 2e-3;
    let d = |dx: f32, dy: f32, dz: f32| box_distance([p[0] + dx, p[1] + dy, p[2] + dz], h);
    let g = [
        d(e, 0.0, 0.0) - d(-e, 0.0, 0.0),
        d(0.0, e, 0.0) - d(0.0, -e, 0.0),
        d(0.0, 0.0, e) - d(0.0, 0.0, -e),
    ];
    let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-12);
    (g[0] / l, g[1] / l, g[2] / l)
}

fn exact_box() -> ClosureSdf {
    ClosureSdf::new(
        |x, y, z| box_distance([x, y, z], H),
        |x, y, z| box_gradient([x, y, z], H),
    )
}

fn blended_box() -> ClosureSdf {
    ClosureSdf::new(
        |x, y, z| box_distance([x, y, z], H),
        |x, y, z| stencil_normal([x, y, z], H),
    )
}

/// Emitter that never emits on its own (rate 0): only used as the respawn source.
fn respawn_only() -> ParticleEmitter {
    ParticleEmitter::new(
        Vec3Fix::from_int(0, 1000, 0),
        Vec3Fix::from_int(0, -1, 0),
        Fix128::ZERO,
        Fix128::ZERO,
        Fix128::ZERO,
        Fix128::from_int(1000),
        Fix128::ONE,
    )
}

fn one_drop(at: [f32; 3], velocity: [f32; 3]) -> ParticleSystem {
    let mut ps = ParticleSystem::new(4, Vec3Fix::from_f32(0.0, -9.81, 0.0));
    ps.damping = Fix128::ONE;
    ps.add_emitter(respawn_only());
    ps.particles.push(Particle::new(
        Vec3Fix::from_f32(at[0], at[1], at[2]),
        Vec3Fix::from_f32(velocity[0], velocity[1], velocity[2]),
        Fix128::from_int(1000),
        Fix128::ONE,
    ));
    ps
}

const MAX_TRAVEL: (i64, i64) = (1, 50);

/// The accepted distance of a landing from the surface: the bisection's resolution `max_travel / 2^24` plus the
/// field read in f32, a few ulps of the coordinates (|p| < 0.5 here): 8 ulps at 0.5. Below it the field's answer no
/// longer says which way the surface is, so no landing can be asked to be closer
fn accept_bound() -> f64 {
    let max_travel = MAX_TRAVEL.0 as f64 / MAX_TRAVEL.1 as f64;
    max_travel / f64::from(1u32 << LANDING_BISECTIONS) + 8.0 * f64::from(f32::EPSILON) * 0.5
}

/// Starts `depth` inside the box: at the top face's middle, on an edge's medial plane, on a corner's medial line,
/// and 30 % of the depth off each of those two
fn inside_starts(depth: f32) -> [(&'static str, [f32; 3]); 5] {
    let h = H[0];
    let off = depth * 0.3;
    [
        ("face", [0.0, h - depth, 0.0]),
        ("edge medial", [h - depth, h - depth, 0.0]),
        ("corner medial", [h - depth, h - depth, h - depth]),
        ("near edge medial", [h - depth - off, h - depth, 0.0]),
        (
            "near corner medial",
            [h - depth - off, h - depth, h - depth + off * 0.5],
        ),
    ]
}

const DEPTHS_MM: [f32; 5] = [0.5, 1.0, 2.0, 4.0, 7.0];

/// oracle: a drop whose step begins inside the box lands at once (time 0) and on the surface, within
/// [`accept_bound`], whatever the field's normal is like where it starts. Its path through the box (falling at 6.5 m/s
/// for 1/60 s crosses 108 mm, six samples of 20 mm) plays no part: it was in contact before it moved
#[test]
fn a_drop_starting_inside_lands_at_once_on_the_surface() {
    let bound = accept_bound();
    let max_travel = Fix128::from_ratio(MAX_TRAVEL.0, MAX_TRAVEL.1);
    let (exact, blended) = (exact_box(), blended_box());
    let mut compared = 0;
    let mut failures = Vec::new();
    for (field_name, field) in [
        ("exact normal", &exact),
        ("2 mm difference normal", &blended),
    ] {
        for depth_mm in DEPTHS_MM {
            for (place, at) in inside_starts(depth_mm / 1000.0) {
                assert!(
                    box_distance(at, H) < 0.0,
                    "{place} at {depth_mm} mm is inside"
                );
                let mut ps = one_drop(at, [0.0, -6.5, 0.0]);
                let mut rng = DeterministicRng::new(1);
                let targets = [LandingTarget::Field(field)];
                let ev = ps
                    .step_with_landing(Fix128::from_ratio(1, 60), &mut rng, &targets, max_travel, 0)
                    .expect("a start within max_travel of the surface lands");
                assert_eq!(
                    ev.len(),
                    1,
                    "{field_name}, {place}, {depth_mm} mm: one landing"
                );
                let e = ev[0];
                let (px, py, pz) = e.position.to_f32();
                let off = f64::from(box_distance([px, py, pz], H).abs());
                compared += 1;
                if e.time_in_step != Fix128::ZERO || off > bound {
                    failures.push(format!(
                        "{field_name}, {place}, {depth_mm} mm: time {} off the surface {off:e}",
                        e.time_in_step.to_f64()
                    ));
                }
            }
        }
    }
    assert_eq!(compared, 2 * DEPTHS_MM.len() * 5, "every start compared");
    assert!(
        failures.is_empty(),
        "{} of {compared} starts inside did not land at time 0 within {bound:e} of the surface:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// oracle: a drop that starts inside under the top face and lands rests there (the top is level, so gravity has no
/// part along it): over the following steps its distance from the surface is within [`accept_bound`] and never
/// grows. Printed as a time series per start
#[test]
fn a_drop_landed_from_inside_rests_without_sinking() {
    let bound = accept_bound();
    let max_travel = Fix128::from_ratio(MAX_TRAVEL.0, MAX_TRAVEL.1);
    let blended = blended_box();
    let run_off = RunOff {
        drag: Fix128::from_int(4),
        drip_cos: Fix128::from_ratio(1, 2),
    };
    let mut compared = 0;
    for depth_mm in DEPTHS_MM {
        let at = [0.0, H[1] - depth_mm / 1000.0, 0.0];
        let mut ps = one_drop(at, [0.0, -6.5, 0.0]);
        let mut rng = DeterministicRng::new(1);
        let targets = [LandingTarget::Field(&blended)];
        let mut series = Vec::new();
        for _ in 0..30 {
            ps.step_with_run_off(
                Fix128::from_ratio(1, 60),
                &mut rng,
                &targets,
                max_travel,
                run_off,
            )
            .expect("a start within max_travel of the surface lands");
            let (px, py, pz) = ps.particles[0].position.to_f32();
            series.push(f64::from(box_distance([px, py, pz], H).abs()));
        }
        println!("{depth_mm} mm inside: depth per step {series:?}");
        for (k, d) in series.iter().enumerate() {
            compared += 1;
            assert!(
                *d <= bound,
                "{depth_mm} mm: step {k} is {d:e} off the surface, the bound is {bound:e}"
            );
            if k > 0 {
                assert!(
                    *d <= series[k - 1].max(bound),
                    "{depth_mm} mm: the depth grew at step {k}"
                );
            }
        }
    }
    assert_eq!(compared, DEPTHS_MM.len() * 30);
}

/// oracle: a start further inside than `max_travel` has no surface within reach to be put on; the step is refused
/// rather than landing the drop by one projection from a point of its path further in
#[test]
fn a_start_deeper_than_max_travel_is_refused() {
    let max_travel = Fix128::from_ratio(MAX_TRAVEL.0, MAX_TRAVEL.1);
    let exact = exact_box();
    let mut ps = one_drop([0.0, H[1] - 0.03, 0.0], [0.0, -6.5, 0.0]);
    let mut rng = DeterministicRng::new(1);
    let targets = [LandingTarget::Field(&exact)];
    let got = ps.step_with_landing(Fix128::from_ratio(1, 60), &mut rng, &targets, max_travel, 0);
    assert!(
        matches!(
            got,
            Err(LandingRefusal::StartUnsettled {
                target: 0,
                failure: SettleFailure::OutOfReach,
                ..
            })
        ),
        "a start 30 mm inside with max_travel 20 mm is refused as out of reach, got {got:?}"
    );
}

fn hash_fix(h: &mut Sha256, f: Fix128) {
    h.update(f.hi.to_le_bytes());
    h.update(f.lo.to_le_bytes());
}

fn hash_event(h: &mut Sha256, e: &LandingEvent) {
    h.update((e.particle as u64).to_le_bytes());
    h.update((e.target as u64).to_le_bytes());
    for v in [e.position, e.normal] {
        hash_fix(h, v.x);
        hash_fix(h, v.y);
        hash_fix(h, v.z);
    }
    hash_fix(h, e.time_in_step);
}

/// Drops from 6 cm above a grid over the box, falling at 6.5 m/s with a 2.5 m/s wind four ways, one at a time until
/// it lands: every landing event's bits, hashed, and how many there were
fn outside_landings(field: &ClosureSdf) -> (String, usize) {
    let max_travel = Fix128::from_ratio(MAX_TRAVEL.0, MAX_TRAVEL.1);
    let mut h = Sha256::new();
    let mut n = 0;
    for i in 0..=36 {
        for j in 0..=36 {
            for (vx, vz) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                let x = -0.09 + 0.005 * i as f32;
                let z = -0.09 + 0.005 * j as f32;
                let mut ps = one_drop([x, H[1] + 0.06, z], [2.5 * vx, -6.5, 2.5 * vz]);
                let mut rng = DeterministicRng::new(1);
                let targets = [LandingTarget::Field(field)];
                for _ in 0..40 {
                    let ev = ps
                        .step_with_landing(
                            Fix128::from_ratio(1, 60),
                            &mut rng,
                            &targets,
                            max_travel,
                            0,
                        )
                        .expect("no landing target has walls");
                    if let Some(e) = ev.first() {
                        hash_event(&mut h, e);
                        n += 1;
                        break;
                    }
                }
            }
        }
    }
    (h.finalize().iter().map(|b| format!("{b:02x}")).collect(), n)
}

/// Recorded on the landing before starts inside were handled (every start here is outside, so none of them takes
/// the new path)
const OUTSIDE_EXACT: &str = "4f858899cc93d6ab5f52866450b6a6b754afd8174a51441ced51d64a7c350b8d";
const OUTSIDE_BLENDED: &str = "cfe86f18e8bbd49085becd02c44546e577ff8b9e3e44a4967cd295c21309e339";

/// golden: drops that start outside land exactly as before, bit for bit (their bisection path is untouched)
#[test]
fn drops_starting_outside_land_exactly_as_before() {
    let mut got = Vec::new();
    for (name, field, pinned) in [
        ("exact normal", exact_box(), OUTSIDE_EXACT),
        ("2 mm difference normal", blended_box(), OUTSIDE_BLENDED),
    ] {
        let (hex, n) = outside_landings(&field);
        println!("{name}: {n} landings, digest {hex}");
        got.push((name, hex, n, pinned));
    }
    for (name, hex, n, pinned) in got {
        assert!(n > 2500, "{name}: {n} landings compared");
        assert_eq!(hex, pinned, "{name}: outside landings changed");
    }
}

/// golden: a start inside a query target, which says only whether a point is occupied (no distance, no normal to
/// follow), lands exactly as before: at the first occupied sample of its path, at that sample's time
#[test]
fn a_start_inside_a_query_target_lands_exactly_as_before() {
    let max_travel = Fix128::from_ratio(MAX_TRAVEL.0, MAX_TRAVEL.1);
    let slab = |p: Vec3Fix| {
        let inside = p.y < Fix128::ZERO && p.y > Fix128::from_int(-1);
        inside.then_some(Vec3Fix::UNIT_Y)
    };
    let mut h = Sha256::new();
    let mut n = 0;
    for depth_mm in [0.5f32, 3.0, 7.0, 19.0] {
        let mut ps = one_drop([0.0, -depth_mm / 1000.0, 0.0], [0.4, -6.5, 0.0]);
        let mut rng = DeterministicRng::new(1);
        let targets = [LandingTarget::Query(&slab)];
        let ev = ps
            .step_with_landing(Fix128::from_ratio(1, 60), &mut rng, &targets, max_travel, 0)
            .expect("a query target is always read");
        assert_eq!(ev.len(), 1);
        hash_event(&mut h, &ev[0]);
        n += 1;
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    println!("query starts inside: {n} landings, digest {hex}");
    assert_eq!(n, 4);
    assert_eq!(hex, QUERY_INSIDE);
}

const QUERY_INSIDE: &str = "54235687e3bf6bbf365318278f2bc1585bb4b909a43353ec8309886d0e853b1b";

fn land_once(field: &ClosureSdf, at: [f32; 3]) -> Result<Vec<LandingEvent>, LandingRefusal> {
    let max_travel = Fix128::from_ratio(MAX_TRAVEL.0, MAX_TRAVEL.1);
    let mut ps = one_drop(at, [0.0, -6.5, 0.0]);
    let mut rng = DeterministicRng::new(1);
    let targets = [LandingTarget::Field(field)];
    ps.step_with_landing(Fix128::from_ratio(1, 60), &mut rng, &targets, max_travel, 0)
}

/// oracle: the number of projections, [`START_PROJECTIONS`], is what the slowest field a start must still be put on
/// by needs. That field reads its distance at half the true one (Lipschitz ½, exact normal): each projection moves the
/// point half its true depth, so the reading halves each time. A start read at just under `max_travel` (the deepest
/// within reach, 2 `max_travel` deep in truth) needs the reading under `max_travel / 2^24`: 24 projections, and 23 are
/// not enough. The level y = 0 is read near the origin (x = z = 0), where the f32 floor is far below that
#[test]
fn the_slowest_field_within_reach_needs_every_projection() {
    assert_eq!(START_PROJECTIONS, 24, "the count the doc derives");
    let half = ClosureSdf::new(|_, y, _| y * 0.5, |_, _, _| (0.0, 1.0, 0.0));
    let max_travel = MAX_TRAVEL.0 as f32 / MAX_TRAVEL.1 as f32;
    // read at 0.99 max_travel: 0.99 / 2^23 of max_travel is still above max_travel / 2^24, 0.99 / 2^24 is not
    let at = [0.0, -2.0 * 0.99 * max_travel, 0.0];
    let ev = land_once(&half, at).expect("the slowest field within reach is put on its surface");
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].time_in_step, Fix128::ZERO);
    let read = ev[0].position.y.to_f64() * 0.5;
    let tolerance = f64::from(max_travel) / f64::from(1u32 << LANDING_BISECTIONS);
    assert!(
        read.abs() <= tolerance,
        "read {read:e} from the surface after the projections, the tolerance is {tolerance:e}"
    );
    assert!(
        read.abs() > tolerance / 2.2,
        "read {read:e}: the last projection was needed (each halves the reading)"
    );
}

/// oracle: a normal that does not point out of the surface (here it flips across, x one way then back) moves the
/// point without bringing it nearer: the first such projection is refused, not repeated up to the cap
#[test]
fn a_projection_that_does_not_bring_the_start_nearer_is_refused() {
    let across = ClosureSdf::new(
        |_, y, _| y,
        |x, _, _| (if x >= 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0),
    );
    let got = land_once(&across, [0.001, -0.005, 0.0]);
    assert!(
        matches!(
            got,
            Err(LandingRefusal::StartUnsettled {
                target: 0,
                failure: SettleFailure::NotDecreasing { projection: 1 },
                ..
            })
        ),
        "the first projection that does not bring it nearer is refused, got {got:?}"
    );
}

/// oracle: within the field's reading floor the distance no longer falls (this field reads whole steps of 1e-7 m,
/// under 8 f32 ulps of the coordinates at x = 0.5): a start that close is put on the surface though the next reading
/// is no smaller. The floor is checked before the fall, or such a start would be refused
#[test]
fn a_start_within_the_reading_floor_lands_though_the_reading_does_not_fall() {
    // the reading rounds away from zero to a whole number of 1e-7 m
    let stepped = ClosureSdf::new(
        |_, y, _| {
            let q = 1e-7_f32;
            let k = (y.abs() / q).ceil().max(1.0);
            if y < 0.0 {
                -k * q
            } else {
                k * q
            }
        },
        |_, _, _| (0.0, 1.0, 0.0),
    );
    let floor = 8.0 * f64::from(f32::EPSILON) * 0.5;
    assert!(
        1e-7 < floor,
        "the reading's step is under the floor at x = 0.5"
    );
    let ev = land_once(&stepped, [0.5, -0.5e-7, 0.0]).expect("a start within the floor lands");
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].time_in_step, Fix128::ZERO);
}

/// oracle: the reading floor is 8 f32 ulps of the largest coordinate in magnitude, whichever axis it lies on and
/// whatever its sign. A field that reads whole steps of `q = 1e-4` m is put on its surface from a start `q / 2` inside
/// at x = 0.01, |z| = 1000: there the floor is `8 * 2^9 * 2^-23 = 2^-11` (4.9e-4 m, above `q`), so the first
/// projection, to `y0 + q`, is accepted though the reading there is `q` again. Were the floor taken from x and y alone
/// (0.01: `8 * 2^-7 * 2^-23 = 2^-27`, 7.5e-9 m, under `q`) the reading would not fall and the start would be refused.
/// z = -1000 is the case that tells the coordinate's magnitude from its signed value; z = +1000 is its twin
#[test]
fn a_start_within_a_floor_set_by_a_large_z_lands_with_either_sign_of_z() {
    let q = 1e-4_f32;
    let stepped = ClosureSdf::new(
        move |_, y, _| {
            let k = (y.abs() / q).ceil().max(1.0);
            if y < 0.0 {
                -k * q
            } else {
                k * q
            }
        },
        |_, _, _| (0.0, 1.0, 0.0),
    );
    let max_travel = f64::from(MAX_TRAVEL.0 as f32 / MAX_TRAVEL.1 as f32);
    let tolerance = max_travel / f64::from(1u32 << LANDING_BISECTIONS);
    let floor_at = |m: f64| 8.0 * m * f64::from(f32::EPSILON);
    // the powers of two at or below |z| = 1000 and x = 0.01
    let (large, small) = (512.0, 1.0 / 128.0);
    assert!(
        f64::from(q) <= tolerance + floor_at(large),
        "q is within the floor set by |z|"
    );
    assert!(
        f64::from(q) > tolerance + floor_at(small),
        "q is above the floor set by x and y alone"
    );
    let y0 = -0.5e-4_f32;
    // every sign is landed and checked before one assert, so a failure names each sign that failed
    let expected_y = Fix128::from_f32(y0) + Fix128::from_f32(q);
    let failures: Vec<String> = [-1000.0_f32, 1000.0]
        .into_iter()
        .filter_map(|z| {
            let start = [0.01, y0, z];
            let ev = match land_once(&stepped, start) {
                Ok(ev) => ev,
                Err(e) => return Some(format!("z = {z}: refused, {e:?}")),
            };
            if ev.len() != 1 {
                return Some(format!("z = {z}: {} landings, expected 1", ev.len()));
            }
            let e = &ev[0];
            // one projection by the reading -q along +y: y0 + q, x and z unchanged
            let mut wrong = Vec::new();
            if e.time_in_step != Fix128::ZERO {
                wrong.push(format!("time_in_step {:e}", e.time_in_step.to_f64()));
            }
            if e.position.x != Fix128::from_f32(start[0]) || e.position.z != Fix128::from_f32(z) {
                wrong.push(format!(
                    "x, z moved to {:e}, {:e}",
                    e.position.x.to_f64(),
                    e.position.z.to_f64()
                ));
            }
            if (e.position.y - expected_y).abs() > Fix128::from_f64(1e-15) {
                wrong.push(format!(
                    "y {:e}, expected {:e}",
                    e.position.y.to_f64(),
                    expected_y.to_f64()
                ));
            }
            if e.normal != Vec3Fix::from_f32(0.0, 1.0, 0.0).normalize() {
                wrong.push(format!("normal {:?}", e.normal));
            }
            (!wrong.is_empty()).then(|| format!("z = {z}: {}", wrong.join("; ")))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "a start within the floor set by |z| lands at y0 + q for both signs of z; failed: {}",
        failures.join(" | ")
    );
}

/// measurement: how fast projection along a field's normal closes on the surface where that normal is the mean of
/// two or three faces (the 2 mm difference normal on an edge's and a corner's medial plane), replayed here in f64
/// apart from the engine: each projection keeps `1 - 1/sqrt 2` (0.293) or `1 - 1/sqrt 3` (0.423) of the depth, less
/// than the ½ that [`START_PROJECTIONS`] is counted for. Printed per projection
#[test]
fn projection_on_a_medial_plane_closes_faster_than_halving() {
    let h = f64::from(H[0]);
    let dist = |p: [f64; 3]| {
        let q = [p[0].abs() - h, p[1].abs() - h, p[2].abs() - h];
        let o = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
        (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt() + q[0].max(q[1]).max(q[2]).min(0.0)
    };
    let normal = |p: [f64; 3]| {
        let e = 2e-3;
        let g = [
            dist([p[0] + e, p[1], p[2]]) - dist([p[0] - e, p[1], p[2]]),
            dist([p[0], p[1] + e, p[2]]) - dist([p[0], p[1] - e, p[2]]),
            dist([p[0], p[1], p[2] + e]) - dist([p[0], p[1], p[2] - e]),
        ];
        let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        [g[0] / l, g[1] / l, g[2] / l]
    };
    let mut compared = 0;
    for (place, expect) in [
        ("edge", 1.0 - 0.5f64.sqrt()),
        ("corner", 1.0 - (1.0f64 / 3.0).sqrt()),
    ] {
        for depth in [0.003f64, 0.007, 0.019] {
            let mut p = if place == "edge" {
                [h - depth, h - depth, 0.0]
            } else {
                [h - depth, h - depth, h - depth]
            };
            let mut seq = vec![dist(p).abs()];
            while seq.len() < 30 && seq[seq.len() - 1] > 1e-12 {
                let d = dist(p);
                let n = normal(p);
                p = [p[0] - n[0] * d, p[1] - n[1] * d, p[2] - n[2] * d];
                seq.push(dist(p).abs());
            }
            println!("{place} {depth} m: |d| per projection {seq:?}");
            for w in seq.windows(2).take(6) {
                if w[0] > 1e-9 {
                    compared += 1;
                    let r = w[1] / w[0];
                    assert!(
                        r < 0.5,
                        "{place} {depth}: a projection kept {r} of the depth"
                    );
                    assert!(
                        (r - expect).abs() < 0.02,
                        "{place} {depth}: kept {r}, the mean normal keeps {expect}"
                    );
                }
            }
        }
    }
    assert!(compared > 20, "{compared} projections compared");
}

/// oracle: a field slower than the worst ratio [`START_PROJECTIONS`] is counted for (it reads 0.49 of the true
/// distance, so each projection keeps 0.51 of it) is not put on its surface in that many projections from a start
/// read near `max_travel`: `0.99 · 0.51^24 = 9.5e-8` of `max_travel` is above the `2^-24 = 6.0e-8` accepted. It is
/// refused as not accepted, never left at the last point reached
#[test]
fn a_field_slower_than_the_worst_ratio_is_refused() {
    let slow = ClosureSdf::new(|_, y, _| y * 0.49, |_, _, _| (0.0, 1.0, 0.0));
    let max_travel = MAX_TRAVEL.0 as f32 / MAX_TRAVEL.1 as f32;
    let at = [0.0, -0.99 * max_travel / 0.49, 0.0];
    let got = land_once(&slow, at);
    assert!(
        matches!(
            got,
            Err(LandingRefusal::StartUnsettled {
                target: 0,
                failure: SettleFailure::NotAccepted,
                ..
            })
        ),
        "a field slower than the worst ratio is refused after the projections, got {got:?}"
    );
}
