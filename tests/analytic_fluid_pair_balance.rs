//! Every pair of fluid particles closer than the kernel radius is seen from both sides by the
//! viscosity, the cohesion and the vorticity, wherever the stages before them moved the two, and
//! across a periodic face by the density too.
//!
//! The neighbour grid holds the places the particles had when it was built, and a search covers
//! the cell of the asking place and its 26 neighbours. A particle moved across a cell edge after
//! the build looks round its new place while the others look for it round its old one, so a pair
//! nearly a kernel radius apart can be found from one side only: one particle feels the pair, the
//! other does not, and the summed speed changes though no pair changes it.
//!
//! oracle: the pair sums of the paper (Macklin & Mueller 2013, eq. 16 and 17; the cohesion of
//! Becker & Teschner 2007) written again in `f64` over all pairs, without a grid. The speeds
//! before a stage are those of the same scene with that stage off. The viscosity and the cohesion
//! are antisymmetric in the pair, so the summed speed keeps its value but for one rounding a
//! particle (the product with the coefficient), `n * 2^-64` a component.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the pair sums are evaluated in f64, outside the engine"
)]

use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient, PeriodicAxis};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use sha2::{Digest, Sha256};

type V = [f64; 3];

/// Kernel radius and cell side (m)
const H: f64 = 0.2;
/// Steps a second: a power of two, so the reciprocal of the step has no rounding
const RATE: i64 = 64;
/// The kernels are read down to `r = 0.999 h`, where `h^2 - r^2` has lost three of the nineteen
/// digits of `Fix128`, and the cube of it stands seven digits below that: eight digits are left
const CLOSE: f64 = 1e-8;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn vec3(v: V) -> Vec3Fix {
    Vec3Fix::new(fix(v[0]), fix(v[1]), fix(v[2]))
}

fn f64s(v: Vec3Fix) -> V {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}

fn dt() -> Fix128 {
    Fix128::from_ratio(1, RATE)
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add(a: V, b: V, scale: f64) -> V {
    [
        a[0] + b[0] * scale,
        a[1] + b[1] * scale,
        a[2] + b[2] * scale,
    ]
}

/// The cell of a place in a grid of side `H` with a cell corner on the origin
fn cell(p: Vec3Fix) -> [i64; 3] {
    f64s(p).map(|c| (c / H).floor() as i64)
}

/// Whether a search from cell `a` reads cell `b`
fn reads(a: [i64; 3], b: [i64; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    None,
    Viscosity,
    Cohesion,
    Vorticity,
}

const STAGES: [Stage; 3] = [Stage::Viscosity, Stage::Cohesion, Stage::Vorticity];

/// One substep of one iteration, no gravity, `stage` alone at coefficient 1
fn config(stage: Stage) -> FluidConfig {
    let on = |s: Stage| {
        if s == stage {
            Fix128::ONE
        } else {
            Fix128::ZERO
        }
    };
    FluidConfig {
        kernel_radius: Fix128::from_ratio(1, 5),
        iterations: 1,
        substeps: 1,
        gravity: Vec3Fix::ZERO,
        viscosity: on(Stage::Viscosity),
        surface_tension: on(Stage::Cohesion),
        vorticity_strength: on(Stage::Vorticity),
        ..FluidConfig::default()
    }
}

/// `m / rho_0` of `config`
fn volume(config: &FluidConfig) -> f64 {
    config.particle_mass.to_f64() / config.rest_density.to_f64()
}

/// The poly6 kernel at distance `r`
fn poly6(r: f64) -> f64 {
    let d = (H * H - r * r).max(0.0);
    315.0 / (64.0 * std::f64::consts::PI * H.powi(9)) * d * d * d
}

/// The slope of the spiky kernel at distance `r` (negative)
fn spiky(r: f64) -> f64 {
    let d = (H - r).max(0.0);
    -45.0 / (std::f64::consts::PI * H.powi(6)) * d * d
}

/// The change of every speed by `stage`, summed over all pairs and their periodic copies up to
/// three periods away
fn all_pairs(stage: Stage, places: &[Vec3Fix], speeds: &[Vec3Fix], config: &FluidConfig) -> Vec<V> {
    let step = 1.0 / RATE as f64;
    let vol = volume(config);
    let copies = config.periodic.map(|axis| match axis {
        Some(axis) => {
            let period = (axis.hi() - axis.lo()).to_f64();
            (-3..=3).map(|k| f64::from(k) * period).collect()
        }
        None => vec![0.0],
    });
    // (other particle, the way to it, its length) for every copy inside the kernel
    let near = |i: usize| {
        let mut found: Vec<(usize, V, f64)> = Vec::new();
        for (j, q) in places.iter().enumerate() {
            let way = f64s(*q - places[i]);
            for x in &copies[0] {
                for y in &copies[1] {
                    for z in &copies[2] {
                        let way = add(way, [*x, *y, *z], 1.0);
                        let r = dot(way, way).sqrt();
                        if r > 0.0 && r < H {
                            found.push((j, way, r));
                        }
                    }
                }
            }
        }
        found
    };
    let slip = |i: usize, j: usize| f64s(speeds[j] - speeds[i]);
    let curls: Vec<V> = (0..places.len())
        .map(|i| {
            near(i).iter().fold([0.0; 3], |sum, &(j, way, r)| {
                add(sum, cross(slip(i, j), way), vol * spiky(r) / r)
            })
        })
        .collect();
    (0..places.len())
        .map(|i| match stage {
            Stage::None => [0.0; 3],
            Stage::Viscosity => near(i).iter().fold([0.0; 3], |sum, &(j, _, r)| {
                add(sum, slip(i, j), vol * poly6(r))
            }),
            Stage::Cohesion => near(i).iter().fold([0.0; 3], |sum, &(_, way, r)| {
                add(sum, way, step * vol * poly6(r) / r)
            }),
            Stage::Vorticity => {
                let slope = near(i).iter().fold([0.0; 3], |sum, &(j, way, r)| {
                    let turning = dot(curls[j], curls[j]).sqrt();
                    add(sum, way, turning * vol * spiky(r) / r)
                });
                let length = dot(slope, slope).sqrt();
                if length == 0.0 {
                    return [0.0; 3];
                }
                add([0.0; 3], cross(slope, curls[i]), step / length)
            }
        })
        .collect()
}

fn sum(v: &[Vec3Fix]) -> Vec3Fix {
    v.iter().fold(Vec3Fix::ZERO, |sum, v| sum + *v)
}

/// `stage` of a scene against all pairs. `scene` builds the fluid for a configuration and steps
/// it once.
fn check_stage(name: &str, stage: Stage, scene: &dyn Fn(FluidConfig) -> Fluid) {
    let before = scene(config(Stage::None));
    let after = scene(config(stage));
    assert_eq!(
        before.positions, after.positions,
        "{name}: {stage:?} moved a place"
    );
    let expected = all_pairs(stage, &before.positions, &before.velocities, &after.config);
    let largest = expected
        .iter()
        .flatten()
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    assert!(largest > 0.0, "{name}: {stage:?} has nothing to change");
    for (i, expected) in expected.iter().enumerate() {
        let got = f64s(after.velocities[i] - before.velocities[i]);
        for (got, expected) in got.iter().zip(expected) {
            assert!(
                (got - expected).abs() <= CLOSE * largest,
                "{name}: {stage:?} changes particle {i} by {got} m/s, all pairs by {expected} m/s"
            );
        }
    }
    if stage != Stage::Vorticity {
        let left = sum(&after.velocities) - sum(&before.velocities);
        let bound = Fix128::from_raw(0, after.particle_count() as u64);
        for c in [left.x, left.y, left.z] {
            assert!(
                c.abs() <= bound,
                "{name}: {stage:?} changes the summed speed by {} m/s, the rounding bound is {} m/s",
                c.to_f64(),
                bound.to_f64()
            );
        }
    }
}

#[derive(Clone, Copy)]
enum Solid {
    /// `n p < d`, with the unit normal `n`
    Half([f32; 3], f32),
    /// `lo < x < hi`
    Slab(f32, f32),
}

impl Solid {
    fn collider(self) -> SdfCollider {
        let field = match self {
            Self::Half(n, d) => SdfCollider::new_static(
                Box::new(ClosureSdf::new(
                    move |x, y, z| n[0] * x + n[1] * y + n[2] * z - d,
                    move |_, _, _| (n[0], n[1], n[2]),
                )),
                Vec3Fix::ZERO,
                QuatFix::IDENTITY,
            ),
            Self::Slab(lo, hi) => SdfCollider::new_static(
                Box::new(ClosureSdf::new(
                    move |x, _, _| (lo - x).max(x - hi),
                    move |x, _, _| (if x - hi > lo - x { 1.0 } else { -1.0 }, 0.0, 0.0),
                )),
                Vec3Fix::ZERO,
                QuatFix::IDENTITY,
            ),
        };
        field.expect("a field without walls")
    }
}

/// Two particles, given by where they would be after the step if nothing touched them, and what
/// touches the first one on its way
#[derive(Clone)]
struct Pair {
    name: &'static str,
    free: [V; 2],
    speeds: [V; 2],
    tank: Option<V>,
    /// each solid with its friction coefficient
    solids: Vec<(Solid, i64)>,
}

impl Pair {
    fn stepped(&self, config: FluidConfig) -> Fluid {
        let speeds = self.speeds.map(vec3);
        let places = [0, 1].map(|i| vec3(self.free[i]) - speeds[i] * dt());
        let mut fluid = Fluid::new(places.to_vec(), config);
        fluid.velocities.copy_from_slice(&speeds);
        if let Some(lower) = self.tank {
            fluid = fluid
                .with_tank(vec3(lower), vec3([10.0; 3]))
                .expect("a tank with a size");
        }
        for (k, &(solid, mu)) in self.solids.iter().enumerate() {
            // the map of the density stands far away: the contact alone holds the particles
            fluid = fluid
                .with_sdf_body(solid.collider(), vec3([20.0; 3]), vec3([20.1; 3]))
                .expect("a field without walls");
            let mu = FrictionCoefficient::new(Fix128::from_int(mu)).expect("not negative");
            assert!(fluid.set_body_friction(k, mu));
        }
        fluid.step(dt()).expect("a field without walls");
        fluid
    }

    /// The first particle left the cell it had in the last build, the second did not, and only a
    /// search from the first finds the pair in that build
    fn crosses(&self) {
        let fluid = self.stepped(config(Stage::None));
        let built = [0, 1].map(|i| cell(vec3(self.free[i])));
        let now = [0, 1].map(|i| cell(fluid.positions[i]));
        assert_eq!(built[1], now[1], "{}: the second one moved", self.name);
        assert!(!reads(now[1], built[0]), "{}: no crossing", self.name);
        assert!(reads(now[0], built[1]), "{}: too far apart", self.name);
    }
}

/// The crossing is made by one thing in each scene, so a grid built too early for it is seen
fn crossings() -> Vec<Pair> {
    vec![
        Pair {
            name: "the last iteration (the tank wall)",
            free: [[-0.05, 0.1, 0.1], [0.25, 0.1, 0.1]],
            speeds: [[-9.6, 1.0, 0.5], [0.0, -1.0, 0.3]],
            tank: Some([0.1, -10.0, -10.0]),
            solids: vec![],
        },
        Pair {
            name: "the contact",
            free: [[-0.05, 0.1, 0.1], [0.25, 0.1, 0.1]],
            speeds: [[-1.0, 1.0, 0.5], [0.0, -1.0, 0.3]],
            tank: None,
            solids: vec![(Solid::Half([1.0, 0.0, 0.0], 0.1), 0)],
        },
        Pair {
            name: "the shift of the friction",
            free: [[0.25, 0.05, 0.1], [-0.04, 0.12, 0.1]],
            speeds: [[6.4, -4.48, 0.0], [0.0, 0.3, 0.5]],
            tank: None,
            solids: vec![(Solid::Half([0.0, 1.0, 0.0], 0.1), 2)],
        },
        Pair {
            name: "the contact after the friction",
            free: [[0.62, 0.05, 0.1], [0.205, 0.12, 0.1]],
            speeds: [[41.6, -4.48, 0.0], [0.0, 0.3, 0.5]],
            tank: None,
            solids: vec![
                (Solid::Half([0.0, 1.0, 0.0], 0.1), 20),
                (Solid::Half([1.0, 0.0, 0.0], 0.01), 0),
            ],
        },
        Pair {
            name: "the tank after the contact",
            free: [[0.012, -0.01, 0.1], [0.202, 0.205, 0.1]],
            speeds: [[-0.5, -0.3, 0.4], [0.2, -0.1, 0.5]],
            tank: Some([0.01, -10.0, -10.0]),
            solids: vec![(Solid::Half([-0.1, 0.994_987_4, 0.0], 0.17), 0)],
        },
    ]
}

fn balanced_after_a_crossing(stage: Stage) {
    for pair in crossings() {
        pair.crosses();
        check_stage(pair.name, stage, &|config| pair.stepped(config));
    }
}

#[test]
fn the_viscosity_sees_a_pair_from_both_sides_after_every_kind_of_crossing() {
    balanced_after_a_crossing(Stage::Viscosity);
}

#[test]
fn the_cohesion_sees_a_pair_from_both_sides_after_every_kind_of_crossing() {
    balanced_after_a_crossing(Stage::Cohesion);
}

#[test]
fn the_vorticity_sees_a_pair_from_both_sides_after_every_kind_of_crossing() {
    balanced_after_a_crossing(Stage::Vorticity);
}

/// The 26 ways out of a cell: faces, edges and corners
fn ways() -> Vec<[i8; 3]> {
    let mut ways = Vec::new();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                if [x, y, z] != [0, 0, 0] {
                    ways.push([x, y, z]);
                }
            }
        }
    }
    ways
}

/// A pair across the border of cell `[0, H)^3` on the way `way`. With `pushed`, a contact moves
/// the first particle there from the cell behind; without, it flies there freely.
fn across(way: [i8; 3], pushed: bool) -> Pair {
    // `up` counts from the lower border of the cell along the way
    let place = |up: f64| {
        way.map(|w| match w {
            1 => up,
            -1 => H - up,
            _ => H / 2.0,
        })
    };
    let steps = way.map(f32::from);
    let length = steps.iter().map(|c| c * c).sum::<f32>().sqrt();
    let n = steps.map(|c| c / length);
    let at = place(0.19).map(|c| c as f32);
    let d = n[0] * at[0] + n[1] * at[1] + n[2] * at[2];
    Pair {
        name: "across the border of a cell",
        free: [place(if pushed { -0.01 } else { 0.19 }), place(0.21)],
        speeds: [[0.3, 0.5, -0.2], [-0.2, 0.1, 0.4]],
        tank: None,
        solids: if pushed {
            vec![(Solid::Half(n, d), 0)]
        } else {
            vec![]
        },
    }
}

#[test]
fn a_pair_across_every_face_edge_and_corner_of_a_cell_is_seen_from_both_sides() {
    let ways = ways();
    assert_eq!(ways.len(), 26);
    for way in ways {
        let pair = across(way, true);
        pair.crosses();
        for stage in STAGES {
            check_stage(&format!("{way:?}"), stage, &|config| pair.stepped(config));
        }
    }
}

fn axis(lo: f64, hi: f64) -> Option<PeriodicAxis> {
    Some(PeriodicAxis::new(fix(lo), fix(hi)).expect("a range with a length"))
}

/// The contact brings the first particle within `h` of the end of the period: a copy of it on
/// the other side exists only in a grid built after that. Nobody stands outside the range.
#[test]
fn a_pair_across_a_periodic_face_is_seen_from_both_sides_after_a_contact() {
    let pair = Pair {
        name: "a contact near a periodic face",
        free: [[0.79, 0.1, 0.1], [0.015, 0.1, 0.1]],
        speeds: [[-0.1, 0.5, -0.2], [0.1, 0.1, 0.4]],
        tank: None,
        solids: vec![(Solid::Slab(0.5, 0.99), 0)],
    };
    for stage in STAGES {
        check_stage(pair.name, stage, &|config| {
            pair.stepped(FluidConfig {
                periodic: [axis(0.0, 1.0), None, None],
                ..config
            })
        });
    }
}

/// `free` places reached in one step of a periodic fluid without solids or a tank
fn flown(free: &[V], speeds: &[V], config: FluidConfig) -> Fluid {
    let speeds: Vec<Vec3Fix> = speeds.iter().map(|v| vec3(*v)).collect();
    let places = free
        .iter()
        .zip(&speeds)
        .map(|(p, v)| vec3(*p) - *v * dt())
        .collect();
    let mut fluid = Fluid::new(places, config);
    fluid.velocities.clone_from(&speeds);
    fluid.step(dt()).expect("no solid");
    fluid
}

/// The density at each place, summed over all pairs and periodic copies
fn check_density(name: &str, fluid: &Fluid) {
    let m = fluid.config.particle_mass.to_f64();
    let period = fluid
        .config
        .periodic
        .map(|a| a.map_or(0.0, |a| (a.hi() - a.lo()).to_f64()));
    let copies = |l: f64| if l > 0.0 { -3..=3 } else { 0..=0 };
    for (i, p) in fluid.positions.iter().enumerate() {
        let mut expected = 0.0;
        for q in &fluid.positions {
            let way = f64s(*q - *p);
            for x in copies(period[0]) {
                for y in copies(period[1]) {
                    for z in copies(period[2]) {
                        let way = [
                            way[0] + f64::from(x) * period[0],
                            way[1] + f64::from(y) * period[1],
                            way[2] + f64::from(z) * period[2],
                        ];
                        expected += m * poly6(dot(way, way).sqrt());
                    }
                }
            }
        }
        let got = fluid.densities[i].to_f64();
        assert!(
            (got - expected).abs() <= 1e-10 * expected,
            "{name}: particle {i} reads {got} kg/m^3, all pairs give {expected} kg/m^3"
        );
    }
    assert!(
        fluid
            .densities
            .iter()
            .all(|d| *d < fluid.config.rest_density),
        "{name}: the constraint would move the pair"
    );
}

/// One particle has just left the range (its place is wrapped at the end of the step), the other
/// stands 0.975 h away on the far side: over a face, an edge and a corner of the range, out at
/// either end, the long way along each axis. The masks are the axes it left along.
fn over_the_end() -> Vec<(Axes, Two)> {
    let mut pairs = Vec::new();
    for mask in 1..8 {
        let left = [0, 1, 2].map(|a| (mask >> a) & 1 == 1);
        for long in (0..3).filter(|a| left[*a]) {
            for low_end in [false, true] {
                let place = |on_long: f64, on_other: f64| {
                    [0, 1, 2].map(|a| {
                        let c = match (left[a], a == long) {
                            (false, _) => 0.5,
                            (true, true) => on_long,
                            (true, false) => on_other,
                        };
                        if low_end {
                            1.0 - c
                        } else {
                            c
                        }
                    })
                };
                pairs.push((left, [place(1.01, 1.01), place(0.205, 0.015)]));
            }
        }
    }
    pairs
}

/// Which axes have a period
type Axes = [bool; 3];

/// The places of two particles
type Two = [V; 2];

const DRIFT: [V; 2] = [[0.3, 0.5, -0.2], [-0.2, 0.1, 0.4]];

fn on_axes(periodic: Axes, config: FluidConfig) -> FluidConfig {
    FluidConfig {
        periodic: periodic.map(|on| if on { axis(0.0, 1.0) } else { None }),
        ..config
    }
}

#[test]
fn the_density_sees_a_pair_from_both_sides_with_one_particle_outside_the_period() {
    let pairs = over_the_end();
    assert_eq!(pairs.len(), 24);
    for (left, free) in pairs {
        let fluid = flown(&free, &DRIFT, on_axes(left, config(Stage::None)));
        check_density(&format!("{free:?}"), &fluid);
    }
}

#[test]
fn every_stage_sees_a_pair_from_both_sides_with_one_particle_outside_the_period() {
    for (left, free) in over_the_end() {
        for stage in STAGES {
            check_stage(&format!("{free:?}"), stage, &|config| {
                flown(&free, &DRIFT, on_axes(left, config))
            });
        }
    }
}

/// A period of 0.75 h: a particle meets its own copies, and the other particle more than once
#[test]
fn a_period_shorter_than_the_kernel_radius_counts_every_copy() {
    let free = [[0.16, 0.1, 0.1], [0.055, 0.1, 0.1]];
    let short = |config| FluidConfig {
        periodic: [axis(0.0, 0.15), None, None],
        ..config
    };
    check_density(
        "a short period",
        &flown(&free, &DRIFT, short(config(Stage::None))),
    );
    for stage in [Stage::Viscosity, Stage::Cohesion] {
        check_stage("a short period", stage, &|config| {
            flown(&free, &DRIFT, short(config))
        });
    }
}

/// Eight particles round a corner of the period, pressed together, with every stage on: written
/// down a thousand periods away they move bit for bit as inside the range
#[test]
fn a_place_a_thousand_periods_out_gives_the_bits_of_its_place_inside() {
    let all = FluidConfig {
        iterations: 3,
        viscosity: Fix128::from_ratio(3, 10),
        surface_tension: Fix128::ONE,
        vorticity_strength: Fix128::ONE,
        periodic: [axis(0.0, 1.0); 3],
        ..config(Stage::None)
    };
    let far = Fix128::from_int(1000);
    let run = |out: bool, config: FluidConfig| {
        let mut places = Vec::new();
        let mut speeds = Vec::new();
        for i in 0..8_i64 {
            let bit = |a: i64| (i >> a) & 1;
            let inside = |a: i64| if bit(a) == 1 { fix(0.975) } else { fix(0.025) };
            let periods = |k: i64| {
                if out {
                    far * Fix128::from_int(k)
                } else {
                    Fix128::ZERO
                }
            };
            places.push(Vec3Fix::new(
                inside(0) + periods(bit(0)),
                inside(1) - periods(bit(1)),
                inside(2) + periods(i % 3 - 1),
            ));
            speeds.push(Vec3Fix::new(
                Fix128::from_ratio(i - 3, 10),
                Fix128::from_ratio((i * i) % 5 - 2, 10),
                Fix128::from_ratio(i % 3 - 1, 10),
            ));
        }
        let mut fluid = Fluid::new(places, config);
        fluid.velocities.clone_from(&speeds);
        fluid.step(dt()).expect("no solid");
        fluid
    };
    let (inside, outside) = (run(false, all), run(true, all));
    let loose = FluidConfig {
        iterations: 0,
        ..all
    };
    assert_ne!(
        inside.positions,
        run(false, loose).positions,
        "nothing pressed the particles apart"
    );
    assert_eq!(inside.densities, outside.densities, "densities");
    assert_eq!(inside.velocities, outside.velocities, "speeds");
    assert_eq!(inside.positions, outside.positions, "places");
}

/// The same with a period of 0.75 h: here the particle's own entry in the grid, one period from
/// where it looks, is one of its copies
#[test]
fn a_place_one_short_period_out_gives_the_bits_of_its_place_inside() {
    let run = |out: bool, iterations: usize| {
        let base = config(Stage::Viscosity);
        let config = FluidConfig {
            iterations,
            particle_mass: base.particle_mass * Fix128::from_int(4),
            surface_tension: Fix128::ONE,
            vorticity_strength: Fix128::ONE,
            periodic: [axis(0.0, 0.15), None, None],
            ..base
        };
        let period = if out { fix(0.15) } else { Fix128::ZERO };
        let first = Vec3Fix::new(fix(0.01) + period, fix(0.1), fix(0.1));
        let mut fluid = Fluid::new(vec![first, vec3([0.055, 0.12, 0.11])], config);
        fluid.velocities = DRIFT.map(vec3).to_vec();
        fluid.step(dt()).expect("no solid");
        fluid
    };
    let (inside, outside) = (run(false, 2), run(true, 2));
    assert_ne!(
        inside.positions,
        run(false, 0).positions,
        "nothing pressed the particles apart"
    );
    assert_eq!(inside.densities, outside.densities, "densities");
    assert_eq!(inside.velocities, outside.velocities, "speeds");
    assert_eq!(inside.positions, outside.positions, "places");
}

/// Two particles on one place are a pair like any other: the weight is `W(0)`
#[test]
fn two_particles_on_one_place_share_their_speeds() {
    let speeds = [[0.5, 0.25, -0.5], [-0.5, 0.75, 0.25]];
    // both arrive there with the step: the speeds and the step are powers of two
    let fluid = flown(&[[0.1; 3]; 2], &speeds, config(Stage::Viscosity));
    assert_eq!(fluid.positions[0], fluid.positions[1], "they did not meet");
    let weight = volume(&fluid.config) * poly6(0.0);
    for i in 0..2 {
        let slip = add(speeds[1 - i], speeds[i], -1.0);
        let expected = add(speeds[i], slip, weight);
        for (got, expected) in f64s(fluid.velocities[i]).iter().zip(expected) {
            assert!(
                (got - expected).abs() < 1e-9,
                "particle {i}: {got} m/s, expected {expected} m/s"
            );
        }
    }
}

/// Without iterations and with every coefficient 0 a step still reads no grid of an earlier one,
/// which may name boundary particles that are gone
#[test]
fn a_step_never_reads_the_grid_of_an_earlier_step() {
    let mut fluid = Fluid::new(
        vec![vec3([0.1; 3])],
        FluidConfig {
            iterations: 0,
            ..config(Stage::Viscosity)
        },
    )
    .with_boundary(vec![vec3([0.1, 0.05, 0.1]); 3]);
    fluid.velocities[0] = vec3([0.5, 0.0, 0.0]);
    fluid.step(dt()).expect("no solid");
    fluid.boundary.clear();
    fluid.config.viscosity = Fix128::ZERO;
    fluid.step(dt()).expect("no solid");
    assert_eq!(
        fluid.positions[0],
        vec3([0.1; 3]) + vec3([0.015_625, 0.0, 0.0])
    );
}

/// Farther apart than the kernel radius nothing acts, crossing or not
#[test]
fn a_pair_farther_apart_than_the_kernel_radius_gives_exactly_nothing() {
    let mut pair = crossings().swap_remove(1);
    pair.free[1][0] = 0.3005;
    for stage in STAGES {
        let (off, on) = (
            pair.stepped(config(Stage::None)),
            pair.stepped(config(stage)),
        );
        assert_eq!(off.velocities, on.velocities, "{stage:?}");
    }
}

fn digest(fluids: &[Fluid]) -> String {
    let mut hash = Sha256::new();
    for fluid in fluids {
        for v in fluid.positions.iter().chain(&fluid.velocities) {
            for c in [v.x, v.y, v.z] {
                hash.update(c.hi.to_le_bytes());
                hash.update(c.lo.to_le_bytes());
            }
        }
        for d in &fluid.densities {
            hash.update(d.hi.to_le_bytes());
            hash.update(d.lo.to_le_bytes());
        }
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// A scene in which no pair is missed keeps the bits it had with one grid for the whole
/// substep. Recorded with that grid.
#[test]
fn scenes_without_a_missed_pair_keep_their_bits() {
    let mut quiet = Vec::new();
    for way in ways() {
        for stage in STAGES {
            quiet.push(across(way, false).stepped(config(stage)));
        }
    }
    let inside = [[0.95, 0.5, 0.5], [0.05, 0.52, 0.5]];
    let periodic: Vec<Fluid> = STAGES
        .map(|stage| flown(&inside, &DRIFT, on_axes([true; 3], config(stage))))
        .into();
    // every coefficient 0: the crossings themselves, no stage reads the grid after them
    let off: Vec<Fluid> = crossings()
        .iter()
        .map(|pair| pair.stepped(config(Stage::None)))
        .collect();
    let got = [digest(&quiet), digest(&periodic), digest(&off)];
    println!("QUIET {got:?}");
    assert_eq!(got, QUIET);
}

const QUIET: [&str; 3] = [
    "837883055edf9cff1157ad5844dcc990e5ac1c967111512bacf092acdc3bb6e0",
    "7dd078cb8d0b394099a61d4639febe88e38d432427d51b342fad8a60633533f2",
    "924e30bfd2a25b9743a4853c99e839127aad1171c667b93fb09205073c6e77e1",
];

/// 250 particles sliding over a floor with a coefficient of friction of 2, stored just before a
/// step in which a grid built before the contact misses a pair: positions, then velocities, each
/// component as the `i64` and `u64` words of its `Fix128`, little endian. The state is the first
/// step after the body was set in motion at 3 m/s from rest.
const STATE: &[u8] = include_bytes!("fixtures/fluid_pair_missed_250.bin");
const STATE_SHA256: &str = "e0ceff997b831c584af9a4a1c8989a40010f9b20268144d9486424328ff566cc";

#[test]
fn the_stored_state_is_the_recorded_one() {
    let found: String = Sha256::digest(STATE)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(found, STATE_SHA256);
}

/// Viscosity, cohesion and vorticity
type Stages = [Fix128; 3];

/// One step of the stored body with a viscosity, a cohesion and a vorticity
fn stored_body_stepped([viscosity, cohesion, vorticity]: Stages) -> Fluid {
    let words: Vec<Fix128> = STATE
        .chunks_exact(16)
        .map(|w| {
            let (hi, lo) = w.split_at(8);
            Fix128::from_raw(
                i64::from_le_bytes(hi.try_into().expect("eight bytes")),
                u64::from_le_bytes(lo.try_into().expect("eight bytes")),
            )
        })
        .collect();
    let vectors: Vec<Vec3Fix> = words
        .chunks_exact(3)
        .map(|c| Vec3Fix::new(c[0], c[1], c[2]))
        .collect();
    assert_eq!(vectors.len(), 500);
    let (places, speeds) = vectors.split_at(250);
    let s = Fix128::from_ratio(53, 1000);
    let (h, rho) = (s + s, Fix128::from_int(1000));
    let side = 0.6;
    let mut fluid = Fluid::new(
        places.to_vec(),
        FluidConfig {
            kernel_radius: h,
            rest_spacing: s,
            particle_mass: FluidConfig::lattice_mass(rho, h, s),
            substeps: 1,
            iterations: 4,
            viscosity,
            surface_tension: cohesion,
            vorticity_strength: vorticity,
            gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
            ..FluidConfig::default()
        },
    )
    .with_sdf_body(
        Solid::Half([0.0, 1.0, 0.0], 0.0).collider(),
        vec3([-side, -0.159, -side]),
        vec3([side, 0.212, side]),
    )
    .expect("a field without walls");
    let mu = FrictionCoefficient::new(Fix128::from_int(2)).expect("not negative");
    assert!(fluid.set_body_friction(0, mu));
    fluid.velocities.copy_from_slice(speeds);
    fluid
        .step(Fix128::from_ratio(1, 60))
        .expect("a field without walls");
    fluid
}

/// The pair is missed in a body in ordinary motion, not only in scenes made for it: with a grid
/// built before the contact the viscosity changes one component of the summed speed by 0.003 m/s in
/// this step
#[test]
fn the_viscosity_keeps_the_summed_speed_of_a_sliding_body() {
    let (off, on) = (
        stored_body_stepped([Fix128::ZERO; 3]),
        stored_body_stepped([Fix128::ONE, Fix128::ZERO, Fix128::ZERO]),
    );
    assert_eq!(off.positions, on.positions, "the viscosity moved a place");
    assert_ne!(off.velocities, on.velocities, "the viscosity does nothing");
    let left = sum(&on.velocities) - sum(&off.velocities);
    let bound = Fix128::from_raw(0, 250);
    for c in [left.x, left.y, left.z] {
        assert!(
            c.abs() <= bound,
            "the viscosity changes the summed speed by {} m/s, the rounding bound is {} m/s",
            c.to_f64(),
            bound.to_f64()
        );
    }
}

/// The stored body after one step with each stage alone and with all three, then a pair over each
/// face, edge and corner of a period with all three
const PAIR_DIGEST: &str = "617b6cead7a5265f5a13136f5bd7f7c2789d5ad12fb4ba017d804b8c92a7d100";

/// The pinned bits of steps in which a grid built before the contact, or a search from outside the
/// period, misses a pair: the same on every platform
#[test]
fn steps_with_pairs_that_were_missed_are_pinned() {
    let (off, on) = (Fix128::ZERO, Fix128::ONE);
    let mut stepped = Vec::new();
    for stages in [[on, off, off], [off, on, off], [off, off, on], [on; 3]] {
        stepped.push(stored_body_stepped(stages));
    }
    let all = FluidConfig {
        viscosity: on,
        surface_tension: on,
        vorticity_strength: on,
        ..config(Stage::None)
    };
    for (left, free) in over_the_end() {
        stepped.push(flown(&free, &DRIFT, on_axes(left, all)));
    }
    assert_eq!(stepped.len(), 4 + 24);
    let hex = digest(&stepped);
    println!("pair digest {hex}");
    assert_eq!(hex, PAIR_DIGEST);
}
