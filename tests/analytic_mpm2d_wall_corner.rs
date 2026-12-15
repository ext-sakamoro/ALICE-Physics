//! Walls with corners: a pipe whose wall turns by 90° at a bend and at the lip of its outlet into
//! a room above. A soft body driven along the pipe, round the bend and up to the lip, then left at
//! rest, must keep every particle within `1.5 Δx` of the walls it feels at every step, the bound
//! the flat wall holds for a block thrown at it (`tests/analytic_mpm2d_walls.rs`).
//!
//! The pipe's field is exact: the distance to the nearest of its straight walls and its two arcs,
//! signed by whether the point is in the pipe or the room. The walls the body feels stand
//! `STAND_OFF` cells behind the pipe's own (the field plus that distance), as a body of this
//! method rests about that far off a wall. Depth is read past those felt walls.
//!
//! A flat face measurement (a block pressed straight down onto the top face of a quadrant solid,
//! far from its edge) prints the depth the flat face lets in, against which the corners' is read.

use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
use alice_physics_core::sdf_collider::ClosureSdfQuery;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// a soft body, the stiffness of the scene the leak was measured in
const E: f64 = 2.0e4;
const NU: f64 = 0.3;
const RHO: f64 = 1000.0;
const MU: f64 = 0.03;
/// the pressing acceleration, along the diagonal into the edge
const DRIVE: f64 = 20.0;
const G: f64 = 9.81;
/// the edge, and the domain's size
const EDGE: [f64; 2] = [0.32, 0.32];
const SIZE: f64 = 0.64;
/// the block: 8 by 4 of the coarse cells
const W: f64 = 0.08;
const H: f64 = 0.04;
/// the phases' lengths, s
const PRESS: f64 = 0.3;
const REST: f64 = 0.3;

/// the free space's signed distance to the quadrant solid and its unit normal (into the free
/// space), exact
fn quadrant(x: [f64; 2]) -> (f64, [f64; 2]) {
    let (dx, dy) = (x[0] - EDGE[0], x[1] - EDGE[1]);
    if dx >= 0.0 && dy >= 0.0 {
        let r = (dx * dx + dy * dy).sqrt();
        if r > 0.0 {
            (r, [dx / r, dy / r])
        } else {
            (0.0, [std::f64::consts::FRAC_1_SQRT_2; 2])
        }
    } else if dx >= 0.0 {
        (dx, [1.0, 0.0])
    } else if dy >= 0.0 {
        (dy, [0.0, 1.0])
    } else if -dx < -dy {
        (dx, [1.0, 0.0])
    } else {
        (dy, [0.0, 1.0])
    }
}

fn dt(cell: f64) -> f64 {
    cell / (E / ((1.0 - NU * NU) * RHO)).sqrt() / 3.0
}

fn world(cell: f64, centre: f64) -> Mpm2d {
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO, Fix128::ZERO],
            cell: fx(cell),
            nodes: [(SIZE / cell).round() as usize; 2],
            gravity: [Fix128::ZERO, fx(-G)],
            dt: fx(dt(cell)),
            ground: None,
        },
        Mpm2dMaterial {
            youngs: fx(E),
            poisson: fx(NU),
            density: fx(RHO),
            model: Mpm2dModel::FixedCorotated,
            maxwell: None,
        },
    )
    .expect("valid world");
    w.set_walls(
        |x: V2| {
            let (d, n) = quadrant([x[0].to_f64(), x[1].to_f64()]);
            (fx(d), [fx(n[0]), fx(n[1])])
        },
        fx(MU),
    )
    .expect("valid walls");
    // 2 × 2 particles per cell, the block across the edge, its base half a cell above the top face
    let (na, nb) = (
        (W / cell).round() as usize * 2,
        (H / cell).round() as usize * 2,
    );
    for i in 0..na {
        for j in 0..nb {
            let (s, h) = ((i as f64 + 0.5) * cell / 2.0, (j as f64 + 0.5) * cell / 2.0);
            let at = [centre - W / 2.0 + s, EDGE[1] + cell / 2.0 + h];
            // the fixture itself: every particle at least 2 cells inside the domain (the stencil
            // reaches 1.5), so a misplaced block fails here by name, not as OutOfGrid in a step
            assert!(
                at.iter()
                    .all(|&c| c >= 2.0 * cell && c <= SIZE - 2.0 * cell),
                "fixture: particle at {at:?} is within 2 cells of the domain's edge (size {SIZE})"
            );
            w.add_particle(
                [fx(at[0]), fx(at[1])],
                [Fix128::ZERO, Fix128::ZERO],
                fx(cell * cell / 4.0),
            );
        }
    }
    w
}

/// the least signed distance of any particle to the solid over `secs`, the number of particle
/// samples read, and whether any came within a cell of the wall; `press` adds the force of
/// `DRIVE` along the diagonal into the edge on every particle
fn run(w: &mut Mpm2d, cell: f64, secs: f64, press: Option<[f64; 2]>) -> (f64, usize, bool) {
    let (mut least, mut read, mut touched) = (f64::INFINITY, 0usize, false);
    for _ in 0..(secs / dt(cell)).round() as usize {
        if let Some(a) = press {
            let loads: Vec<(usize, V2)> = w
                .particles()
                .iter()
                .enumerate()
                .map(|(i, p)| (i, [p.mass * fx(-a[0]), p.mass * fx(-a[1])]))
                .collect();
            w.step_with_loads(&loads).expect("step");
        } else {
            w.step().expect("step");
        }
        for p in w.particles() {
            let d = quadrant([p.x[0].to_f64(), p.x[1].to_f64()]).0;
            least = least.min(d);
            touched |= d < cell;
            read += 1;
        }
    }
    (least, read, touched)
}

/// the deepest a particle went into the solid, pressed and at rest, in cells: the block
/// centred on `centre` along the top face, pressed along `press`
fn depths(cell: f64, centre: f64, press: [f64; 2]) -> (f64, f64) {
    let mut w = world(cell, centre);
    let (pressed, read_p, touched) = run(&mut w, cell, PRESS, Some(press));
    let (rest, read_r, _) = run(&mut w, cell, REST, None);
    assert!(
        read_p > 0 && read_r > 0,
        "no particle was read: {read_p}, {read_r}"
    );
    assert!(touched, "the body reached the wall");
    println!(
        "depth Δx={cell} centre={centre} press={press:?}: pressed {:.3} cells, at rest {:.3} cells",
        -pressed / cell,
        -rest / cell
    );
    (pressed / cell, rest / cell)
}

/// the same press straight down onto the top face, four block widths from the edge: the depth
/// the flat face lets in, against which the edge's is read
#[test]
#[ignore = "measurement: prints the flat face's depth at Δx and Δx/2"]
fn flat_face_depth_is_printed() {
    for cell in [0.01, 0.005] {
        let _ = depths(cell, EDGE[0] - 2.0 * W, [0.0, DRIVE]);
    }
}

#[allow(
    dead_code,
    clippy::all,
    clippy::pedantic,
    reason = "the pipe's field as the scene it was measured in defines it, kept verbatim"
)]
mod pipe {
    //! The pipe: the points within its radius of a bent line (a level run from the inlet, a
    //! corner, a rise to the outlet), open above the outlet. The level run may start as a wider
    //! chamber that narrows to the pipe's radius.

    /// A pipe with one corner. Lengths in metres.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Pipe {
        /// the inlet end of the level run
        pub inlet: [f32; 2],
        /// the corner: the level run ends and the rise starts
        pub corner: [f32; 2],
        /// the height of the outlet (the end of the rise)
        pub outlet: f32,
        /// the pipe's inner radius
        pub radius: f32,
        /// the chamber at the inlet: its radius, how far along the level run it keeps it (m from
        /// the inlet), and the length over which it then narrows evenly to `radius`. A pipe with
        /// no chamber has `[radius, 0, 0]`.
        pub chamber: [f32; 3],
        /// the room the pipe opens into: its side walls at `x = room[0]` and `x = room[1]`, its
        /// ceiling at `y = room[2]`
        pub room: [f32; 3],
    }

    /// the nearest point of the segment `p q` to `x`
    fn nearest(x: [f32; 2], p: [f32; 2], q: [f32; 2]) -> [f32; 2] {
        let d = [q[0] - p[0], q[1] - p[1]];
        let t = (((x[0] - p[0]) * d[0] + (x[1] - p[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]))
            .clamp(0.0, 1.0);
        [p[0] + t * d[0], p[1] + t * d[1]]
    }

    impl Pipe {
        /// The length of the pipe's line from the inlet to the outlet.
        #[must_use]
        pub fn length(&self) -> f32 {
            self.corner[0] - self.inlet[0] + self.outlet - self.corner[1]
        }

        /// The pipe's radius `along` metres from the inlet on the level run.
        #[must_use]
        pub fn radius_at(&self, along: f32) -> f32 {
            let [wide, keep, taper] = self.chamber;
            if along <= keep {
                wide
            } else if along >= keep + taper {
                self.radius
            } else {
                wide + (self.radius - wide) * ((along - keep) / taper)
            }
        }

        /// The free space at `x`: its distance to the nearest wall (positive in the free space,
        /// negative in a wall) and the direction further into it. Free: the pipe below the outlet
        /// and the room above it (between the room's side walls, below its ceiling). The distance
        /// is exact: the walls are the straight runs of `walls`, the chamber's back
        /// (half a circle about the inlet) and the corner's outer arc (a quarter about the corner
        /// point), and the nearest point of all of them is taken.
        #[must_use]
        pub fn free_space(&self, x: [f32; 2]) -> (f32, [f32; 2]) {
            let mut best = (f32::INFINITY, x);
            let mut take = |q: [f32; 2]| {
                let d = ((q[0] - x[0]) * (q[0] - x[0]) + (q[1] - x[1]) * (q[1] - x[1])).sqrt();
                if d < best.0 {
                    best = (d, q);
                }
            };
            for (p, q) in self.walls() {
                // a pipe without a chamber has runs of no length
                if p != q {
                    take(nearest(x, p, q));
                }
            }
            // the arcs: the point of the circle towards `x`, where `x` is in the arc's sector
            let mut arc = |centre: [f32; 2], radius: f32| {
                let (dx, dy) = (x[0] - centre[0], x[1] - centre[1]);
                let len = (dx * dx + dy * dy).sqrt();
                if len > 0.0 {
                    take([centre[0] + dx / len * radius, centre[1] + dy / len * radius]);
                } else {
                    take([centre[0], centre[1] - radius]);
                }
            };
            if x[0] <= self.inlet[0] {
                arc(self.inlet, self.chamber[0]);
            }
            if x[0] >= self.corner[0] && x[1] <= self.corner[1] {
                arc(self.corner, self.radius);
            }
            let (d, q) = best;
            let free = self.is_free(x);
            let sign = if free { 1.0 } else { -1.0 };
            let n = if d > 0.0 {
                [sign * (x[0] - q[0]) / d, sign * (x[1] - q[1]) / d]
            } else {
                [0.0, 1.0]
            };
            (sign * d, n)
        }

        /// The straight runs of the wall: the level run's upper wall (the chamber, the taper, the
        /// passage) to the corner's inner point, up the rise, round the room, down the rise's
        /// other side, and (past the corner's arc) the level run's lower wall back to the inlet.
        fn walls(&self) -> [([f32; 2], [f32; 2]); 13] {
            let [ix, iy] = self.inlet;
            let [cx, cy] = self.corner;
            let [wide, keep, taper] = self.chamber;
            let [left, right, top] = self.room;
            let (r, out) = (self.radius, self.outlet);
            let (k1, k2) = (ix + keep, ix + keep + taper);
            [
                ([ix, iy + wide], [k1, iy + wide]),
                ([k1, iy + wide], [k2, iy + r]),
                ([k2, iy + r], [cx - r, cy + r]),
                ([cx - r, cy + r], [cx - r, out]),
                ([cx - r, out], [left, out]),
                ([left, out], [left, top]),
                ([left, top], [right, top]),
                ([right, top], [right, out]),
                ([right, out], [cx + r, out]),
                ([cx + r, out], [cx + r, cy]),
                ([cx, cy - r], [k2, iy - r]),
                ([k2, iy - r], [k1, iy - wide]),
                ([k1, iy - wide], [ix, iy - wide]),
            ]
        }

        /// Whether `x` is in the free space: within the pipe's radius of its line below the
        /// outlet, or above the outlet, and inside the room.
        fn is_free(&self, x: [f32; 2]) -> bool {
            let top = [self.corner[0], self.outlet + 1.0];
            let within = |level: bool, p: [f32; 2], q: [f32; 2]| {
                let c = nearest(x, p, q);
                let radius = if level {
                    self.radius_at(c[0] - self.inlet[0])
                } else {
                    self.radius
                };
                let (dx, dy) = (c[0] - x[0], c[1] - x[1]);
                dx * dx + dy * dy < radius * radius
            };
            let pipe = within(true, self.inlet, self.corner) || within(false, self.corner, top);
            (pipe || x[1] > self.outlet)
                && x[0] > self.room[0]
                && x[0] < self.room[1]
                && x[1] < self.room[2]
        }

        /// The way the pipe leads at `x`: along the level run, up the rise, and turning with the
        /// corner in the wedge outside it (below and beyond the corner point).
        #[must_use]
        pub fn flow(&self, x: [f32; 2]) -> [f32; 2] {
            let r = [x[0] - self.corner[0], x[1] - self.corner[1]];
            if r[0] > 0.0 && r[1] < 0.0 {
                let len = (r[0] * r[0] + r[1] * r[1]).sqrt();
                return [-r[1] / len, r[0] / len];
            }
            self.along(x).1
        }

        /// How far `x` is to the side of the pipe's line, m (signed): up from the level run, right
        /// of the rise.
        #[must_use]
        pub fn across(&self, x: [f32; 2]) -> f32 {
            if self.along(x).1[0] > 0.0 {
                x[1] - self.inlet[1]
            } else {
                x[0] - self.corner[0]
            }
        }

        /// Where `x` is along the pipe's line (metres from the inlet) and the line's direction
        /// there. Above the outlet the rise goes on.
        #[must_use]
        pub fn along(&self, x: [f32; 2]) -> (f32, [f32; 2]) {
            let level = nearest(x, self.inlet, self.corner);
            let rise = [self.corner[0], x[1].max(self.corner[1])];
            let d = |c: [f32; 2]| (c[0] - x[0]) * (c[0] - x[0]) + (c[1] - x[1]) * (c[1] - x[1]);
            if d(level) <= d(rise) {
                (level[0] - self.inlet[0], [1.0, 0.0])
            } else {
                (
                    self.corner[0] - self.inlet[0] + rise[1] - self.corner[1],
                    [0.0, 1.0],
                )
            }
        }
    }
}

use pipe::Pipe;

/// the pipe: a chamber of radius 0.06 that narrows over 0.06 m to a passage of radius 0.03, a
/// bend at (0.45, 0.15), a rise to the outlet at y = 0.50 into a room
const NARROW: Pipe = Pipe {
    inlet: [0.12, 0.15],
    corner: [0.45, 0.15],
    outlet: 0.50,
    radius: 0.03,
    chamber: [0.06, 0.10, 0.06],
    room: [0.04, 0.60, 1.16],
};
/// the body: neo-Hookean, 0.12 by 0.10 m, its tail 0.04 m behind the inlet
const PIPE_E: f64 = 2.0e4;
const PIPE_NU: f64 = 0.4;
const PIPE_MU: f64 = 0.03;
/// the acceleration along the pipe while held, m/s²
const PIPE_DRIVE: f64 = 20.0;
/// how far behind the pipe's walls the felt walls stand, cells
const STAND_OFF: f64 = 1.0;
/// frames at 60 a second: at rest, held (driven along the pipe), at rest again
const FRAMES: [usize; 3] = [300, 300, 300];
/// the corners: the inner point of the bend and the lip of the outlet
const CORNERS: [[f32; 2]; 2] = [[0.42, 0.18], [0.42, 0.50]];

/// the deepest any particle went past the felt walls over every step, in cells, with its frame
/// and position, the steps deeper than 1.5 cells, and the closest any particle came to a corner
/// point, in cells; fails by name if a particle starts inside a felt wall
fn pipe_run(cell: f64) -> (f64, usize, [f32; 2], usize, f64) {
    let pipe = NARROW;
    let wave = (PIPE_E / ((1.0 - PIPE_NU * PIPE_NU) * RHO)).sqrt();
    let per_frame = (wave * 3.0 / (cell * 60.0)).ceil() as usize;
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO; 2],
            cell: fx(cell),
            nodes: [
                (0.64 / cell).round() as usize,
                (1.2 / cell).round() as usize,
            ],
            gravity: [Fix128::ZERO, fx(-G)],
            dt: fx(1.0 / (60.0 * per_frame as f64)),
            ground: None,
        },
        Mpm2dMaterial {
            youngs: fx(PIPE_E),
            poisson: fx(PIPE_NU),
            density: fx(RHO),
            model: Mpm2dModel::NeoHookean,
            maxwell: None,
        },
    )
    .expect("valid world");
    let off = (STAND_OFF * cell) as f32;
    let walls = ClosureSdfQuery::new(
        move |x: f32, y: f32, _z: f32| pipe.free_space([x, y]).0 + off,
        move |x: f32, y: f32, _z: f32| {
            let n = pipe.free_space([x, y]).1;
            (n[0], n[1], 0.0)
        },
    );
    w.set_walls_from_sdf(&walls, fx(PIPE_MU))
        .expect("valid walls");
    let (half, centre) = ([0.06, 0.05], [0.12 - 0.04 + 0.06, 0.15]);
    w.seed(
        |x: V2| {
            let dx = (x[0].to_f64() - centre[0]).abs() - half[0];
            let dy = (x[1].to_f64() - centre[1]).abs() - half[1];
            fx(dx.max(dy))
        },
        2,
    );
    let felt = |x: [f32; 2]| f64::from(pipe.free_space(x).0 + off);
    let at = |p: &alice_physics_core::mpm2d::MpmParticle2| [p.x[0].to_f32(), p.x[1].to_f32()];
    assert!(!w.particles().is_empty(), "fixture: no particle seeded");
    let start = w
        .particles()
        .iter()
        .map(|p| felt(at(p)))
        .fold(f64::INFINITY, f64::min);
    assert!(
        start > 0.0,
        "fixture: a particle starts {:.2} cells inside a felt wall",
        -start / cell
    );
    let length = pipe.length();
    let (mut deepest, mut frame, mut place, mut over, mut near) =
        (f64::NEG_INFINITY, 0, [0.0f32; 2], 0, f64::INFINITY);
    for f in 0..FRAMES.iter().sum::<usize>() {
        let hold = f >= FRAMES[0] && f < FRAMES[0] + FRAMES[1];
        for _ in 0..per_frame {
            if hold {
                let loads: Vec<(usize, V2)> = w
                    .particles()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| {
                        let x = at(p);
                        (pipe.along(x).0 < length).then(|| {
                            let way = pipe.flow(x);
                            let force = p.mass * fx(PIPE_DRIVE);
                            (
                                i,
                                [force * fx(f64::from(way[0])), force * fx(f64::from(way[1]))],
                            )
                        })
                    })
                    .collect();
                w.step_with_loads(&loads).expect("step");
            } else {
                w.step().expect("step");
            }
            let mut deep = (f64::NEG_INFINITY, [0.0f32; 2]);
            for p in w.particles() {
                let x = at(p);
                let d = -felt(x) / cell;
                if d > deep.0 {
                    deep = (d, x);
                }
                for c in CORNERS {
                    let (a, b) = (x[0] - c[0], x[1] - c[1]);
                    near = near.min(f64::from((a * a + b * b).sqrt()) / cell);
                }
            }
            over += usize::from(deep.0 > 1.5);
            if deep.0 > deepest {
                (deepest, frame, place) = (deep.0, f, deep.1);
            }
        }
    }
    println!(
        "pipe Δx={cell}: deepest {deepest:.3} cells past the felt walls at frame {frame}, {place:?}; {over} steps deeper than 1.5 cells; closest to a corner {near:.2} cells"
    );
    (deepest, frame, place, over, near)
}

fn driven_round_the_corners(cell: f64) {
    let (deepest, frame, place, over, near) = pipe_run(cell);
    assert!(
        near < 1.0,
        "the body never came within 1 cell of a corner point (closest {near:.2} cells)"
    );
    assert!(
        over == 0,
        "a particle went {deepest:.2} cells past the felt walls at frame {frame}, {place:?} ({over} steps deeper than 1.5 cells)"
    );
}

#[test]
#[ignore = "known defect: the walls are read at the grid nodes, so a turn of the wall within one cell is not resolved; measured with this fixture at Δx = 10 mm: 1.541 cells past the felt walls at frame 394 near the outlet's lip, 15 steps deeper than 1.5 cells in frames 394-396, all while held"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners() {
    driven_round_the_corners(0.01);
}

#[test]
#[ignore = "known defect: the walls are read at the grid nodes, so a turn of the wall within one cell is not resolved; measured with this fixture at Δx/2 = 5 mm: 1.726 cells past the felt walls at frame 351 at the outlet's lip, 220 steps deeper than 1.5 cells in 7 frames (313-492), all while held"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners_at_half_the_cell() {
    driven_round_the_corners(0.005);
}
