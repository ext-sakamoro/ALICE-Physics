//! Walls with corners: a pipe whose wall turns by 90° at a bend and at the lip of its outlet into
//! a room above. A soft body driven along the pipe, round the bend and up to the lip, then left at
//! rest, must keep every particle within `1.5 Δx` of the walls it feels at every step, the bound
//! the flat wall holds for a block thrown at it (`tests/analytic_mpm2d_walls.rs`).
//!
//! The pipe's field is exact: the distance to the nearest of its straight walls and its two arcs,
//! signed by whether the point is in the pipe or the room. The walls the body feels stand
//! a given number of cells behind the pipe's own (0.5 and 1.0 here) (the field plus that distance), as a body of this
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
        Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), Mpm2dModel::FixedCorotated),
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
/// Error side of the walls' rule: the flat face lets the body in no deeper than it did before the
/// rule was continuous (measured then: the nearest particle 0.612 / 0.613 cells outside while
/// pressed and 0.663 / 0.673 at rest, at Δx and Δx/2; asserted at 0.61 and 0.66)
#[test]
#[ignore = "runtime: 0.6 s of a pressed block at Δx and Δx/2, about 1 min in release"]
fn the_flat_face_lets_the_body_in_no_deeper_than_before() {
    for cell in [0.01, 0.005] {
        let (pressed, rest) = depths(cell, EDGE[0] - 2.0 * W, [0.0, DRIVE]);
        assert!(
            pressed >= 0.61,
            "Δx={cell}: pressed, the nearest particle {pressed:.3} cells off the face"
        );
        assert!(
            rest >= 0.66,
            "Δx={cell}: at rest, the nearest particle {rest:.3} cells off the face"
        );
    }
}

/// The scene: a bent pipe from its numbers. A chamber of radius 0.06 about the inlet line
/// (its back a half circle about the inlet), narrowing over 0.06 m to a passage of radius 0.03;
/// the passage runs level to a bend about (0.45, 0.15) (inner point (0.42, 0.18), outer quarter
/// circle of radius 0.03), rises to y = 0.50 and opens into a room 0.04 < x < 0.60, y < 1.16.
/// Distances in metres, in `f32` as the walls are read.
mod narrow {
    /// the inlet: the start of the pipe's line
    pub const INLET: [f32; 2] = [0.12, 0.15];
    /// the bend: the level run ends and the rise starts
    pub const BEND: [f32; 2] = [0.45, 0.15];
    /// the height of the outlet
    pub const OUTLET: f32 = 0.50;
    /// the passage's radius
    const R: f32 = 0.03;
    /// the chamber: its radius, the run it keeps it for, the run it narrows over
    const CHAMBER: [f32; 3] = [0.06, 0.10, 0.06];
    /// the room: its side walls and its ceiling
    const ROOM: [f32; 3] = [0.04, 0.60, 1.16];

    /// The length of the pipe's line, inlet to outlet.
    pub fn length() -> f32 {
        (BEND[0] - INLET[0]) + (OUTLET - BEND[1])
    }

    fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
        [a[0] - b[0], a[1] - b[1]]
    }
    fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
        a[0] * b[0] + a[1] * b[1]
    }
    fn norm(a: [f32; 2]) -> f32 {
        dot(a, a).sqrt()
    }

    /// the wall's pieces, one closed loop: a segment `(a, b)`, or an arc `(centre, radius,
    /// sector)` whose sector says which points' nearest point lies on it (no trigonometry, so
    /// every platform reads the same field)
    enum Piece {
        Segment([f32; 2], [f32; 2]),
        Arc([f32; 2], f32, fn([f32; 2]) -> bool),
    }

    fn pieces() -> [Piece; 15] {
        let [ix, iy] = INLET;
        let [bx, by] = BEND;
        let [wide, keep, taper] = CHAMBER;
        let (k1, k2) = (ix + keep, ix + keep + taper);
        let [left, right, top] = ROOM;
        let s = |a: [f32; 2], b: [f32; 2]| Piece::Segment(a, b);
        [
            s([ix, iy + wide], [k1, iy + wide]),
            s([k1, iy + wide], [k2, iy + R]),
            s([k2, iy + R], [bx - R, by + R]),
            s([bx - R, by + R], [bx - R, OUTLET]),
            s([bx - R, OUTLET], [left, OUTLET]),
            s([left, OUTLET], [left, top]),
            s([left, top], [right, top]),
            s([right, top], [right, OUTLET]),
            s([right, OUTLET], [bx + R, OUTLET]),
            s([bx + R, OUTLET], [bx + R, by]),
            // the bend's outer quarter: below and beyond the bend point
            Piece::Arc(BEND, R, |x| x[0] >= BEND[0] && x[1] <= BEND[1]),
            s([bx, by - R], [k2, iy - R]),
            s([k2, iy - R], [k1, iy - wide]),
            s([k1, iy - wide], [ix, iy - wide]),
            // the chamber's back: the half behind the inlet
            Piece::Arc(INLET, CHAMBER[0], |x| x[0] <= INLET[0]),
        ]
    }

    /// the nearest point of a piece to `x` (`None`: an arc whose sector does not hold `x`)
    fn nearest_on(p: &Piece, x: [f32; 2]) -> Option<[f32; 2]> {
        match *p {
            Piece::Segment(a, b) => {
                let ab = sub(b, a);
                let t = (dot(sub(x, a), ab) / dot(ab, ab)).clamp(0.0, 1.0);
                Some([a[0] + t * ab[0], a[1] + t * ab[1]])
            }
            Piece::Arc(c, r, sector) => {
                if !sector(x) {
                    return None;
                }
                let d = sub(x, c);
                let len = norm(d);
                Some(if len > 0.0 {
                    [c[0] + d[0] / len * r, c[1] + d[1] / len * r]
                } else {
                    [c[0], c[1] - r]
                })
            }
        }
    }

    /// the chamber's or passage's radius at `x` along the level run
    fn level_radius(along: f32) -> f32 {
        let [wide, keep, taper] = CHAMBER;
        if along <= keep {
            wide
        } else if along >= keep + taper {
            R
        } else {
            wide + (R - wide) * ((along - keep) / taper)
        }
    }

    /// whether `x` is in the free space: the room (above the outlet, inside its walls), the rise
    /// (|x − bend x| < R, up to the outlet), the bend's quarter circle, the level run (|y − inlet
    /// y| below the run's radius there), or the chamber's back (within its radius of the inlet)
    fn free(x: [f32; 2]) -> bool {
        let [ix, iy] = INLET;
        let [bx, by] = BEND;
        let [left, right, top] = ROOM;
        if x[0] <= left || x[0] >= right || x[1] >= top {
            return false;
        }
        if x[1] > OUTLET {
            return true;
        }
        let rise = (x[0] - bx).abs() < R && x[1] >= by;
        let bend = x[0] >= bx && x[1] < by && norm(sub(x, BEND)) < R;
        let level = x[0] >= ix && x[0] <= bx && (x[1] - iy).abs() < level_radius(x[0] - ix);
        let back = x[0] < ix && norm(sub(x, INLET)) < CHAMBER[0];
        rise || bend || level || back
    }

    /// The free space at `x`: the distance to the nearest wall (positive in the free space) and
    /// the unit direction further into it.
    pub fn free_space(x: [f32; 2]) -> (f32, [f32; 2]) {
        let (mut d, mut q) = (f32::INFINITY, x);
        for p in pieces().iter() {
            let Some(c) = nearest_on(p, x) else { continue };
            let e = norm(sub(x, c));
            if e < d {
                (d, q) = (e, c);
            }
        }
        let sign = if free(x) { 1.0 } else { -1.0 };
        let n = if d > 0.0 {
            [sign * (x[0] - q[0]) / d, sign * (x[1] - q[1]) / d]
        } else {
            [0.0, 1.0]
        };
        (sign * d, n)
    }

    /// Where `x` is along the pipe's line (m from the inlet) and the line's way there: the level
    /// run or the rise, whichever is nearer (the rise goes on above the outlet).
    pub fn along(x: [f32; 2]) -> (f32, [f32; 2]) {
        // the nearest point of the level run (the segment inlet → bend, by projection)
        let run = sub(BEND, INLET);
        let t = (dot(sub(x, INLET), run) / dot(run, run)).clamp(0.0, 1.0);
        let level = [INLET[0] + t * run[0], INLET[1] + t * run[1]];
        let rise = [BEND[0], x[1].max(BEND[1])];
        let to = |c: [f32; 2]| dot(sub(c, x), sub(c, x));
        if to(level) <= to(rise) {
            (level[0] - INLET[0], [1.0, 0.0])
        } else {
            (BEND[0] - INLET[0] + rise[1] - BEND[1], [0.0, 1.0])
        }
    }

    /// The way the pipe leads at `x`: round the bend in the wedge beyond and below it, else
    /// along the line.
    pub fn flow(x: [f32; 2]) -> [f32; 2] {
        let r = sub(x, BEND);
        if r[0] > 0.0 && r[1] < 0.0 {
            let len = norm(r);
            return [-r[1] / len, r[0] / len];
        }
        along(x).1
    }
}

/// the body: neo-Hookean, 0.12 by 0.10 m, its tail 0.04 m behind the inlet
const PIPE_E: f64 = 2.0e4;
const PIPE_NU: f64 = 0.4;
const PIPE_MU: f64 = 0.03;
/// the acceleration along the pipe while held, m/s²
const PIPE_DRIVE: f64 = 20.0;

/// frames at 60 a second: at rest, held (driven along the pipe), at rest again
const FRAMES: [usize; 3] = [300, 300, 300];
/// the corners: the inner point of the bend and the lip of the outlet
const CORNERS: [[f32; 2]; 2] = [[0.42, 0.18], [0.42, 0.50]];

/// the deepest any particle went past the felt walls over every step, in cells, with its frame
/// and position, the steps deeper than 1.5 cells, and the closest any particle came to a corner
/// point, in cells; fails by name if a particle starts inside a felt wall
fn pipe_run(cell: f64, stand_off: f64) -> (f64, usize, [f32; 2], usize, f64) {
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
        Mpm2dMaterial::new(fx(PIPE_E), fx(PIPE_NU), fx(RHO), Mpm2dModel::NeoHookean),
    )
    .expect("valid world");
    let off = (stand_off * cell) as f32;
    let walls = ClosureSdfQuery::new(
        move |x: f32, y: f32, _z: f32| narrow::free_space([x, y]).0 + off,
        move |x: f32, y: f32, _z: f32| {
            let n = narrow::free_space([x, y]).1;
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
    let felt = |x: [f32; 2]| f64::from(narrow::free_space(x).0 + off);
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
    let length = narrow::length();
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
                        (narrow::along(x).0 < length).then(|| {
                            let way = narrow::flow(x);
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
        "pipe Δx={cell} stand_off={stand_off}: deepest {deepest:.3} cells past the felt walls at frame {frame}, {place:?}; {over} steps deeper than 1.5 cells; closest to a corner {near:.2} cells"
    );
    (deepest, frame, place, over, near)
}

/// `stand_off`: how far behind the pipe's walls the felt walls stand, in cells; `ratchet`: the
/// deepest this fixture measured (cells, rounded up to 0.01), which a change may only lower. The
/// flat wall's contract (1.5 cells, the stencil's reach) is asserted as well; the walls'
/// contract proper (a particle's centre outside the solid, ROOT 1 of the design) is not met yet
/// and is pinned by `..._keeps_every_centre_out_of_the_walls` as a known defect.
///
/// The scenes are chaotic at the ratchet's scale: moving the felt walls by one `f32` ulp changes
/// which nodes a wall's sign or shell reaches and so the run's deepest point by up to 0.19 cell.
/// Each ratchet is the largest deepest value over 9 runs of the scene (the felt walls' offset
/// moved by −4 … +4 ulps; for the three scenes that move, the pipe-line position moved −4 … +4
/// ulps as well) plus 0.05 cell, rounded up to 0.01; the spread is listed per test (min / median /
/// max, measured 2026-12-15 on the notebook). The unperturbed run is pinned exactly as well
/// (`exact`, the deepest value's bits): a change that moves it, even by an ulp, is seen, and
/// re-pinned only with a new spread.
fn driven_round_the_corners(cell: f64, stand_off: f64, ratchet: f64, exact: Option<u64>) {
    let (deepest, frame, place, over, near) = pipe_run(cell, stand_off);
    println!(
        "pipe Δx={cell} stand_off={stand_off}: exact pin {deepest:?} bits {:#x}",
        deepest.to_bits()
    );
    assert!(
        near < 1.0,
        "the body never came within 1 cell of a corner point (closest {near:.2} cells)"
    );
    assert!(
        over == 0,
        "a particle went {deepest:.2} cells past the felt walls at frame {frame}, {place:?} ({over} steps deeper than 1.5 cells)"
    );
    assert!(
        deepest <= ratchet,
        "a particle went {deepest:.3} cells past the felt walls at frame {frame}, {place:?}, deeper than this fixture's ratchet {ratchet}"
    );
    if let Some(bits) = exact {
        assert_eq!(
            deepest.to_bits(),
            bits,
            "the unperturbed run moved: {deepest:?} against the pinned {:?}",
            f64::from_bits(bits)
        );
    }
}

/// The walls' contract (ROOT 1): no particle's centre past the felt walls, within the field's
/// rounding (`f32` at 1.2 m, 1.2e-7 m, 2.4e-5 cell at 5 mm, taken as 1e-4 cell). The product's
/// setting (the felt walls half a cell back) at half the cell.
#[test]
#[ignore = "known defect: a particle's centre goes past the felt walls at the pipe's corners; measured 0.977 cells at Δx/2 with the walls half a cell back (the node rule is continuous since ROOT 6; the particle step, ROOT 3, is not built)"]
fn a_body_driven_round_a_pipe_keeps_every_centre_out_of_the_walls() {
    let (deepest, frame, place, _, near) = pipe_run(0.005, 0.5);
    assert!(
        near < 1.0,
        "the body never came within 1 cell of a corner point"
    );
    assert!(
        deepest <= 1e-4,
        "a particle's centre went {deepest:.3} cells past the felt walls at frame {frame}, {place:?}"
    );
}

#[test]
#[ignore = "runtime: 900 frames of a 480-particle body, about 1 min in release; measured 0.445 cells at most (spread over 9 offset runs 0.445 / 0.445 / 0.445; ratchet 0.50) past the felt walls one cell back (1.541 before the walls' rule was continuous in the node distance)"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners() {
    driven_round_the_corners(0.01, 1.0, 0.50, Some(0x3fdc_8127_1800_0000));
}

#[test]
#[ignore = "runtime: 900 frames of a 1,920-particle body, about 4 min in release; measured 0.804 cells at most (spread 0.804 / 0.804 / 0.804; ratchet 0.86) past the felt walls one cell back (1.726 before the walls' rule was continuous in the node distance)"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners_at_half_the_cell() {
    driven_round_the_corners(0.005, 1.0, 0.86, Some(0x3fe9_b95e_4c00_0000));
}

#[test]
#[ignore = "runtime: 900 frames of a 480-particle body, about 1 min in release; measured 0.910 cells at most (spread 0.910 / 0.910 / 0.910; ratchet 0.96) past the felt walls (1.044 before the walls' rule was continuous in the node distance)"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_half_a_cell_back() {
    driven_round_the_corners(0.01, 0.5, 0.96, Some(0x3fed_1f89_c600_0000));
}

#[test]
#[ignore = "runtime: 900 frames of a 1,920-particle body, about 4 min in release; measured 0.977 cells at most (spread 0.963 / 0.964 / 1.052 over 9 offset runs, 0.920 / 0.964 / 0.977 over 9 runs with the pipe-line position moved −4 … +4 ulps, ratchet 1.11; excluded: 1.114 from an earlier test field that was wrong, not a perturbation) past the felt walls (1.043 before the walls' rule was continuous in the node distance)"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_half_a_cell_back_at_half_the_cell(
) {
    driven_round_the_corners(0.005, 0.5, 1.11, Some(0x3fef_461f_c600_0000));
}

#[test]
#[ignore = "runtime: 900 frames of a 480-particle body, about 1 min in release; measured 0.536 cells at most (spread 0.536 / 0.538 / 0.724 over the offset, 0.524 / 0.536 / 0.536 over the pipe-line position; ratchet 0.78) past the felt walls two cells back, on a node line"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_two_cells_back() {
    driven_round_the_corners(0.01, 2.0, 0.78, Some(0x3fe1_2773_b800_0000));
}

#[test]
#[ignore = "runtime: 900 frames of a 1,920-particle body, about 4 min in release; measured 0.706 cells at most (spread 0.559 / 0.619 / 0.706 over the offset, 0.608 / 0.635 / 0.706 over the pipe-line position; ratchet 0.76) past the felt walls two cells back, on a node line (1.74 or more before the walls' rule was continuous in the node distance)"]
fn a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_two_cells_back_at_half_the_cell(
) {
    driven_round_the_corners(0.005, 2.0, 0.76, Some(0x3fe6_98e5_9800_0000));
}
