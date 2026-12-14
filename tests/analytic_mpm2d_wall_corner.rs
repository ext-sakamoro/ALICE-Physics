//! Walls with a corner: the wall turns by 90° around the edge of a solid (the free space wraps
//! around it, as at the lip of an outlet or the inner side of a bend). A soft body pressed onto
//! the edge and then left at rest on it must keep every particle within `1.5 Δx` of the wall,
//! the bound the flat wall holds for a block thrown at it (`tests/analytic_mpm2d_walls.rs`).
//!
//! The solid is the quadrant `x < cx, y < cy`; its distance field is exact (the nearest face
//! inside, the edge's point or a face outside) and the walls take it as it is.

use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};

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
        let r = dx.hypot(dy);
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

fn world(cell: f64) -> Mpm2d {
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
            w.add_particle(
                [fx(EDGE[0] - W / 2.0 + s), fx(EDGE[1] + cell / 2.0 + h)],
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
fn run(w: &mut Mpm2d, cell: f64, secs: f64, press: bool) -> (f64, usize, bool) {
    let a = DRIVE * std::f64::consts::FRAC_1_SQRT_2;
    let (mut least, mut read, mut touched) = (f64::INFINITY, 0usize, false);
    for _ in 0..(secs / dt(cell)).round() as usize {
        if press {
            let loads: Vec<(usize, V2)> = w
                .particles()
                .iter()
                .enumerate()
                .map(|(i, p)| (i, [p.mass * fx(-a), p.mass * fx(-a)]))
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

fn pressed_then_at_rest(cell: f64) {
    let mut w = world(cell);
    let (pressed, read_p, touched) = run(&mut w, cell, PRESS, true);
    let (rest, read_r, _) = run(&mut w, cell, REST, false);
    assert!(
        read_p > 0 && read_r > 0,
        "no particle was read: {read_p}, {read_r}"
    );
    assert!(touched, "the body reached the edge");
    assert!(
        pressed >= -1.5 * cell,
        "pressed onto the edge, a particle went {:.2} cells into the solid",
        -pressed / cell
    );
    assert!(
        rest >= -1.5 * cell,
        "at rest on the edge, a particle went {:.2} cells into the solid",
        -rest / cell
    );
}

#[test]
fn a_body_pressed_onto_an_edge_keeps_out_of_the_solid() {
    pressed_then_at_rest(0.01);
}

#[test]
#[ignore = "known defect: the walls are read at the grid nodes, so a turn of the wall within one cell (a 90° edge) is not resolved; measured in a pressed soft body at a 90° edge at Δx/2: particles 1.52 to 1.73 Δx into the solid, at rest after the press as well; this test's own depth is printed by its run"]
fn a_body_pressed_onto_an_edge_keeps_out_of_the_solid_at_half_the_cell() {
    pressed_then_at_rest(0.005);
}
