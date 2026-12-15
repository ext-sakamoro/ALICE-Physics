//! Walls with a corner: the wall turns by 90° around the edge of a solid (the free space wraps
//! around it, as at the lip of an outlet or the inner side of a bend). A soft body pressed onto
//! the edge and then left at rest on it must keep every particle within `1.5 Δx` of the wall,
//! the bound the flat wall holds for a block thrown at it (`tests/analytic_mpm2d_walls.rs`).
//!
//! The two edge tests do not test that yet: the press slides the body off the edge along the top
//! face (see their `ignore` reasons), so no depth at the edge is claimed here.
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

fn pressed_then_at_rest(cell: f64) {
    let a = DRIVE * std::f64::consts::FRAC_1_SQRT_2;
    let (pressed, rest) = depths(cell, EDGE[0], [a, a]);
    let cell = 1.0;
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

/// the same press straight down onto the top face, four block widths from the edge: the depth
/// the flat face lets in, against which the edge's is read
#[test]
#[ignore = "measurement: prints the flat face's depth at Δx and Δx/2"]
fn flat_face_depth_is_printed() {
    for cell in [0.01, 0.005] {
        let _ = depths(cell, EDGE[0] - 2.0 * W, [0.0, DRIVE]);
    }
}

#[test]
#[ignore = "known defect: in this test's fixture, not shown in the walls: it does not hold the body on the edge. The diagonal press slides it off along the top face (past the edge at t = 0.12 s) and out of the domain (OutOfGrid, t = 0.250 s), so it tests neither the press nor the rest at a 90° edge and reproduces no depth there; the fixture is to be rebuilt with a load balanced about the edge"]
fn a_body_pressed_onto_an_edge_keeps_out_of_the_solid() {
    pressed_then_at_rest(0.01);
}

#[test]
#[ignore = "known defect: in this test's fixture, not shown in the walls: it does not hold the body on the edge. The diagonal press slides it off along the top face (past the edge at t = 0.12 s) and out of the domain (OutOfGrid, t = 0.244 s), so it tests neither the press nor the rest at a 90° edge and reproduces no depth there; the fixture is to be rebuilt with a load balanced about the edge"]
fn a_body_pressed_onto_an_edge_keeps_out_of_the_solid_at_half_the_cell() {
    pressed_then_at_rest(0.005);
}
