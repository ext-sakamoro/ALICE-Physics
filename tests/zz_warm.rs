//! scratch: what the impulses kept from the last step may and may not do
use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{probe, Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
const CELL: f64 = 0.01;
const ONE: [[Fix128; 2]; 2] = [[Fix128::ONE, Fix128::ZERO], [Fix128::ZERO, Fix128::ONE]];
const NONE: [[Fix128; 2]; 2] = [[Fix128::ZERO; 2]; 2];
fn floor(w: &mut Mpm2d, mu: f64) {
    w.set_walls(
        |x: V2| (x[1] - fx(0.1), [Fix128::ZERO, Fix128::ONE]),
        fx(mu),
    )
    .expect("walls");
}
/// a block pressed on the floor for 0.3 s, pushed sideways below what friction holds
fn pressed() -> (Mpm2d, Vec<V2>) {
    probe::set([5.0, 30.0, 1.0, 1.0, 0.0, 0.0]);
    probe::set_warm(true);
    let dt = CELL / (1.0e5 / (0.91 * 1000.0f64)).sqrt() / 3.0;
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO; 2],
            cell: fx(CELL),
            nodes: [40, 40],
            gravity: [Fix128::ZERO; 2],
            dt: fx(dt),
            ground: None,
        },
        Mpm2dMaterial::new(fx(1.0e5), fx(0.3), fx(1000.0), Mpm2dModel::FixedCorotated),
    )
    .expect("world");
    floor(&mut w, 0.5);
    let mut home = vec![];
    for i in 0..16 {
        for j in 0..8 {
            let x = [
                fx(0.15 + (f64::from(i) + 0.5) * CELL / 2.0),
                fx(0.1 + f64::from(j) * CELL / 2.0),
            ];
            home.push(x);
            w.add_particle(x, [Fix128::ZERO; 2], fx(CELL * CELL / 4.0));
        }
    }
    for k in 0..(0.3 / dt) as usize {
        let g = 9.81 * ((k + 1) as f64 * dt / 0.1).min(1.0);
        let loads: Vec<(usize, V2)> = w
            .particles()
            .iter()
            .enumerate()
            .map(|(i, p)| (i, [p.mass * fx(0.3 * g), -(p.mass * fx(g))]))
            .collect();
        w.step_with_loads(&loads).expect("step");
    }
    (w, home)
}
fn kept(w: &Mpm2d) -> f64 {
    w.zz_contact().iter().map(|c| c[0].to_f64()).sum()
}
/// every particle at its first place (raised by `up` cells), at rest and unstrained
fn put(w: &mut Mpm2d, home: &[V2], up: f64) {
    for (k, x) in home.iter().enumerate() {
        w.zz_move(k, [x[0], x[1] + fx(up * CELL)], [Fix128::ZERO; 2]);
        w.zz_set(k, ONE, NONE);
    }
}
fn fastest(w: &Mpm2d) -> f64 {
    w.particles()
        .iter()
        .map(|p| p.v[0].to_f64().hypot(p.v[1].to_f64()))
        .fold(0.0, f64::max)
}
#[test]
fn a_block_that_left_the_wall_is_not_pushed_when_it_returns() {
    let (mut w, home) = pressed();
    let before = kept(&w);
    assert!(before > 0.0, "nothing was pressed");
    // put back at once the impulses are still kept, and the first sweep cuts them all to 0: every one pushes the others' particles
    // off the wall too, so each asks for less than nothing. What has teeth here is that the step off the wall leaves none
    let mut at_once = w.clone();
    put(&mut at_once, &home, 0.0);
    at_once.step().expect("step");
    put(&mut w, &home, 2.0);
    w.step().expect("step");
    let gone = kept(&w);
    put(&mut w, &home, 0.0);
    w.step().expect("step");
    println!(
        "WARM lifted: kept impulse {before:.4e}, after the step off the wall {gone:e}, speed on return {:e} m/s; without the step off the wall {:e} m/s",
        fastest(&w),
        fastest(&at_once)
    );
    assert_eq!(gone, 0.0);
    assert!(w.particles().iter().all(|p| p.v == [Fix128::ZERO; 2]));
    assert!(at_once.particles().iter().all(|p| p.v == [Fix128::ZERO; 2]));
}
#[test]
fn new_walls_start_without_the_old_impulses() {
    let (mut w, _) = pressed();
    assert!(kept(&w) > 0.0);
    floor(&mut w, 0.1);
    assert!(w.zz_contact().is_empty());
    let (mut w, _) = pressed();
    w.clear_walls();
    assert!(w.zz_contact().is_empty());
}
#[test]
fn every_kept_impulse_is_inside_its_cone() {
    let (w, _) = pressed();
    let mut pushed = 0;
    for c in w.zz_contact() {
        assert!(c[0] >= Fix128::ZERO && c[1].abs() <= fx(0.5) * c[0] + fx(1e-15));
        pushed += usize::from(c[0] > Fix128::ZERO);
    }
    println!("WARM cone: {pushed} particles push");
    assert!(pushed >= 8);
}
