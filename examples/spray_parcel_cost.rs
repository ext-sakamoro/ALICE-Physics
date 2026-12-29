//! Step time of a water spray by its number of parcels, and the parcels a spilling film keeps
//! in the air.
//!
//! `cargo run --release --example spray_parcel_cost`

use std::time::Instant;

use alice_physics_core::water_film::{
    metres_to_quanta, FilmBed, FilmConfig, FilmEdge, FilmScheme, FilmSprayPorts, WaterFilm,
};
use alice_physics_core::water_spray::{Parcel, SprayConfig, SpraySource, SprayTarget, WaterSpray};
use alice_physics_core::world_participant::{FieldLayout, FieldMode, PortId};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

fn mm(v: i64) -> Fix128 {
    Fix128::from_ratio(v, 1000)
}

fn ports(base: u32) -> FilmSprayPorts {
    FilmSprayPorts {
        emit: PortId::new(base),
        surface: PortId::new(base + 1),
        land: PortId::new(base + 2),
    }
}

fn world() -> PhysicsWorld {
    PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(
            Fix128::ZERO,
            Fix128::from_ratio(-980_665, 100_000),
            Fix128::ZERO,
        ),
        substeps: 8,
        ..PhysicsConfig::default()
    })
}

/// A flat film of `nx × nz` cells of 1 cm with its bed at `y`, `depth` mm of water and `rain` mm/h.
fn film(
    nx: usize,
    nz: usize,
    y: Fix128,
    depth: i64,
    rain: i64,
    edge: FilmEdge,
    base: u32,
) -> WaterFilm {
    let bed = FilmBed::from_heights(
        nx,
        nz,
        mm(10),
        (Fix128::ZERO, Fix128::ZERO),
        &vec![y; nx * nz],
        1,
    )
    .expect("bed");
    let mut config = FilmConfig::water(FilmScheme::DiffusionWave, edge);
    config.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(rain));
    let mut f = WaterFilm::new(config, bed).expect("film");
    for k in 0..nz {
        for i in 0..nx {
            assert!(f.set_initial_depth(i, k, metres_to_quanta(mm(depth))));
        }
    }
    f.with_spray_ports(ports(base)).expect("ports")
}

fn declare(w: &mut PhysicsWorld, f: &WaterFilm, cells: usize, base: u32) {
    let p = ports(base);
    let ch = |count| FieldLayout::Channels { count };
    if !f.edge_faces().is_empty() {
        w.declare_field(p.emit, ch(f.edge_faces().len()), FieldMode::Replace)
            .expect("emit");
    }
    w.declare_field(p.surface, ch(2 * cells), FieldMode::Replace)
        .expect("surface");
    w.declare_field(p.land, ch(cells), FieldMode::Sum)
        .expect("land");
}

fn median_max(mut t: Vec<f64>) -> (f64, f64) {
    t.sort_by(f64::total_cmp);
    (t[t.len() / 2], t[t.len() - 1])
}

fn config(drop: i64, floor: Fix128, top: Fix128) -> SprayConfig {
    let far = Fix128::from_int(1000);
    SprayConfig::water_in_air(mm(drop), floor, [-far, -far, -far], [far, top, far])
}

/// `n` parcels in free fall high over a 40 × 40 target, none landing during the run.
fn falling(n: usize) {
    let mut w = world();
    let source = film(1, 1, Fix128::ZERO, 0, 0, FilmEdge::Open, 10);
    let target = film(40, 40, Fix128::ZERO, 0, 0, FilmEdge::Closed, 20);
    declare(&mut w, &source, 1, 10);
    declare(&mut w, &target, 1600, 20);
    let mut spray = WaterSpray::new(
        config(2, Fix128::from_int(-900), Fix128::from_int(1000)),
        vec![SpraySource::from_film(&source, ports(10))],
        vec![SprayTarget::from_film(&target, ports(20))],
    )
    .expect("spray");
    for i in 0..n {
        let c = i64::try_from(i % 1600).expect("small");
        assert!(spray.launch(Parcel {
            pos: [
                mm(10 * (c % 40) + 5),
                Fix128::from_int(500),
                mm(10 * (c / 40) + 5)
            ],
            vel: [mm(c), Fix128::ZERO, mm(-c)],
            quanta: 1000,
        }));
    }
    w.add_participant(Box::new(source)).expect("source");
    w.add_participant(Box::new(target)).expect("target");
    let at = w.add_participant_typed(spray).expect("spray");
    let mut times = Vec::new();
    for _ in 0..30 {
        let t = now();
        w.step(Fix128::from_ratio(1, 60)).expect("step");
        times.push(now().duration_since(t).as_secs_f64() * 1e3);
    }
    let left = w
        .with_participant_mut::<WaterSpray, _>(at, |s| s.parcels().len())
        .expect("spray");
    assert_eq!(left, n, "a parcel landed: the time would be of fewer");
    let (median, max) = median_max(times);
    println!("FALLING|parcels={n}|median_ms={median:.3}|max_ms={max:.3}");
}

/// A film `nx` cells long and 4 wide, spilling over all its edges on a floor `fall` mm below.
fn spilling(nx: usize, fall: i64, rate: i64, drop: i64) {
    let mut w = world();
    let source = film(nx, 4, Fix128::ZERO, 1, 300, FilmEdge::Open, 10);
    let faces = source.edge_faces().len();
    declare(&mut w, &source, nx * 4, 10);
    let spray = WaterSpray::new(
        config(drop, mm(-fall), mm(20)),
        vec![SpraySource::from_film(&source, ports(10))],
        Vec::new(),
    )
    .expect("spray");
    let t = now();
    let bound = spray.parcel_bound().expect("bound");
    let bound_ms = now().duration_since(t).as_secs_f64() * 1e3;
    w.add_participant(Box::new(source)).expect("source");
    let at = w.add_participant_typed(spray).expect("spray");
    let mut times = Vec::new();
    let mut most = 0;
    for _ in 0..rate {
        let t = now();
        w.step(Fix128::from_ratio(1, rate)).expect("step");
        times.push(now().duration_since(t).as_secs_f64() * 1e3);
        most = most.max(
            w.with_participant_mut::<WaterSpray, _>(at, |s| s.parcels().len())
                .expect("spray"),
        );
    }
    let tail = times.split_off(times.len() / 2);
    let (median, max) = median_max(tail);
    println!(
        "SPILLING|drop_mm={drop}|faces={faces}|bound={bound}|bound_ms={bound_ms:.3}|fall_mm={fall}|steps_per_s={rate}|most_parcels={most}|per_face={:.1}|median_ms={median:.3}|max_ms={max:.3}",
        f64::from(u32::try_from(most).expect("small")) / f64::from(u32::try_from(faces).expect("small"))
    );
}

fn main() {
    println!(
        "INTERVAL|{:.6}",
        alice_physics_core::water_spray::release_interval().to_f64()
    );
    for n in [0, 1_000, 5_000, 20_000] {
        falling(n);
    }
    for rate in [60, 240] {
        for (nx, fall) in [(10, 100), (10, 300), (10, 1000), (40, 100), (40, 300)] {
            for drop in [1, 2] {
                spilling(nx, fall, rate, drop);
            }
        }
    }
}
