//! The parcels of a sheet that spills over all edges of a flat film, at chosen moments.
//!
//! `cargo run --release --example spray_sheet_view -- <steps per second>`

use alice_physics_core::water_film::{
    metres_to_quanta, FilmBed, FilmConfig, FilmEdge, FilmScheme, FilmSprayPorts, WaterFilm,
};
use alice_physics_core::water_spray::{SprayConfig, SpraySource, WaterSpray};
use alice_physics_core::world_participant::{FieldLayout, FieldMode, PortId};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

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

fn config(drop: i64, floor: Fix128, top: Fix128) -> SprayConfig {
    let far = Fix128::from_int(1000);
    SprayConfig::water_in_air(mm(drop), floor, [-far, -far, -far], [far, top, far])
}

fn main() {
    let rate: i64 = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .expect("steps per second");
    let mut w = world();
    let source = film(20, 8, Fix128::ZERO, 1, 300, FilmEdge::Open, 10);
    println!(
        "FACES|{}|INTERVAL|{:.6}|RATE|{rate}",
        source.edge_faces().len(),
        alice_physics_core::water_spray::release_interval().to_f64()
    );
    declare(&mut w, &source, 160, 10);
    let spray = WaterSpray::new(
        config(2, mm(-300), mm(20)),
        vec![SpraySource::from_film(&source, ports(10))],
        Vec::new(),
    )
    .expect("spray");
    w.add_participant(Box::new(source)).expect("source");
    let at = w.add_participant_typed(spray).expect("spray");
    let unit = rate / 60;
    // one second, the next two frames, and four seconds
    let moments = [60 * unit, 61 * unit, 62 * unit, 240 * unit];
    for n in 1..=moments[3] {
        w.step(Fix128::from_ratio(1, rate)).expect("step");
        if moments.contains(&n) {
            w.with_participant_mut::<WaterSpray, _>(at, |s| {
                for p in s.parcels() {
                    println!(
                        "PARCEL|{}|{:.9}|{:.9}|{:.9}|{}",
                        n / unit,
                        p.pos[0].to_f64(),
                        p.pos[1].to_f64(),
                        p.pos[2].to_f64(),
                        p.quanta
                    );
                }
            })
            .expect("spray");
        }
    }
}
