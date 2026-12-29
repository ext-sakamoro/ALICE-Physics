//! Water spilling off a raised film as spray and landing on a pool below, as World
//! residents: a [`WaterFilm`] cell 0.3 m up spills over its four open edges, the
//! [`WaterSpray`] flies each face's water as a parcel (Rouse brink, gravity and drag) and
//! lands it on a closed film (a still pool 2 mm deep). A scripted splash is launched by hand
//! on top. Every half second it prints the ledger (emitted / airborne / landed / floor /
//! escaped, in depth quanta of 2⁻³² m), the parcels in the air and the water each film holds;
//! at the end it checks that visiting the parcels backwards gives the same world and prints
//! the mean frame cost.
//!
//! Run: `cargo run --release --example participant_water_spray [picture.svg]`
//!
//! With a file name it also draws frames 12 and 13 side by side, seen from the front. A parcel
//! is the water of one face over 1/60 s, not a drop, so each is a line back along its velocity,
//! as long as it flies in 1/60 s. Drawn as dots, the parcels of a steady flow would stand still
//! from frame to frame.
//!
//! Only the timing reads the wall clock; no simulated value depends on it.
use alice_physics_core::water_film::{
    metres_to_quanta, FilmBed, FilmConfig, FilmEdge, FilmScheme, FilmSprayPorts, WaterFilm,
};
use alice_physics_core::water_spray::{Parcel, SprayConfig, SpraySource, SprayTarget, WaterSpray};
use alice_physics_core::world_participant::{FieldLayout, FieldMode, PortId};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

const N: usize = 40;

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

/// The world: the raised film (participant 0), the pool (1) and the spray (2).
fn build(reverse: bool) -> (PhysicsWorld, usize) {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(
            Fix128::ZERO,
            -Fix128::from_ratio(980_665, 100_000),
            Fix128::ZERO,
        ),
        substeps: 4,
        ..PhysicsConfig::default()
    });
    let upper_bed =
        FilmBed::from_heights(1, 1, mm(10), (mm(195), mm(195)), &[mm(300)], 1).expect("upper bed");
    let mut upper = WaterFilm::new(
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open),
        upper_bed,
    )
    .expect("upper film");
    assert!(upper.set_initial_depth(0, 0, metres_to_quanta(mm(5))));
    let upper = upper.with_spray_ports(ports(10)).expect("upper ports");

    let pool_bed = FilmBed::from_heights(
        N,
        N,
        mm(10),
        (Fix128::ZERO, Fix128::ZERO),
        &vec![Fix128::ZERO; N * N],
        1,
    )
    .expect("pool bed");
    let mut pool = WaterFilm::new(
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed),
        pool_bed,
    )
    .expect("pool film");
    for k in 0..N {
        for i in 0..N {
            assert!(pool.set_initial_depth(i, k, metres_to_quanta(mm(2))));
        }
    }
    let pool = pool.with_spray_ports(ports(20)).expect("pool ports");

    let ch = |count| FieldLayout::Channels { count };
    let (up, pp) = (ports(10), ports(20));
    w.declare_field(up.emit, ch(upper.edge_faces().len()), FieldMode::Replace)
        .expect("emit");
    w.declare_field(up.surface, ch(2), FieldMode::Replace)
        .expect("surface");
    w.declare_field(up.land, ch(1), FieldMode::Sum)
        .expect("land");
    w.declare_field(pp.surface, ch(2 * N * N), FieldMode::Replace)
        .expect("pool surface");
    w.declare_field(pp.land, ch(N * N), FieldMode::Sum)
        .expect("pool land");

    let air = SprayConfig::water_in_air(
        mm(2),
        -Fix128::ONE,
        [-Fix128::ONE, -Fix128::from_int(2), -Fix128::ONE],
        [
            Fix128::from_ratio(14, 10),
            Fix128::ONE,
            Fix128::from_ratio(14, 10),
        ],
    );
    let mut spray = WaterSpray::new(
        air,
        vec![SpraySource::from_film(&upper, up)],
        vec![SprayTarget::from_film(&pool, pp)],
    )
    .expect("spray");
    spray.set_reverse_order(reverse);
    // a scripted splash: 1 mm of water over one cell thrown up and sideways
    let launched = spray.launch(Parcel {
        pos: [mm(100), mm(50), mm(100)],
        vel: [Fix128::from_ratio(3, 10), Fix128::ONE, Fix128::ZERO],
        quanta: metres_to_quanta(mm(1)),
    });
    // a launched parcel counts as emitted at once
    assert!(launched && spray.parcels().len() == 1);
    assert_eq!(spray.ledger().emitted, metres_to_quanta(mm(1)));
    assert_eq!(spray.gathered(), 0, "no water waits at a film's edge yet");
    let state_len = spray.payload_len();
    println!(
        "drag k = {:.4} 1/m, state {} bytes",
        spray.drag_constant().to_f64(),
        state_len
    );
    w.add_participant(Box::new(upper)).expect("upper");
    w.add_participant(Box::new(pool)).expect("pool");
    w.add_participant(Box::new(spray)).expect("spray");
    (w, state_len)
}

fn i64_at(b: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Water a film holds (quanta), summed from its state (112-byte header, 20 bytes a cell).
fn held(state: &[u8]) -> i64 {
    (0..(state.len() - 112) / 20)
        .map(|c| i64_at(state, 112 + c * 20))
        .sum()
}

/// Two frames beside each other, 1 px a millimetre: the raised film, the pool, and each parcel
/// as a line from where it is back along its velocity over 1/60 s.
fn picture(frames: &[Vec<Parcel>]) -> String {
    use std::fmt::Write;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} 350\">\n",
        450 * frames.len()
    );
    for (n, parcels) in frames.iter().enumerate() {
        let left = 450 * n + 25;
        let _ = writeln!(
            svg,
            "<g transform=\"translate({left} 330)\" stroke=\"#3378b3\" stroke-width=\"2\">\n\
             <path d=\"M0 0H400\"/><path d=\"M195 -300h10\" stroke=\"#776655\" stroke-width=\"4\"/>"
        );
        for p in parcels {
            let [x, y, _] = p.pos.map(|v| 1000.0 * v.to_f64());
            let [dx, dy, _] = p.vel.map(|v| 1000.0 / 60.0 * v.to_f64());
            let _ = writeln!(svg, "<path d=\"M{x:.2} {:.2}l{:.2} {dy:.2}\"/>", -y, -dx);
        }
        svg.push_str("</g>\n");
    }
    svg + "</svg>\n"
}

fn main() {
    let file = std::env::args().nth(1);
    let mut drawn = Vec::new();
    let dt = Fix128::from_ratio(1, 60);
    let (mut w, _) = build(false);
    let frames = 180;
    #[allow(
        clippy::disallowed_methods,
        reason = "timing harness: the wall clock times the frames and never feeds the simulation"
    )]
    let start = std::time::Instant::now();
    for f in 1..=frames {
        w.step(dt).expect("step");
        if file.is_some() && (f == 12 || f == 13) {
            let parcels = w.with_participant_mut::<WaterSpray, _>(2, |s| s.parcels().to_vec());
            drawn.push(parcels.expect("spray"));
        }
        if f % 30 == 0 {
            let s = w.participant_state(2).expect("spray");
            let parcels = u32::from_le_bytes(s[52..56].try_into().expect("4 bytes"));
            println!(
                "t = {:.2} s  emitted {}  landed {}  floor {}  escaped {}  parcels {}  raised film {}  pool {}",
                f64::from(f) / 60.0,
                i64_at(&s, 20),
                i64_at(&s, 28),
                i64_at(&s, 36),
                i64_at(&s, 44),
                parcels,
                held(&w.participant_state(0).expect("film")),
                held(&w.participant_state(1).expect("pool")),
            );
        }
    }
    #[allow(
        clippy::disallowed_methods,
        reason = "timing harness: the wall clock times the frames and never feeds the simulation"
    )]
    let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
    let (mut back, _) = build(true);
    for _ in 0..frames {
        back.step(dt).expect("step");
    }
    let same = back.snapshot_world() == w.snapshot_world();
    println!("parcels visited backwards give the same world: {same}");
    assert!(same);
    if let Some(file) = file {
        assert!(
            drawn.iter().all(|p| !p.is_empty()),
            "parcels in both frames"
        );
        std::fs::write(&file, picture(&drawn)).expect("picture");
        println!("{file}: {} and {} parcels", drawn[0].len(), drawn[1].len());
    }
    println!("mean frame: {ms:.3} ms (4 substeps, {N}x{N} pool)");
}
