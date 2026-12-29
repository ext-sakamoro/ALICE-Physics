//! Lib tests of `src/maxwell_fdtd.rs`: a lattice one cell thick takes the loop over `Ez`,
//! `Hx`, `Hy` (`YeeGrid::step_flat`) and comes out bit for bit as the loop over all six
//! components (`YeeGrid::step_fields`) leaves it.
//!
//! The expected value is the general loop, which the oracles of
//! `tests/analytic_maxwell_fdtd.rs` hold to closed forms. Included from
//! `src/maxwell_fdtd.rs` as a `#[cfg(test)]` module, because the twin has to reach the general
//! loop on a lattice that `step` would send through the flat one.

use super::*;

/// Reproducible full-width values, so every rounding of a product shows.
struct Bits(u64);

impl Bits {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// In [-1, 1).
    fn field(&mut self) -> Fix128 {
        Fix128::from_raw(-((self.next() & 1) as i64), self.next())
    }

    fn fill(&mut self, v: &mut [Fix128]) {
        for x in v {
            *x = self.field();
        }
    }
}

const DEPTH: usize = 4;

fn half() -> Fix128 {
    Fix128::from_ratio(1, 2)
}

fn pml(x: bool, y: bool) -> Absorber {
    let depth = [if x { DEPTH } else { 0 }, if y { DEPTH } else { 0 }, 0];
    Absorber::GradedPml {
        depth,
        sigma_max: Fix128::from_ratio(23, 10),
    }
}

/// Glass, metal and a magnetic patch side by side, clear of a layer of [`DEPTH`] cells.
fn mixed(nx: usize, ny: usize) -> MaterialMap {
    let mut map = MaterialMap::vacuum(nx, ny, 1);
    let (lo, hi) = (DEPTH + 1, ny - DEPTH - 1);
    let vacuum = Material::VACUUM;
    let glass = Material {
        eps_r: Fix128::from_ratio(9, 4),
        ..vacuum
    };
    let metal = Material {
        sigma: Fix128::from_int(1000),
        ..vacuum
    };
    let magnet = Material {
        mu_r: Fix128::from_ratio(7, 5),
        ..vacuum
    };
    for (at, m) in [(lo, glass), (lo + 2, metal), (lo + 4, magnet)] {
        map.fill([at, lo, 0], [at + 2, hi, 1], m);
    }
    map
}

/// The step as it was before there was a flat loop.
fn general_step(g: &mut YeeGrid) {
    g.step_fields();
    if g.sources.is_some() {
        g.apply_sources();
    }
}

fn state(g: &YeeGrid) -> Vec<u8> {
    let mut out = Vec::new();
    g.write_state(&mut out);
    out
}

/// Any field a flat lattice can hold, the halves not tied to their sums.
fn stir(g: &mut YeeGrid, seed: u64) {
    let mut r = Bits(seed);
    let plane = g.fields.in_plane();
    r.fill(plane.ez);
    r.fill(plane.hx);
    r.fill(plane.hy);
    if let Some(sp) = plane.halves {
        for v in [sp.ezx, sp.ezy, sp.hxy, sp.hyx] {
            r.fill(v);
        }
    }
}

#[test]
fn the_flat_loop_leaves_the_bits_of_the_general_one() {
    let mut scenes = 0;
    let mut flat_steps = 0;
    let mut slow = 0;
    // samples a scene really ran through: glass, metal, magnet, layer along x only, y only, both
    let mut met = [0usize; 6];
    for (nx, ny) in [(24, 24), (23, 17), (17, 23), (2, 3), (3, 1), (1, 1)] {
        let roomy = nx.min(ny) > 2 * DEPTH + 6;
        for (open_x, open_y) in [(false, false), (true, false), (false, true), (true, true)] {
            for filled in [false, true] {
                for sourced in [false, true] {
                    if !roomy && (open_x || open_y || filled || sourced) {
                        continue;
                    }
                    // half and the 3-D step in turn, so both meet every other choice
                    let s = if scenes % 5 < 3 { half() } else { COURANT_3D };
                    slow += usize::from(s == half());
                    let mut a = YeeGrid::new_with_absorber(nx, ny, 1, s, pml(open_x, open_y));
                    if filled {
                        a = a
                            .with_materials(&mixed(nx, ny))
                            .expect("the patches lie clear of the layer");
                    }
                    stir(&mut a, (nx * 100 + ny) as u64);
                    let mut b = a.clone();
                    let mut drive = Bits(7);
                    for step in 0..40 {
                        if sourced {
                            // one node in the open, one in the glass
                            for (i, j) in [(nx - DEPTH - 2, ny / 2), (DEPTH + 2, ny / 2)] {
                                let v = drive.field();
                                a.set_current(Component::Ez, i, j, 0, v);
                                b.set_current(Component::Ez, i, j, 0, v);
                            }
                        }
                        flat_steps += usize::from(a.advance());
                        general_step(&mut b);
                        assert!(
                            state(&a) == state(&b),
                            "{nx} x {ny}, open {open_x} {open_y}, filled {filled}, sourced \
                             {sourced}: the loops part at step {step}"
                        );
                        if step == 19 {
                            a = YeeGrid::read_state(&state(&a)).expect("its own bytes");
                        }
                    }
                    assert!(a.fields.ez.iter().any(|v| !v.is_zero()) || nx.min(ny) == 1);
                    scenes += 1;
                    for i in 1..nx {
                        for j in 1..ny {
                            let m = a.effective_material(Component::Ez, i, j, 0);
                            met[0] += usize::from(m.eps_r != Fix128::ONE);
                            met[1] += usize::from(!m.sigma.is_zero());
                            if let Some(sp) = a.fields.absorber.as_deref() {
                                match (sp.lossy_e[0][i], sp.lossy_e[1][j]) {
                                    (true, false) => met[3] += 1,
                                    (false, true) => met[4] += 1,
                                    (true, true) => met[5] += 1,
                                    (false, false) => {}
                                }
                            }
                        }
                    }
                    for c in [Component::Hx, Component::Hy] {
                        let (ni, nj, _) = a.component_dims(c);
                        for i in 0..ni {
                            for j in 0..nj {
                                let m = a.effective_material(c, i, j, 0);
                                met[2] += usize::from(m.mu_r != Fix128::ONE);
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(scenes, 3 * 16 + 3);
    assert!((15..=36).contains(&slow), "Courant number {slow}");
    assert_eq!(flat_steps, scenes * 40, "a scene took the general loop");
    assert!(
        met.iter().all(|&n| n > 100),
        "a branch is not covered: {met:?}"
    );
}

/// A lattice with anything the flat loop leaves out goes through the general one, whatever
/// brought it there.
#[test]
fn a_lattice_that_is_not_flat_takes_the_general_loop() {
    type Plant = fn(&mut YeeGrid);
    // (what is planted, whether the flat loop alone would lose it)
    let plants: [(&str, Plant, bool); 11] = [
        (
            "Ex",
            |g| g.fields.write().ex[5] = Fix128::from_ratio(3, 7),
            true,
        ),
        (
            "Ey",
            |g| g.fields.write().ey[5] = Fix128::from_ratio(3, 7),
            true,
        ),
        // clear of the layer nothing in a lattice one cell thick reads or changes Hz
        (
            "Hz",
            |g| g.set(Component::Hz, 9, 9, 0, Fix128::from_ratio(3, 7)),
            false,
        ),
        (
            "Hz in the layer",
            |g| g.fields.write().hz[0] = Fix128::from_ratio(3, 7),
            true,
        ),
        ("Hxz", |g| splits(g).hxz[0] = Fix128::from_ratio(3, 7), true),
        ("Hyz", |g| splits(g).hyz[0] = Fix128::from_ratio(3, 7), true),
        ("Hzx", |g| splits(g).hzx[0] = Fix128::from_ratio(3, 7), true),
        ("Hzy", |g| splits(g).hzy[0] = Fix128::from_ratio(3, 7), true),
        (
            "a loss along z",
            |g| {
                let sp = splits(g);
                sp.lossy_h[2][0] = true;
                sp.ca_h[2][0] = Fix128::from_ratio(1, 3);
            },
            true,
        ),
        // `set` puts the value of `Hy` into the half the general loop writes first, `Hyz`
        (
            "Hy, set from outside",
            |g| g.set(Component::Hy, 0, 9, 0, Fix128::from_ratio(3, 7)),
            true,
        ),
        (
            "Ex, set from outside",
            |g| g.set(Component::Ex, 9, 9, 0, Fix128::from_ratio(3, 7)),
            true,
        ),
    ];
    for ((what, plant, lost), stored) in plants.iter().flat_map(|&p| [(p, false), (p, true)]) {
        let mut a = YeeGrid::new_with_absorber(18, 18, 1, half(), pml(true, true));
        stir(&mut a, 11);
        assert!(a.advance(), "flat before {what} is planted");
        assert!(a.fields.known_flat(), "and known to be so");
        plant(&mut a);
        // planted into the running field, or as it would come out of a stored state
        if stored {
            a = YeeGrid::read_state(&state(&a)).expect("its own bytes");
        }
        let mut b = a.clone();
        let mut forced = a.clone();
        assert!(!a.advance(), "{what} is there and the flat loop ran");
        general_step(&mut b);
        assert!(state(&a) == state(&b), "{what}: not the general step");
        forced.step_flat();
        assert_eq!(state(&forced) != state(&b), lost, "{what} in the flat loop");
    }

    let mut thick = YeeGrid::new(4, 4, 2, half());
    assert!(!thick.advance(), "two cells along z");
    let uniform = Absorber::Uniform {
        sigma: Fix128::from_ratio(1, 10),
    };
    let mut all_lossy = YeeGrid::new_with_absorber(4, 4, 1, half(), uniform);
    assert!(!all_lossy.advance(), "loss along all three axes");

    let mut g = YeeGrid::new(4, 4, 1, half());
    g.set(Component::Ey, 1, 1, 0, Fix128::ONE);
    assert!(!g.clone().advance());
    g.set(Component::Ey, 1, 1, 0, Fix128::ZERO);
    assert!(g.advance(), "flat again once Ey is empty");
}

fn splits(g: &mut YeeGrid) -> &mut Splits {
    g.fields
        .write()
        .absorber
        .as_deref_mut()
        .expect("built with a layer")
}

/// The answer is remembered over steps and currents along z, and forgotten by everything that
/// can bring the other components in.
#[test]
fn what_is_known_of_the_field_is_forgotten_when_it_is_written() {
    let fresh = || {
        let mut g = YeeGrid::new_with_absorber(18, 18, 1, half(), pml(true, true));
        assert!(!g.fields.known_flat(), "a new lattice is asked first");
        stir(&mut g, 3);
        assert!(g.advance() && g.fields.known_flat());
        g
    };
    let mut g = fresh();
    g.set_current(Component::Ez, 9, 9, 0, Fix128::ONE);
    for _ in 0..3 {
        assert!(g.advance() && g.fields.known_flat(), "a current along z");
    }
    let twin = YeeGrid::read_state(&state(&g)).expect("its own bytes");
    assert!(!twin.fields.known_flat(), "a field that was read");
    assert!(twin == g, "what is known is not part of the field");
    assert!(state(&twin) == state(&g));

    let mut set = fresh();
    set.set(Component::Hz, 9, 9, 0, Fix128::ONE);
    assert!(!set.fields.known_flat(), "a sample set from outside");
    let mut general = fresh();
    general.step_fields();
    assert!(!general.fields.known_flat(), "the general loop");
}
