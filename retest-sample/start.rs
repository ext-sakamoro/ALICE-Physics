
/// `rho / rho0` of each fluid particle as the scene is built, in f64 with the poly6 kernel over the fluid and the
/// boundary particles (the solver's kernel, not its code)
fn start_ratios(fluid: &Fluid) -> Vec<f64> {
    let h = fluid.config.kernel_radius.to_f64();
    let h2 = h * h;
    let w = fluid.config.particle_mass.to_f64() / fluid.config.rest_density.to_f64() * 315.0
        / (64.0 * std::f64::consts::PI * (h2 * h2 * h2 * h2 * h));
    let read = |p: &Vec3Fix| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()];
    let all: Vec<[f64; 3]> = fluid
        .positions
        .iter()
        .chain(&fluid.boundary)
        .map(read)
        .collect();
    let cell = |p: &[f64; 3]| p.map(|v| (v / h).floor() as i64);
    let mut grid: std::collections::BTreeMap<[i64; 3], Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, p) in all.iter().enumerate() {
        grid.entry(cell(p)).or_default().push(i);
    }
    let mut out = Vec::new();
    for p in &all[..fluid.positions.len()] {
        let c = cell(p);
        let mut sum = 0.0;
        for k in 0..27_i64 {
            let near = [c[0] + k / 9 - 1, c[1] + k / 3 % 3 - 1, c[2] + k % 3 - 1];
            for &j in grid.get(&near).into_iter().flatten() {
                let q = all[j];
                let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                let gap = h2 - (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                if gap > 0.0 {
                    sum += gap * gap * gap;
                }
            }
        }
        out.push(w * sum);
    }
    out
}

const GROUPS: [&str; 6] = [
    "interior",
    "+x face away from its edges",
    "floor and sides away from +x",
    "+x wall's edges with floor and sides",
    "top rows",
    "front rows",
];

/// The group of each particle by its rows (0 = next to the wall). A particle's kernel reaches less than two spacings,
/// so only the first two rows at a face can meet what lies beyond it.
fn start_groups(fluid: &Fluid) -> Vec<usize> {
    let s = fluid.config.rest_spacing.to_f64();
    let at: Vec<[f64; 3]> = fluid
        .positions
        .iter()
        .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
        .collect();
    let lo = |a: usize| at.iter().map(|p| p[a]).fold(f64::MAX, f64::min);
    let hi = |a: usize| at.iter().map(|p| p[a]).fold(f64::MIN, f64::max);
    let (low, high) = ([lo(0), lo(1), lo(2)], [hi(0), hi(1), hi(2)]);
    at.iter()
        .map(|p| {
            let first_two = |gap: f64| gap < 1.5 * s;
            let wall = first_two(high[0] - p[0]);
            let floor = first_two(p[1] - low[1]);
            let side = first_two(p[2] - low[2]) || first_two(high[2] - p[2]);
            if first_two(p[0] - low[0]) {
                5
            } else if first_two(high[1] - p[1]) {
                4
            } else if wall && (floor || side) {
                3
            } else if floor || side {
                2
            } else {
                usize::from(wall)
            }
        })
        .collect()
}

/// Every particle away from the free faces starts at the rest density. In the interior and on the +x face away from
/// its edges the neighbourhood is the whole lattice, which `lattice_mass` makes exactly `rho0`: 1 to rounding, that is
/// two units (2^-64) of the solver's `h^9`, the smallest product in the mass (its own cut, the one of `pi h^9` and
/// the ones carried from `h^2` to `h^8` come to about 1.4 units together), and 1e-12 for this sum in f64. Along the floor and
/// the sides the wall's lattice may be shifted against the water's: within 1 %, the measure `startup` was written with.
/// The edges where the +x wall meets the floor and the sides are a group of their own, with the same 1 %.
#[test]
#[ignore = "runtime: measurement"]
fn every_particle_starts_at_rest_density() {
    let mut wrong = 0;
    for n in [11, 22] {
        let (fluid, _, _) = scene(n);
        let h = fluid.config.kernel_radius.to_f64();
        let h3 = h * h * h;
        let rounding = 2.0 / (18_446_744_073_709_551_616.0 * h3 * h3 * h3) + 1e-12;
        let bounds = [rounding, rounding, 0.01, 0.01, f64::INFINITY, f64::INFINITY];
        let (ratios, groups) = (start_ratios(&fluid), start_groups(&fluid));
        for (g, name) in GROUPS.iter().enumerate() {
            let of: Vec<f64> = ratios
                .iter()
                .zip(&groups)
                .filter(|&(_, &k)| k == g)
                .map(|(&r, _)| r)
                .collect();
            assert!(!of.is_empty(), "n = {n}: no particle in {name}");
            let min = of.iter().copied().fold(f64::MAX, f64::min);
            let max = of.iter().copied().fold(f64::MIN, f64::max);
            let off = of.iter().filter(|r| (*r - 1.0).abs() > bounds[g]).count();
            println!(
                "start n = {n}: {name}: {} particles, rho/rho0 - 1 from {:+.3e} to {:+.3e}, bound {:.3e}, {off} over it",
                of.len(),
                min - 1.0,
                max - 1.0,
                bounds[g]
            );
            wrong += off;
        }
    }
    assert_eq!(wrong, 0, "particles off the rest density before any step");
}

/// In the first substep after release no particle moves upward faster than `g dt`. At release the pressure less the
/// hydrostatic one is harmonic, 0 on top and `-rho g (H - y)` on the free front, with no slope across the walls and the
/// floor; the vertical acceleration is harmonic too, 0 on the floor, not above 0 on top and `-g` on the front, so it is
/// above 0 nowhere. `g dt` is one substep of gravity, the size of a discrete step.
#[test]
#[ignore = "runtime: measurement"]
fn the_released_water_does_not_start_upward() {
    let mut wrong = 0;
    for n in [11, 22] {
        let (mut fluid, _, _) = scene(n);
        let groups = start_groups(&fluid);
        let per_second = 60 * fluid.config.substeps as i64;
        fluid.config.substeps = 1;
        let bound = 9.81 / per_second as f64;
        let start = fluid.positions.clone();
        fluid
            .step(Fix128::from_ratio(1, per_second))
            .expect("no solid of this fluid has walls");
        for (g, name) in GROUPS.iter().enumerate() {
            let mut best = (f64::MIN, 0);
            let (mut count, mut over) = (0, 0);
            for (i, v) in fluid.velocities.iter().enumerate() {
                if groups[i] == g {
                    let up = v.y.to_f64();
                    count += 1;
                    over += usize::from(up > bound);
                    if up > best.0 {
                        best = (up, i);
                    }
                }
            }
            assert!(count > 0, "n = {n}: no particle in {name}");
            let p = start[best.1];
            println!(
                "release n = {n}: {name}: {count} particles, largest upward speed {:+.4} m/s from ({:.4}, {:.4}, {:.4}), bound {bound:.4}, {over} over it",
                best.0,
                p.x.to_f64(),
                p.y.to_f64(),
                p.z.to_f64()
            );
            wrong += over;
        }
    }
    assert_eq!(wrong, 0, "particles thrown up by the first substep");
}
