//! `assign::assign_min_sq` against independent references: every permutation of up to eight points (exact integer
//! costs), the lexicographic choice among ties, relabelling, the no-meeting property of straight simultaneous paths
//! (Turpin, Michael and Kumar 2014), a pinned digest, and the refusals.
//!
//! The points of the exact cases lie on a grid of 1/16 m within ±64 m, so every square and every sum of the cost is
//! exact in `Fix128` and equals the integer cost in units of 1/256 m² computed here with `i64`.

use alice_physics_core::assign::{assign_min_sq, AssignError};
use alice_physics_core::math::{Fix128, Vec3Fix};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    /// an integer in [lo, hi]
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

/// grid point in sixteenths of a metre
type G = [i64; 3];

fn fix(g: G) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_ratio(g[0], 16),
        Fix128::from_ratio(g[1], 16),
        Fix128::from_ratio(g[2], 16),
    )
}

fn sq_units(a: G, b: G) -> i64 {
    (0..3).map(|k| (a[k] - b[k]).pow(2)).sum()
}

fn next_permutation(p: &mut [usize]) -> bool {
    let n = p.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && p[i - 1] >= p[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while p[j] <= p[i - 1] {
        j -= 1;
    }
    p.swap(i - 1, j);
    p[i..].reverse();
    true
}

/// (least integer cost, the lexicographically smallest permutation reaching it), by visiting every permutation in
/// lexicographic order and keeping only strict improvements
fn brute(from: &[G], to: &[G]) -> (i64, Vec<usize>) {
    let n = from.len();
    let mut p: Vec<usize> = (0..n).collect();
    let mut best = (i64::MAX, p.clone());
    loop {
        let c: i64 = (0..n).map(|i| sq_units(from[i], to[p[i]])).sum();
        if c < best.0 {
            best = (c, p.clone());
        }
        if !next_permutation(&mut p) {
            return best;
        }
    }
}

/// the sum of the pairing's costs in `Fix128`, `(dx·dx + dy·dy) + dz·dz` per pair, summed in pair order
fn fix_cost(from: &[Vec3Fix], to: &[Vec3Fix], p: &[usize]) -> Fix128 {
    p.iter().enumerate().fold(Fix128::ZERO, |s, (i, &j)| {
        let d = from[i] - to[j];
        s + ((d.x * d.x + d.y * d.y) + d.z * d.z)
    })
}

fn points(rng: &mut Lcg, n: usize, span: i64) -> Vec<G> {
    (0..n)
        .map(|_| {
            [
                rng.int(-span, span),
                rng.int(-span, span),
                rng.int(-span, span),
            ]
        })
        .collect()
}

fn check_against_brute(from: &[G], to: &[G], ctx: &str) {
    let (best, perm) = brute(from, to);
    let (fx, tx): (Vec<_>, Vec<_>) = (
        from.iter().map(|&g| fix(g)).collect(),
        to.iter().map(|&g| fix(g)).collect(),
    );
    let got = assign_min_sq(&fx, &tx).unwrap();
    assert_eq!(got, perm, "{ctx}: permutation");
    assert_eq!(
        fix_cost(&fx, &tx, &got),
        Fix128::from_ratio(best, 256),
        "{ctx}: cost bit for bit"
    );
}

#[test]
fn the_least_sum_and_its_permutation_match_every_permutation_up_to_eight() {
    let mut rng = Lcg(0x00A5_516E);
    let mut compared = 0;
    for n in 1..=8usize {
        let trials = if n == 8 { 6 } else { 25 };
        for t in 0..trials {
            let from = points(&mut rng, n, 1024);
            let to = points(&mut rng, n, 1024);
            check_against_brute(&from, &to, &format!("n {n} trial {t}"));
            compared += 1;
        }
    }
    assert_eq!(compared, 7 * 25 + 6);
}

/// On a coarse grid many permutations reach the least sum: the one returned is the lexicographically smallest
/// (all points at one place: the identity; a square to itself shifted: the brute force's choice)
#[test]
fn ties_take_the_lexicographically_smallest_permutation() {
    let mut rng = Lcg(77);
    let mut tied = 0;
    for n in 2..=7usize {
        for t in 0..30 {
            let from = points(&mut rng, n, 1);
            let to = points(&mut rng, n, 1);
            // count the scenes that really have a tie (more than one permutation at the least sum)
            let (best, _) = brute(&from, &to);
            let mut p: Vec<usize> = (0..n).collect();
            let mut at_best = 0;
            loop {
                let c: i64 = (0..n).map(|i| sq_units(from[i], to[p[i]])).sum();
                at_best += usize::from(c == best);
                if !next_permutation(&mut p) {
                    break;
                }
            }
            tied += usize::from(at_best > 1);
            check_against_brute(&from, &to, &format!("tie n {n} trial {t}"));
        }
    }
    assert!(tied > 50, "only {tied} scenes had a tie");
    let one = [[3, -2, 5]; 6];
    let to = points(&mut rng, 6, 40);
    let got = assign_min_sq(
        &one.iter().map(|&g| fix(g)).collect::<Vec<_>>(),
        &to.iter().map(|&g| fix(g)).collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(
        got,
        (0..6).collect::<Vec<_>>(),
        "every permutation ties: the identity"
    );
}

/// Relabelling the points relabels the pairing, relabelling the places relabels the places, the least sum stays bit
/// for bit (generic positions: the least sum is reached once)
#[test]
fn relabelling_the_points_relabels_the_pairing() {
    let mut rng = Lcg(4242);
    for n in [5usize, 12, 30] {
        let from: Vec<Vec3Fix> = points(&mut rng, n, 4096).into_iter().map(fix).collect();
        let to: Vec<Vec3Fix> = points(&mut rng, n, 4096).into_iter().map(fix).collect();
        let base = assign_min_sq(&from, &to).unwrap();
        let mut sigma: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            sigma.swap(k, rng.int(0, k as i64) as usize);
        }
        let from2: Vec<Vec3Fix> = sigma.iter().map(|&k| from[k]).collect();
        let got = assign_min_sq(&from2, &to).unwrap();
        for k in 0..n {
            assert_eq!(got[k], base[sigma[k]], "n {n}: point {k} relabelled");
        }
        let to2: Vec<Vec3Fix> = sigma.iter().map(|&k| to[k]).collect();
        let got = assign_min_sq(&from, &to2).unwrap();
        for i in 0..n {
            assert_eq!(
                sigma[got[i]], base[i],
                "n {n}: place of point {i} relabelled"
            );
        }
        assert_eq!(
            fix_cost(&from, &to2, &got),
            fix_cost(&from, &to, &base),
            "n {n}: the least sum"
        );
    }
}

/// Discs of radius `R` whose starts and whose places are each at least `2√2 R` apart, all moving at once along
/// straight segments at constant speed: under the least-sum pairing no two come closer than `2R` (the closest
/// approach of each pair, in closed form). A random pairing of the same scenes does meet, so the check can fail.
#[test]
fn straight_simultaneous_paths_of_spaced_discs_do_not_meet() {
    let r = 0.5f64;
    let spacing = 2.0 * 2f64.sqrt() * r;
    let mut rng = Lcg(2014);
    let mut random_met = 0;
    let mut pairs = 0u64;
    for trial in 0..40 {
        let n = 24;
        let spread = |rng: &mut Lcg| -> Vec<[f64; 3]> {
            let mut out: Vec<[f64; 3]> = Vec::new();
            while out.len() < n {
                let c = [
                    rng.int(-160, 160) as f64 / 16.0,
                    rng.int(-160, 160) as f64 / 16.0,
                    if trial % 2 == 0 {
                        0.0
                    } else {
                        rng.int(-48, 48) as f64 / 16.0
                    },
                ];
                if out.iter().all(|o| {
                    ((0..3).map(|k| (o[k] - c[k]) * (o[k] - c[k])).sum::<f64>()).sqrt() >= spacing
                }) {
                    out.push(c);
                }
            }
            out
        };
        let (s, g) = (spread(&mut rng), spread(&mut rng));
        let to_fix = |p: &[f64; 3]| {
            Vec3Fix::new(
                Fix128::from_f64(p[0]),
                Fix128::from_f64(p[1]),
                Fix128::from_f64(p[2]),
            )
        };
        let pairing = assign_min_sq(
            &s.iter().map(to_fix).collect::<Vec<_>>(),
            &g.iter().map(to_fix).collect::<Vec<_>>(),
        )
        .unwrap();
        let closest = |p: &[usize]| -> f64 {
            let mut least = f64::INFINITY;
            for i in 0..n {
                for k in i + 1..n {
                    let a: Vec<f64> = (0..3).map(|d| s[i][d] - s[k][d]).collect();
                    let b: Vec<f64> = (0..3)
                        .map(|d| (g[p[i]][d] - s[i][d]) - (g[p[k]][d] - s[k][d]))
                        .collect();
                    let bb: f64 = b.iter().map(|x| x * x).sum();
                    let ab: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
                    let t = if bb == 0.0 {
                        0.0
                    } else {
                        (-ab / bb).clamp(0.0, 1.0)
                    };
                    let d: f64 = (0..3)
                        .map(|d| (a[d] + t * b[d]) * (a[d] + t * b[d]))
                        .sum::<f64>()
                        .sqrt();
                    least = least.min(d);
                }
            }
            least
        };
        let least = closest(&pairing);
        assert!(
            least > 2.0 * r,
            "trial {trial}: discs come within {least} m"
        );
        pairs += (n * (n - 1) / 2) as u64;
        let mut random: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            random.swap(k, rng.int(0, k as i64) as usize);
        }
        random_met += usize::from(closest(&random) <= 2.0 * r);
    }
    assert_eq!(pairs, 40 * 276);
    assert!(
        random_met > 0,
        "no random pairing met: the scenes do not test the property"
    );
}

/// The pairing of a fixed scene of 60 points, and its least sum, as a digest: the same on every machine
#[test]
fn the_pairing_of_a_fixed_scene_has_its_digest() {
    use sha2::{Digest, Sha256};
    let mut rng = Lcg(20_261_209);
    let from: Vec<Vec3Fix> = (0..60)
        .map(|_| {
            Vec3Fix::new(
                Fix128::from_ratio(rng.int(-100_000, 100_000), 997),
                Fix128::from_ratio(rng.int(-100_000, 100_000), 991),
                Fix128::from_ratio(rng.int(-100_000, 100_000), 983),
            )
        })
        .collect();
    let to: Vec<Vec3Fix> = (0..60)
        .map(|_| {
            Vec3Fix::new(
                Fix128::from_ratio(rng.int(-100_000, 100_000), 977),
                Fix128::from_ratio(rng.int(-100_000, 100_000), 971),
                Fix128::from_ratio(rng.int(-100_000, 100_000), 967),
            )
        })
        .collect();
    let p = assign_min_sq(&from, &to).unwrap();
    let mut h = Sha256::new();
    for &j in &p {
        h.update((j as u64).to_le_bytes());
    }
    let c = fix_cost(&from, &to, &p);
    h.update(c.hi.to_le_bytes());
    h.update(c.lo.to_le_bytes());
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, DIGEST, "pairing {p:?}");
}

const DIGEST: &str = "332a5483177faf883e85f0d593afa02d03ca34431b4b95783e9230aed2a55807";

#[test]
fn what_cannot_be_paired_is_refused() {
    let a = [Vec3Fix::ZERO; 3];
    let b = [Vec3Fix::ZERO; 2];
    assert_eq!(
        assign_min_sq(&a, &b),
        Err(AssignError::LengthMismatch { from: 3, to: 2 })
    );
    assert_eq!(assign_min_sq(&[], &[]), Ok(Vec::new()));
    // a squared distance past the range: 2^62 apart
    let far = Vec3Fix::new(Fix128::from_int(1 << 61), Fix128::ZERO, Fix128::ZERO);
    let near = Vec3Fix::new(Fix128::from_int(-(1 << 61)), Fix128::ZERO, Fix128::ZERO);
    assert_eq!(
        assign_min_sq(&[far, near], &[near, far]),
        Err(AssignError::Overflow)
    );
    // one point, one place: the only pairing
    assert_eq!(assign_min_sq(&[far], &[far]), Ok(vec![0]));
}
