//! Oracles for the parts of a soft block's step that a landing can't single out: the band's
//! factorisation against a dense solve, the refusal of a matrix that isn't positive, and the
//! nearest rotation against its definition.

use super::{
    held, horn_matrix, nearest_rotation, rotation, Band, Fix128, Layout, SoftBlockConfig,
    SoftBlockParticipant, Triple, Vec3Fix, NOUGHT,
};

fn ratio(a: i64, b: i64) -> Fix128 {
    Fix128::from_ratio(a, b)
}

/// Whole numbers from −50 to 50, always the same ones.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % 101) as i64 - 50
    }

    fn matrix(&mut self) -> [Triple; 3] {
        [0; 3].map(|_| [0; 3].map(|_| ratio(self.next(), 25)))
    }
}

/// oracle: Gauss's elimination with row exchanges on the full matrix, in `f64`.
fn dense(a: Vec<Vec<f64>>, b: Vec<f64>) -> Vec<f64> {
    let mut rows: Vec<Vec<f64>> = a
        .into_iter()
        .zip(b)
        .map(|(mut row, b)| {
            row.push(b);
            row
        })
        .collect();
    let n = rows.len();
    let mut done: Vec<Vec<f64>> = Vec::new();
    for i in 0..n {
        let best = (0..rows.len())
            .max_by(|&p, &q| rows[p][i].abs().total_cmp(&rows[q][i].abs()))
            .expect("a row");
        let first = rows.swap_remove(best);
        for row in &mut rows {
            let share = row[i] / first[i];
            for (r, f) in row.iter_mut().zip(&first) {
                *r -= share * f;
            }
        }
        done.push(first);
    }
    let mut x: Vec<f64> = vec![0.0; n];
    for (i, row) in done.iter().enumerate().rev() {
        let known: f64 = row[i + 1..n]
            .iter()
            .zip(&x[i + 1..])
            .map(|(r, x)| r * x)
            .sum();
        x[i] = (row[n] - known) / row[i];
    }
    x
}

#[test]
fn the_factors_solve_what_a_dense_elimination_solves() {
    let mut numbers = Numbers(7);
    for (n, band) in [(1, 2), (9, 3), (24, 11), (30, 40)] {
        let mut matrix = Band::new(n, band);
        let mut full = vec![vec![0.0; n]; n];
        for (i, j) in (0..n).flat_map(|i| (0..i).map(move |j| (i, j))) {
            if i - j <= band {
                let v = numbers.next();
                matrix.add(i, j, ratio(v, 25));
                full[i][j] = v as f64 / 25.0;
                full[j][i] = full[i][j];
            }
        }
        // positive because the diagonal outweighs its row
        for (i, row) in full.iter_mut().enumerate() {
            let d = 1 + row.iter().map(|v| v.abs()).sum::<f64>() as i64 + 1;
            matrix.add(i, i, Fix128::from_int(d));
            row[i] = d as f64;
        }
        let right: Vec<i64> = (0..n).map(|_| numbers.next()).collect();
        let mut x: Vec<Fix128> = right.iter().map(|&v| Fix128::from_int(v)).collect();
        let factors = matrix.factorised().expect("a positive matrix");
        factors.forward(&mut x, 0);
        factors.backward(&mut x);
        let due = dense(full, right.iter().map(|&v| v as f64).collect());
        for (x, due) in x.iter().zip(&due) {
            assert!((x.to_f64() - due).abs() < 1e-11, "{n} {band}");
        }
    }
}

#[test]
fn a_matrix_that_is_not_positive_has_no_factors() {
    let of = |a: i64, b: i64, c: i64| {
        let mut m = Band::new(2, 1);
        m.add(0, 0, Fix128::from_int(a));
        m.add(1, 0, Fix128::from_int(b));
        m.add(1, 1, Fix128::from_int(c));
        m.factorised().is_some()
    };
    assert!(of(2, 1, 1));
    assert!(!of(0, 0, 1) && !of(-1, 0, 1), "the first pivot");
    assert!(!of(1, 1, 1) && !of(1, 2, 1), "the second pivot");
}

/// By columns, the rotation of the quaternion `(w, x, y, z) / 10`: here `w² + x² + y² + z² = 100`.
fn turned([w, x, y, z]: [i64; 4]) -> [Triple; 3] {
    assert_eq!(w * w + x * x + y * y + z * z, 100);
    let r = |v: i64| ratio(v, 100);
    [
        [
            r(100 - 2 * (y * y + z * z)),
            r(2 * (x * y + w * z)),
            r(2 * (x * z - w * y)),
        ],
        [
            r(2 * (x * y - w * z)),
            r(100 - 2 * (x * x + z * z)),
            r(2 * (y * z + w * x)),
        ],
        [
            r(2 * (x * z + w * y)),
            r(2 * (y * z - w * x)),
            r(100 - 2 * (x * x + y * y)),
        ],
    ]
}

const QUATERNIONS: [[i64; 4]; 8] = [
    [10, 0, 0, 0],
    [0, 6, 8, 0],
    [1, 1, 7, 7],
    [1, 3, 3, 9],
    [5, -5, 5, 5],
    [-1, 5, -5, 7],
    [2, 4, -4, 8],
    [0, 0, 0, 10],
];

fn overlap(r: &[Triple; 3], f: &[Triple; 3]) -> Fix128 {
    let pairs = r.iter().flatten().zip(f.iter().flatten());
    pairs.fold(Fix128::ZERO, |s, (a, b)| s + *a * *b)
}

fn near(a: &[Triple; 3], b: &[Triple; 3], within: Fix128) -> bool {
    let pairs = a.iter().flatten().zip(b.iter().flatten());
    pairs.into_iter().all(|(a, b)| (*a - *b).abs() < within)
}

/// oracle: the definition, `qᵀ N q = tr(R(q)ᵀ F)` for every unit quaternion.
#[test]
fn horns_matrix_measures_the_overlap() {
    let mut numbers = Numbers(3);
    for _ in 0..20 {
        let f = numbers.matrix();
        let n = horn_matrix(&f);
        for q in QUATERNIONS {
            let unit = q.map(|v| ratio(v, 10));
            let mut sum = Fix128::ZERO;
            for i in 0..4 {
                for (j, &entry) in n[i].iter().enumerate() {
                    assert_eq!(entry, n[j][i]);
                    sum = sum + unit[i] * entry * unit[j];
                }
            }
            let off = sum - overlap(&turned(q), &f);
            assert!(off.abs() < ratio(1, 1 << 50), "{q:?}");
        }
    }
}

/// oracle: the definition: a proper rotation, and no other one overlaps more, close by or far.
#[test]
fn the_nearest_rotation_is_proper_and_nearest() {
    let fine = ratio(1, 1 << 40);
    let one = [
        [Fix128::ONE, Fix128::ZERO, Fix128::ZERO],
        [Fix128::ZERO, Fix128::ONE, Fix128::ZERO],
        [Fix128::ZERO, Fix128::ZERO, Fix128::ONE],
    ];
    let mut numbers = Numbers(11);
    for round in 0..60 {
        let mut f = numbers.matrix();
        if round % 3 == 1 {
            // flat
            f[2] = [0, 1, 2].map(|c| f[0][c] - f[1][c].double());
        } else if round % 3 == 2 {
            f = f.map(|c| c.map(|v| v * Fix128::from_int(1 << 20)));
        }
        let r = nearest_rotation(&f);
        for i in 0..3 {
            for j in 0..3 {
                let product = (0..3).fold(Fix128::ZERO, |s, c| s + r[i][c] * r[j][c]);
                assert!((product - one[i][j]).abs() < fine, "round {round}");
            }
        }
        let normal = [
            r[0][1] * r[1][2] - r[0][2] * r[1][1],
            r[0][2] * r[1][0] - r[0][0] * r[1][2],
            r[0][0] * r[1][1] - r[0][1] * r[1][0],
        ];
        assert!(near(&[r[0], r[1], normal], &r, fine), "a mirror image");
        let size = f.iter().flatten().fold(Fix128::ZERO, |s, v| s + v.abs());
        let own = overlap(&r, &f) + size * fine;
        for q in QUATERNIONS {
            assert!(overlap(&turned(q), &f) <= own, "round {round}, {q:?}");
        }
        // turned a little further about each axis, both ways: (4, 3, 5) / 5 is too far, so
        // (1 − e²) / (1 + e²) and 2e / (1 + e²) with e = 1/1000
        let (c, s) = (ratio(999_999, 1_000_001), ratio(2000, 1_000_001));
        for axis in 0..3 {
            for s in [s, -s] {
                let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
                let other = r.map(|mut v| {
                    (v[a], v[b]) = (c * v[a] - s * v[b], s * v[a] + c * v[b]);
                    v
                });
                assert!(overlap(&other, &f) <= own, "round {round}");
            }
        }
    }
    // a turn is its own nearest one, whatever its size
    for q in QUATERNIONS {
        let scaled = turned(q).map(|c| c.map(|v| v * ratio(3, 7)));
        assert!(near(&nearest_rotation(&scaled), &turned(q), fine), "{q:?}");
    }
    // nothing at all, and a full mirror image, give no turn: the first of equals
    assert_eq!(nearest_rotation(&[NOUGHT; 3]), one);
    let mirror = one.map(|c| c.map(|v| -v));
    assert!(near(
        &nearest_rotation(&nearest_rotation(&mirror)),
        &nearest_rotation(&mirror),
        fine
    ));
}

/// Where both are defined, the polar factor and Horn's rotation are one; a flat matrix takes
/// Horn's.
#[test]
fn both_ways_to_a_rotation_agree() {
    let mut numbers = Numbers(5);
    let mut compared = 0;
    for _ in 0..60 {
        let f = numbers.matrix();
        let turn = rotation(&f);
        assert!(near(&turn, &nearest_rotation(&f), ratio(1, 1 << 30)));
        compared += 1;
    }
    assert_eq!(compared, 60);
    let flat = [[Fix128::ONE, Fix128::ZERO, Fix128::ZERO], NOUGHT, NOUGHT];
    assert_eq!(rotation(&flat), nearest_rotation(&flat));
}

/// oracle: 3-4-5 triangles, from the smallest pushes to the largest.
#[test]
fn a_push_along_the_ground_is_cut_to_its_cone() {
    for scale in [ratio(1, 1 << 40), Fix128::ONE, Fix128::from_int(1 << 45)] {
        let along = [scale * Fix128::from_int(-3), scale * Fix128::from_int(4)];
        let five = scale * Fix128::from_int(5);
        let slack = scale * ratio(1, 1 << 20);
        assert_eq!(held(along, five + slack), along);
        let cut = held(along, five * ratio(1, 5));
        for (cut, due) in cut.iter().zip([ratio(-3, 5), ratio(4, 5)]) {
            assert!((*cut - scale * due).abs() < slack, "{scale:?}");
        }
        assert_eq!(held(along, Fix128::ZERO), [Fix128::ZERO; 2]);
    }
    assert_eq!(held([Fix128::ZERO; 2], Fix128::ZERO), [Fix128::ZERO; 2]);
}

/// Thin blocks take all their vertices, others as many as their largest face; the band covers
/// every pair of vertices of an element.
#[test]
fn the_layout_counts_what_the_step_works_on() {
    for (cubes, vertices, most) in [
        ([1, 1, 1], 8, 8),
        ([1, 6, 1], 28, 28),
        ([6, 2, 1], 42, 42),
        ([2, 1, 6], 42, 42),
        ([2, 2, 2], 27, 9),
        ([2, 4, 2], 45, 15),
        ([4, 3, 2], 60, 20),
    ] {
        let layout = Layout::of(cubes);
        assert_eq!((layout.vertices(), layout.most_touching), (vertices, most));
        let soft = SoftBlockParticipant::new(&SoftBlockConfig {
            cubes,
            cell: Fix128::ONE,
            corner: Vec3Fix::ZERO,
            ground: Fix128::ZERO,
            young: Fix128::from_int(10_000_000),
            poisson: Fix128::ZERO,
            density: Fix128::from_int(10),
            damping: Fix128::ZERO,
            friction: Fix128::ZERO,
        })
        .expect("block");
        let widest = soft.elements.iter().map(|e| {
            let v = e.vertices;
            v.iter().max().expect("four") - v.iter().min().expect("four")
        });
        assert_eq!(3 * widest.max().expect("elements") + 2, layout.band);
        let mut numbers: Vec<usize> = soft.elements.iter().flat_map(|e| e.vertices).collect();
        numbers.sort_unstable();
        numbers.dedup();
        assert_eq!(numbers.len(), vertices);
    }
}

/// The first vertices are the dearest to touch; the counts of one cube are written out here.
#[test]
fn the_most_work_is_counted_from_the_first_vertices() {
    // 24 rows, a band of 23, all eight vertices: 6 elements; 23² (72 − 46) / 6 products of the
    // factorisation; 3 (24 + 21 + … + 3) rows of 23 for the columns; pushes 24² · 30
    let columns: u64 = (1..=8).map(|k| 3 * 3 * k * 23).sum();
    let pairs: u64 = (0..8).map(|v| 3 * (24 - 3 * v) * (3 * v + 2)).sum();
    let due = [6, 529 * 26 / 6, columns, pairs, 576 * 30];
    assert_eq!(Layout::of([1, 1, 1]).most_work(), due);
    // nothing about it depends on which way the block lies
    let work = |cubes| Layout::of(cubes).most_work();
    assert_eq!(work([4, 2, 3]), work([2, 3, 4]));
    // counted without wrapping, past 32 bits
    let largest = work([16, 16, 16]);
    assert!(
        largest[2] > 1 << 32 && largest.iter().all(|&n| n < 1 << 48),
        "{largest:?}"
    );
}
