//! DIAGNOSTIC (scratch, never pushed): independent static scan of the crumple.
//! Truth = every mesh edge tested against every triangle that shares none of its
//! vertices (Moller-Trumbore copy below), at three instants per frame:
//! end of previous frame, after the pinned boundary is written, end of the step.
//! Also the pub count with `before` taken after the write (as the tests do) and before it.
use alice_physics_core::cloth::Cloth;
use alice_physics_core::math::{Fix128, Vec3Fix};
use std::collections::BTreeSet;

fn seg_tri_strict(p0: Vec3Fix, p1: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> bool {
    let dir = p1 - p0;
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let mut det = e1.dot(h);
    if det.is_zero() {
        return false;
    }
    let s = p0 - a;
    let q = s.cross(e1);
    let mut u = s.dot(h);
    let mut v = dir.dot(q);
    let mut t = e2.dot(q);
    if det < Fix128::ZERO {
        det = Fix128::ZERO - det;
        u = Fix128::ZERO - u;
        v = Fix128::ZERO - v;
        t = Fix128::ZERO - t;
    }
    u > Fix128::ZERO && v > Fix128::ZERO && u + v < det && t > Fix128::ZERO && t < det
}

fn seg_tri(p0: Vec3Fix, p1: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> bool {
    let dir = p1 - p0;
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let mut det = e1.dot(h);
    if det.is_zero() {
        return false;
    }
    let s = p0 - a;
    let q = s.cross(e1);
    let mut u = s.dot(h);
    let mut v = dir.dot(q);
    let mut t = e2.dot(q);
    if det < Fix128::ZERO {
        det = Fix128::ZERO - det;
        u = Fix128::ZERO - u;
        v = Fix128::ZERO - v;
        t = Fix128::ZERO - t;
    }
    !(u < Fix128::ZERO || v < Fix128::ZERO || u + v > det || t < Fix128::ZERO || t > det)
}

const RES: usize = 9;
fn pinned(i: usize) -> bool {
    let (r, c) = (i / RES, i % RES);
    r == 0 || c == 0 || r == RES - 1 || c == RES - 1
}

/// (strict free, strict mixed, strict all-pinned)
fn cats(pos: &[Vec3Fix], tris: &[[usize; 3]], edges: &[(usize, usize)]) -> (usize, usize, usize) {
    let (mut f, mut m, mut ap) = (0, 0, 0);
    for &(a, b) in edges {
        for t in tris {
            if t.contains(&a) || t.contains(&b) {
                continue;
            }
            if seg_tri_strict(pos[a], pos[b], pos[t[0]], pos[t[1]], pos[t[2]]) {
                let np = [a, b, t[0], t[1], t[2]].iter().filter(|&&i| pinned(i)).count();
                if np == 0 { f += 1 } else if np == 5 { ap += 1 } else { m += 1 }
            }
        }
    }
    (f, m, ap)
}

/// (all, with a pinned vertex) edge-triangle intersections
fn scan(pos: &[Vec3Fix], tris: &[[usize; 3]], edges: &[(usize, usize)]) -> (usize, usize) {
    let (mut all, mut pin) = (0, 0);
    for &(a, b) in edges {
        for t in tris {
            if t.contains(&a) || t.contains(&b) {
                continue;
            }
            if seg_tri(pos[a], pos[b], pos[t[0]], pos[t[1]], pos[t[2]]) {
                all += 1;
                if pinned(a) || pinned(b) || t.iter().any(|&i| pinned(i)) {
                    pin += 1;
                }
            }
        }
    }
    (all, pin)
}

fn run(label: &str, self_collision: bool, steps: usize, extra: u64) {
    let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::from_int(8), Fix128::from_int(8), RES, RES, Fix128::from_ratio(1, 100));
    cloth.config.self_collision = self_collision;
    cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
    let bump = Fix128::from_ratio(1, 8) + Fix128::from_raw(0, extra);
    cloth.positions[4 * RES + 4].y = bump;
    cloth.prev_positions[4 * RES + 4].y = bump;
    let rest = cloth.positions.clone();
    for i in 0..RES * RES {
        if pinned(i) {
            cloth.inv_masses[i] = Fix128::ZERO;
        }
    }
    let tris: Vec<[usize; 3]> = cloth.triangles.clone();
    let mut es = BTreeSet::new();
    for t in &tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            es.insert((a.min(b), a.max(b)));
        }
    }
    let edges: Vec<(usize, usize)> = es.into_iter().collect();
    let dt = Fix128::from_ratio(1, 60);
    let center = Fix128::from_int(4);
    let total = Fix128::from_int(steps as i64);
    let (mut sum_after, mut sum_before, mut sum_end, mut sum_write) = (0, 0, 0, 0);
    let mut sum_end_free = 0;
    for s in 0..steps {
        let pre = cloth.positions.clone();
        let (prev_end, _) = scan(&pre, &tris, &edges);
        let shrink = Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
        for (i, r) in rest.iter().enumerate() {
            if pinned(i) {
                cloth.positions[i].x = center + (r.x - center) * shrink;
                cloth.positions[i].z = center + (r.z - center) * shrink;
            }
        }
        let after_write = cloth.positions.clone();
        let (at_write, at_write_pin) = scan(&after_write, &tris, &edges);
        cloth.step(dt);
        let pub_after = cloth.remaining_self_contact_crossings(&after_write);
        let pub_before = cloth.remaining_self_contact_crossings(&pre);
        let (end, end_pin) = scan(&cloth.positions, &tris, &edges);
        let (cf, cm, cap) = cats(&cloth.positions, &tris, &edges);
        let (wf, wm, wap) = cats(&after_write, &tris, &edges);
        let (pf, pm, pap) = cats(&pre, &tris, &edges);
        sum_after += pub_after;
        sum_before += pub_before;
        sum_end += end;
        sum_end_free += end - end_pin;
        sum_write += at_write.saturating_sub(prev_end);
        if prev_end + at_write + end + pub_after + pub_before + cf + cm + cap > 0 {
            println!(
                "{label} f{s:3}: scan prev_end {prev_end} after_write {at_write} (pinned {at_write_pin}) end {end} (pinned {end_pin}) | pub before=after_write {pub_after} before=pre_write {pub_before} | strict(free,mixed,allpin) pre ({pf},{pm},{pap}) write ({wf},{wm},{wap}) end ({cf},{cm},{cap})"
            );
        }
    }
    println!(
        "{label} TOTAL: pub(after_write) {sum_after} pub(pre_write) {sum_before} | scan sum end {sum_end} (free {sum_end_free}) sum write-made {sum_write}"
    );
}

#[test]
#[ignore = "diagnostic print"]
fn diag_static_scan() {
    // tooth of the truth counter: two hand-built triangles that cross, then the same pair apart
    let v = |x: i64, y: i64, z: i64| Vec3Fix::new(Fix128::from_int(x), Fix128::from_int(y), Fix128::from_int(z));
    let tris = [[0usize, 1, 2], [3, 4, 5]];
    let edges = [(0usize, 1usize), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)];
    // triangle A in the plane y = 0; triangle B vertical through it (edge 3-4 pierces A)
    let crossing = [v(0, 0, 0), v(4, 0, 0), v(0, 0, 4), v(1, -1, 1), v(1, 1, 1), v(3, 1, 3)];
    let mut apart = crossing;
    for p in &mut apart[3..] {
        p.y = p.y + Fix128::from_int(5);
    }
    let (c, _) = scan(&crossing, &tris, &edges);
    let (a, _) = scan(&apart, &tris, &edges);
    let strict_c: usize = edges.iter().map(|&(a, b)| tris.iter().filter(|t| !t.contains(&a) && !t.contains(&b) && seg_tri_strict(crossing[a], crossing[b], crossing[t[0]], crossing[t[1]], crossing[t[2]])).count()).sum();
    println!("TOOTH strict crossing {strict_c} (want 1)");
    assert_eq!(strict_c, 1);
    println!("TOOTH crossing pair counts {c} (want >= 1), apart pair counts {a} (want 0)");
    assert!(c >= 1 && a == 0, "truth counter is blind or over-counts: crossing {c} apart {a}");
    for steps in [20usize, 40, 100] {
        run(&format!("crumple{steps} on"), true, steps, 0);
    }
    run("crumple20 off", false, 20, 0);
    for extra in [50331648u64, 570425344, 52776558133248] {
        run(&format!("ens {extra} on"), true, 60, extra);
        run(&format!("ens {extra} off"), false, 60, extra);
    }
}
