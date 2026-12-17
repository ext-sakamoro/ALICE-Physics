//! DIAGNOSTIC (scratch, never pushed): gap between free cloth and the pinned primitives
//! at each pin write, vs the pins' move that frame; on vs off.
use alice_physics_core::cloth::Cloth;
use alice_physics_core::math::{Fix128, Vec3Fix};

const RES: usize = 9;
fn pinned(i: usize) -> bool {
    let (r, c) = (i / RES, i % RES);
    r == 0 || c == 0 || r == RES - 1 || c == RES - 1
}
type V = [f64; 3];
fn f(v: Vec3Fix) -> V {
    let (x, y, z) = v.to_f32();
    [x as f64, y as f64, z as f64]
}
fn sub(a: V, b: V) -> V { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: V, b: V) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn len(a: V) -> f64 { dot(a, a).sqrt() }
/// point-triangle distance (Ericson, closest point on triangle)
fn pt_tri(p: V, a: V, b: V, c: V) -> f64 {
    let ab = sub(b, a); let ac = sub(c, a); let ap = sub(p, a);
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 { return len(ap); }
    let bp = sub(p, b); let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 { return len(bp); }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 { let v = d1 / (d1 - d3); return len(sub(p, [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]])); }
    let cp = sub(p, c); let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 { return len(cp); }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 { let w = d2 / (d2 - d6); return len(sub(p, [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]])); }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); let bc = sub(c, b);
        return len(sub(p, [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]]));
    }
    let denom = 1.0 / (va + vb + vc); let v = vb * denom; let w = vc * denom;
    len(sub(p, [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]))
}

fn run(label: &str, on: bool, steps: usize) {
    let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::from_int(8), Fix128::from_int(8), RES, RES, Fix128::from_ratio(1, 100));
    cloth.config.self_collision = on;
    cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
    let bump = Fix128::from_ratio(1, 8);
    cloth.positions[4 * RES + 4].y = bump;
    cloth.prev_positions[4 * RES + 4].y = bump;
    let rest = cloth.positions.clone();
    for i in 0..RES * RES { if pinned(i) { cloth.inv_masses[i] = Fix128::ZERO; } }
    let tris = cloth.triangles.clone();
    let ptris: Vec<[usize; 3]> = tris.iter().copied().filter(|t| t.iter().any(|&i| pinned(i))).collect();
    let dt = Fix128::from_ratio(1, 60);
    let center = Fix128::from_int(4);
    let total = Fix128::from_int(steps as i64);
    for s in 0..steps {
        let pre: Vec<V> = cloth.positions.iter().map(|&p| f(p)).collect();
        // min distance from a free vertex to a pinned-touching triangle it is not part of
        let mut gap = f64::INFINITY;
        for v in 0..RES * RES {
            if pinned(v) { continue; }
            for t in &ptris {
                if t.contains(&v) { continue; }
                gap = gap.min(pt_tri(pre[v], pre[t[0]], pre[t[1]], pre[t[2]]));
            }
        }
        let shrink = Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
        let mut mv = 0f64;
        for (i, r) in rest.iter().enumerate() {
            if pinned(i) {
                cloth.positions[i].x = center + (r.x - center) * shrink;
                cloth.positions[i].z = center + (r.z - center) * shrink;
                mv = mv.max(len(sub(f(cloth.positions[i]), pre[i])));
            }
        }
        let yspan = { let ys: Vec<f64> = pre.iter().map(|p| p[1]).collect(); ys.iter().cloned().fold(f64::MIN, f64::max) - ys.iter().cloned().fold(f64::MAX, f64::min) };
        cloth.step(dt);
        println!("{label} f{s:3}: shrink {:.3} square {:.2} m | pin move {mv:.4} | min free-to-pinned-tri gap {gap:.4} | gap/move {:.2} | cloth y span {yspan:.3}", shrink.to_f64(), 8.0 * shrink.to_f64(), if mv > 0.0 { gap / mv } else { f64::INFINITY });
    }
}

#[test]
#[ignore = "diagnostic print"]
fn diag_pin_gap() {
    for n in [20usize, 40, 100] {
        run(&format!("N{n} on"), true, n);
        run(&format!("N{n} off"), false, n);
    }
}

fn strict(p0: Vec3Fix, p1: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> bool {
    let dir = p1 - p0; let e1 = b - a; let e2 = c - a; let h = dir.cross(e2);
    let mut det = e1.dot(h); if det.is_zero() { return false; }
    let s = p0 - a; let q = s.cross(e1);
    let (mut u, mut v, mut t) = (s.dot(h), dir.dot(q), e2.dot(q));
    if det < Fix128::ZERO { det = Fix128::ZERO - det; u = Fix128::ZERO - u; v = Fix128::ZERO - v; t = Fix128::ZERO - t; }
    u > Fix128::ZERO && v > Fix128::ZERO && u + v < det && t > Fix128::ZERO && t < det
}
fn tri_cross(a: [Vec3Fix; 3], b: [Vec3Fix; 3]) -> bool {
    (0..3).any(|i| strict(a[i], a[(i + 1) % 3], b[0], b[1], b[2])) || (0..3).any(|i| strict(b[i], b[(i + 1) % 3], a[0], a[1], a[2]))
}

/// per write: free triangles crossed by the swept surfaces of edges with a pinned vertex,
/// and free vertices within the pins' move of the boundary square, inward
fn sweep(label: &str, on: bool, steps: usize) {
    let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::from_int(8), Fix128::from_int(8), RES, RES, Fix128::from_ratio(1, 100));
    cloth.config.self_collision = on;
    cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
    let bump = Fix128::from_ratio(1, 8);
    cloth.positions[4 * RES + 4].y = bump;
    cloth.prev_positions[4 * RES + 4].y = bump;
    let rest = cloth.positions.clone();
    for i in 0..RES * RES { if pinned(i) { cloth.inv_masses[i] = Fix128::ZERO; } }
    let tris = cloth.triangles.clone();
    let mut es = std::collections::BTreeSet::new();
    for t in &tris { for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] { es.insert((a.min(b), a.max(b))); } }
    let pedges: Vec<(usize, usize)> = es.into_iter().filter(|&(a, b)| pinned(a) || pinned(b)).collect();
    let free_tris: Vec<[usize; 3]> = tris.iter().copied().filter(|t| t.iter().all(|&i| !pinned(i))).collect();
    let dt = Fix128::from_ratio(1, 60);
    let center = Fix128::from_int(4);
    let total = Fix128::from_int(steps as i64);
    for s in 0..steps {
        let pre = cloth.positions.clone();
        let shrink = Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
        for (i, r) in rest.iter().enumerate() {
            if pinned(i) {
                cloth.positions[i].x = center + (r.x - center) * shrink;
                cloth.positions[i].z = center + (r.z - center) * shrink;
            }
        }
        let post = cloth.positions.clone();
        let mut crossed = std::collections::BTreeSet::new();
        for &(a, b) in &pedges {
            let mut swept: Vec<[Vec3Fix; 3]> = Vec::new();
            if pinned(a) && pinned(b) {
                swept.push([pre[a], pre[b], post[b]]);
                swept.push([pre[a], post[b], post[a]]);
            } else {
                let (p, q) = if pinned(a) { (a, b) } else { (b, a) };
                swept.push([pre[q], pre[p], post[p]]);
            }
            for (k, t) in free_tris.iter().enumerate() {
                if t.contains(&a) || t.contains(&b) { continue; }
                let ft = [pre[t[0]], pre[t[1]], pre[t[2]]];
                if swept.iter().any(|sw| tri_cross(*sw, ft)) { crossed.insert(k); }
            }
        }
        // inward distance of free vertices to the boundary square after the write (half side h)
        let half = (Fix128::from_int(4) * shrink).to_f64();
        let mv = (Fix128::from_ratio(7, 8) * Fix128::from_int(4) / total).to_f64();
        let (mut band, mut outside) = (0, 0);
        for v in 0..RES * RES {
            if pinned(v) { continue; }
            let p = f(pre[v]);
            let d = half - (p[0] - 4.0).abs().max((p[2] - 4.0).abs());
            if d < 0.0 { outside += 1 } else if d < mv { band += 1 }
        }
        cloth.step(dt);
        if !crossed.is_empty() || band + outside > 0 {
            println!("{label} f{s:3}: free tris crossed by pinned-edge sweeps {} | free verts outside new square {outside}, inside within one move {band}", crossed.len());
        }
    }
}

#[test]
#[ignore = "diagnostic print"]
fn diag_pin_sweep() {
    for n in [20usize, 40] {
        sweep(&format!("N{n} on"), true, n);
        sweep(&format!("N{n} off"), false, n);
    }
}
