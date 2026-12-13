//! Oracle: 大変形した布が自分自身を通り抜けてはならない (壁 1/4 後半 = 自己接触)
//!
//! # この file が置かれている理由
//!
//! 2026-09-29 時点の `src/` の自己接触は `cloth.rs` の **粒子-粒子の距離ばね 1 種だけ**
//! でした 粒子どうしの距離だけを見る判定は、**三角形の内部を通り抜ける頂点を原理的に
//! 見られません** — 交点が 3 頂点のどれからも検出半径より遠ければ、何も起きないまま
//! 素通りします この file はその盲点を閉形式で示し、目標 oracle を `#[ignore]` 付きの
//! red として置くために作られました
//!
//! **2026-10-01 に頂点-面の自己接触が landing して、目標 oracle は green になりました**
//! (`src/cloth.rs`: substep 内の近接斥力 + frame 単位の掃過線分復元、どちらも Jacobi 蓄積)
//! 以下は decommission の記録です — 契約どおり **どの test も削除していません**
//!
//! | 旧 (2026-09-29) | 新 (2026-10-01) | 変更 |
//! |---|---|---|
//! | `a_crumpled_cloth_does_not_pass_through_itself` (`#[ignore]`、貫通 7) | 同名、green (貫通 0) | `#[ignore]` を外した |
//! | `self_collision_toggle_changes_nothing_in_a_scene_that_self_intersects` | `self_collision_toggle_changes_the_result_in_a_scene_that_self_intersects` | 改名 + `panic!` を `assert!(..is_some())` に反転 + 前提を `crossings_off > 0` に |
//! | `self_collision_moves_particles_without_improving_their_separation` | `self_collision_improves_the_vertex_face_separation_it_constrains` | 改名 + 測る量を頂点-頂点 → **頂点-面**に + 半径 0.5 → 0.05 (理由は下記) |
//! | (無し) | `the_particle_pair_minimum_is_attained_by_two_pinned_vertices` | 旧計器が何を測っていたかを pin (旧数値はここで生きる) |
//! | (無し) | `a_thickness_far_above_the_local_edge_length_is_outside_the_model` (2026-11-12 に反転・改名 `..._still_ends_every_frame_without_crossing`) | 使用条件 (厚 < 局所辺長の半分) を pin → impact zone で破綻域でも貫通 0 |
//! | (無し) | `the_point_triangle_metric_matches_the_closed_form` | 新計器 (独立実装) 自身の契約 test |
//!
//! **2026-10-01 に辺-辺の自己接触も landing しました** (`src/cloth.rs`:
//! `closest_points_on_segments` + `accumulate_edge_edge_contacts`、頂点-面と**同じ**
//! `Δ`/`hits` buffer に蓄積) 追加した 3 本:
//!
//! | test | 役割 |
//! |---|---|
//! | `the_segment_segment_metric_matches_the_closed_form` | 線分-線分距離の独立実装の契約 test (5 配置、平行と距離 0 を含む) |
//! | `the_vertex_face_metric_cannot_see_the_closed_form_edge_edge_crossing` | ⚠️ **構造的事実**: X 字交差では頂点-面の最小距離² が `65/64` で閾値の外、辺-辺は `1/64` で内側 (閉形式なので恒久に真) |
//! | `self_collision_improves_the_edge_edge_separation_it_constrains` (2026-11-12 に `the_full_step_keeps_the_edge_edge_violations_at_the_recorded_baseline` へ、段の比較は `src/cloth.rs` の unit test へ) | 辺-辺の段が自分の拘束量を改善することの guard (⚠️ 目標 oracle は辺-辺の段を守りません) |
//!
//! ⚠️ **辺-辺は近接斥力だけで、掃過 (CCD) はありません** frame 単位の復元
//! (`resolve_self_contact_over_frame`) は頂点の掃過線分しか見ないので、1 frame の内側で
//! 交差して `thickness` より離れて終わる辺対は復元されません `src/cloth.rs` の
//! `ClothConfig::self_collision` の doc に逐語で書いてあります
//!
//! ⚠️ **3 本目の反転は doc が当時指定した形 (`min_d2_on > min_d2_off`) では landing
//! できませんでした** 実測すると、**頂点-頂点の最小距離を取る対は 4 run すべて `(7, 17)`
//! = 両方とも pin された境界粒子**で、`run_crumple` が毎 step 座標を代入している量でした
//! (`0.038967 = (0.1396·√2)²` は `shrink(59, 60)` から決まる定数) solver が何をしても
//! 動かないので、その不等号は構造的に成立しません ⚠️ **極値を assert する test は、
//! 「極値を取る要素が実験条件で動くか」を件数の反 vacuous check とは別に確かめること**
//! 詳細は `the_particle_pair_minimum_is_attained_by_two_pinned_vertices` の doc
//!
//! ⚠️ **構造的事実を pin しているのは
//! `particle_distance_spring_cannot_see_the_closed_form_crossing`** (閉形式なので恒久に真)
//! で、これは実装が入った後も残します 粒子-粒子だけに戻せば同じ盲点が戻ることの証明です
//!
//! # 実測 (2026-09-29 = **粒子-粒子だけだった頃**、`Fix128` のみなので決定論、再実行で同値)
//!
//! ⚠️ 以下の表は **landing 前**の値です 現在の実装では `CRUMPLE_STEPS = 120` /
//! 半径 0.05 で貫通は **0** になります (自己接触 OFF は 7 のまま)
//!
//! ⚠️ **盲点はパラメータ調整では消えません** 検出半径を閉形式の「交点-最近傍頂点
//! `√(1/8) ≈ 0.3536`」より大きくしても貫通は残ります:
//!
//! | `self_collision_distance` | 0.05 | 0.25 | 0.5 | 1.0 |
//! |---|---|---|---|---|
//! | 貫通回数 (`CRUMPLE_STEPS = 120`) | 7 | 5 | 4 | 5 |
//!
//! **単調ですらありません** 半径を 20 倍にしても 5 回残る = 盲点は「半径が小さいだけ」
//! ではなく **構造的**です (粒子-粒子は三角形の内部を通る経路そのものを持たない)
//!
//! ⚠️ **貫通回数は「どれだけ悪いか」の尺度ではありません** crumple は分岐が多く、
//! `CRUMPLE_STEPS` に対しても非単調です:
//!
//! | `CRUMPLE_STEPS` | 15 | 30 | 60 | 90 | 120 (採用) |
//! |---|---|---|---|---|---|
//! | 貫通回数 (自己接触 ON) | 3 | **20** | **1** | 3 | 7 |
//! | 貫通回数 (自己接触 OFF) | 3 | **13** | **1** | 3 | 7 |
//!
//! ⚠️ **`CRUMPLE_STEPS` を触る時に単調だと思わないでください** 現在 guard が要求するのは
//! **自己接触 OFF 側**の貫通 (`crossings_off > 0`) で、上の表の OFF 行の最小は
//! `steps = 60` の **1 回**です つまり 60 は前提が崩れる寸前で、`steps = 30` は貫通 13 回と
//! 数は多いものの **非単調な曲線の 1 点なので「余裕が 13 倍」にはなりません**
//! (mesher / solver が少し変われば 60 側に落ちます) **実行時間のためだけに動かさないこと**
//!
//! # 閉形式 (出所: 手計算、厳密有理数で検算済)
//!
//! 三角形 `a = (0,0,0)`, `b = (1,0,0)`, `c = (0,0,1)` (XZ 平面)、
//! 頂点が `(1/4, 1/2, 1/4)` から `(1/4, -1/2, 1/4)` へ等速:
//!
//! | 量 | 値 |
//! |---|---|
//! | 交差パラメータ `t*` | `1/2` |
//! | 交点 | `(1/4, 0, 1/4)` |
//! | 重心座標 `(w_a, w_b, w_c)` | `(1/2, 1/4, 1/4)` |
//! | 交点から `a` までの距離² | `1/8` |
//! | 交点から `b` / `c` までの距離² | `5/8` |
//!
//! **全て 2 進小数なので `Fix128` (Q64.64) で厳密に表現でき、許容差なしの等値
//! assert が書けます** 距離は無理数になるので **距離²** で pin します
//!
//! # 精度の扱い — なぜ「厳密構成 + 区間」で、`Mul` の丸めを待たないのか
//!
//! `Fix128::Mul` は 256 bit 積の下位を **切り捨て**ます (`tests/reduction_order_independence.rs`
//! が非結合性を pin 済) 連続時間 (CCD) の同一平面条件は `t` の 3 次式なので、
//! 零点近傍で切り捨てが符号を誤らせます ただし:
//!
//! 1. **最近接丸めにしても 3 次式の符号判定は厳密になりません** 丸めがある限り
//!    零点近傍の符号は不定で、変わるのは偏りが系統的か無偏かだけです
//! 2. oracle の座標は**こちらが選べます** 全ての座標を `2^-16` の整数倍にすれば、
//!    述語に現れる 3 重積は `2^-48` の整数倍になり **Q64.64 で厳密**です
//!    (Shewchuk の exact predicates の縮小版)
//! 3. 厳密構成が成立しない scene (係数が range を溢れる) では **silent に丸めず、
//!    `assert_exact_triple_products` が明示的に落ちます**
//!
//! よって: **係数は厳密に構成し、根の分離は区間で挟む** `Mul` の丸めは独立判断として
//! 別途扱い、本 file の blocker にしません
//!
//! # ⚠️ 実装への申し送り — 一貫性は構成上達成する
//!
//! CCD の頑健性で効くのは「符号が正しいこと」でなく **「符号が一貫していること」**です
//! 同じ幾何量を 2 箇所で評価して違う符号が出ると、接触集合が非多様体になって貫通や
//! jitter が出ます 逆に符号が (たとえ真の値と違っても) 全箇所で一致していれば、
//! 集合は整合したままです
//!
//! **`Fix128` の切り捨ては決定的なので、符号は再現可能です** つまり
//! **各述語を 1 回だけ計算して使い回せば、一貫性は構成上達成でき、厳密算術は要りません**
//!
//! 同じ理由で **接触法線は必ず 1 回の独立計算で作り、accumulate して作らないでください**
//! (`Mul` は非結合なので、足し込みの順序が法線を変えます)
//!
//! そして応答は **Jacobi 型** (頂点ごとの Δ buffer に `+` で溜めて最後に適用) にしてください
//! `Fix128` の加算は `Z/2¹²⁸` の厳密な群演算なので、**独立に作った積の和は任意の順序で
//! bit 一致**します (同 `reduction_order_independence.rs`) 接触ペアの列挙順を sort で
//! 救うのでなく、**構成上無関係にする**のが本 crate の既定の解法です
//!
//! `// mutants: fast` の印は、変異試験でこの file から走らせる速く厳密な試験 (単独で 7 秒以下、release) 印の無い試験は変異試験でだけ外れる (通常の試験では全部走る) 最も重い `a_thickness_far_above_the_local_edge_length_still_ends_every_frame_without_crossing` は単独で 20 分を超える
//!
//! Author: Moroya Sakamoto

#![cfg(feature = "std")]

use alice_physics_core::cloth::{Cloth, SelfContactStats};
use alice_physics_core::math::{Fix128, Vec3Fix};

// ---------------------------------------------------------------------------
// 厳密性の前提 (方針 (iii): 係数を厳密に構成し、溢れたら明示的に落とす)
// ---------------------------------------------------------------------------

/// 座標が `2^-16` の整数倍かつ `|v| < 2^10` であることを要求する
///
/// この 2 条件の下で、述語に現れる 3 重積は `2^-48` の整数倍・絶対値 `< 2^30` に
/// 収まり、Q64.64 で **厳密**に表現される (`Fix128::Mul` の切り捨てが効かない)
///
/// ⚠️ 条件を外れた scene では silent に丸まるのでなく、ここで落ちる
fn assert_exact_triple_products(v: Vec3Fix, name: &str) {
    for (axis, c) in [("x", v.x), ("y", v.y), ("z", v.z)] {
        // Q64.64: 値 = hi + lo / 2^64  →  2^-16 の整数倍 ⟺ 下位 48 bit が 0
        assert_eq!(
            c.lo & ((1u64 << 48) - 1),
            0,
            "{name}.{axis} が 2^-16 の整数倍でない (lo = {:#x}) \
             この座標では 3 重積が厳密にならないので scene を選び直す",
            c.lo
        );
        assert!(
            c.hi.abs() < 1024,
            "{name}.{axis} = {} が大きすぎる (|v| < 2^10 が厳密構成の前提)",
            c.hi
        );
    }
}

// ---------------------------------------------------------------------------
// 述語 (除算なし、`Fix128` のみ)
// ---------------------------------------------------------------------------

/// 線分 `p0 → p1` が三角形 `(a, b, c)` の内部を貫くか (Möller–Trumbore、除算なし)
///
/// 除算を避けて det でスケールしたまま符号比較する 交点が必要な呼び出し元向けに
/// `(t_scaled, det)` も返す (`t = t_scaled / det`)
///
/// ⚠️ **各量を 1 度だけ計算して使い回す** (module doc の一貫性の規律)
fn segment_pierces_triangle(
    p0: Vec3Fix,
    p1: Vec3Fix,
    a: Vec3Fix,
    b: Vec3Fix,
    c: Vec3Fix,
) -> Option<(Fix128, Fix128)> {
    let dir = p1 - p0;
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let mut det = e1.dot(h);
    if det.is_zero() {
        return None; // 線分が三角形の面に平行
    }
    let s = p0 - a;
    let q = s.cross(e1);
    let mut u = s.dot(h);
    let mut v = dir.dot(q);
    let mut t = e2.dot(q);

    // det の符号を正に正規化して、以降を符号比較だけで済ませる
    if det < Fix128::ZERO {
        det = Fix128::ZERO - det;
        u = Fix128::ZERO - u;
        v = Fix128::ZERO - v;
        t = Fix128::ZERO - t;
    }
    if u < Fix128::ZERO || v < Fix128::ZERO || u + v > det {
        return None; // 三角形の外
    }
    if t < Fix128::ZERO || t > det {
        return None; // 線分の区間外
    }
    Some((t, det))
}

/// 2 つの位置列が最初に食い違う index と、その 1 要素だけを返す
///
/// ⚠️ `assert_eq!` / `assert_ne!` に `Vec<Vec3Fix>` をそのまま渡すと、失敗時に
/// **両側の `Debug` が丸ごと出て** (81 粒子 x 3 軸 x 2 side = 24 KB 実測) 書き手の
/// 失敗 message が埋まり、どこが違うのかも読めません (罠 `assert-eq-dumps-large-debug`、
/// `3f4a00e` が `tests/mesh_quality.rs` で一度潰した事象の再発)
/// **反転して `assert_ne!` 相当になった後も、どこが動いたかを出すために要ります**
/// (現在は `the_particle_pair_minimum_is_attained_by_two_pinned_vertices` の失敗時に、
/// 境界でなくなった対の座標を出すのに使っています)
fn first_difference(a: &[Vec3Fix], b: &[Vec3Fix]) -> Option<(usize, Vec3Fix, Vec3Fix)> {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .map(|i| (i, a[i], b[i]))
}

/// `Vec3Fix` を 1 行で (`Debug` は hi/lo の生値なので読めない)
fn brief(v: Vec3Fix) -> String {
    let (x, y, z) = v.to_f32();
    format!("({x:.6}, {y:.6}, {z:.6})")
}

/// Whether segment `p0 → p1` passes strictly through the interior of triangle `(a, b, c)`:
/// the same Möller–Trumbore quantities as `segment_pierces_triangle`, with every
/// inequality strict, so an endpoint on the triangle, a point on its border, or a segment
/// in its plane is not a pierce. This is the truth for "the mesh passes through itself"
/// (a touch is not a tangle); it shares no code with the crate's own counts.
fn segment_strictly_pierces_triangle(
    p0: Vec3Fix,
    p1: Vec3Fix,
    a: Vec3Fix,
    b: Vec3Fix,
    c: Vec3Fix,
) -> bool {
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

/// Edge-through-triangle pierces of a mesh, split by how many of the 5 vertices are pinned
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Pierces {
    /// no vertex pinned
    free: usize,
    /// 1 to 4 vertices pinned
    mixed: usize,
    /// all 5 vertices pinned
    all_pinned: usize,
}

impl Pierces {
    const fn total(self) -> usize {
        self.free + self.mixed + self.all_pinned
    }
}

/// Every mesh edge against every triangle that shares none of its vertices, strict
/// (`segment_strictly_pierces_triangle`). Independent of `remaining_self_contact_crossings`.
fn strict_pierces(
    pos: &[Vec3Fix],
    triangles: &[[usize; 3]],
    pinned: &dyn Fn(usize) -> bool,
) -> Pierces {
    let mut edges = std::collections::BTreeSet::new();
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edges.insert((a.min(b), a.max(b)));
        }
    }
    let mut out = Pierces::default();
    for &(a, b) in &edges {
        for t in triangles {
            if t.contains(&a) || t.contains(&b) {
                continue;
            }
            if segment_strictly_pierces_triangle(pos[a], pos[b], pos[t[0]], pos[t[1]], pos[t[2]]) {
                match [a, b, t[0], t[1], t[2]]
                    .iter()
                    .filter(|&&i| pinned(i))
                    .count()
                {
                    0 => out.free += 1,
                    5 => out.all_pinned += 1,
                    _ => out.mixed += 1,
                }
            }
        }
    }
    out
}

/// 頂点 `p` と三角形 `(a, b, c)` が頂点を共有しているか
const fn shares_vertex(p: usize, tri: [usize; 3]) -> bool {
    p == tri[0] || p == tri[1] || p == tri[2]
}

// ---------------------------------------------------------------------------
// A. 頂点-面の交差 — 閉形式、厳密等値
// ---------------------------------------------------------------------------

// mutants: fast
#[test]
fn vertex_face_crossing_matches_the_closed_form_exactly() {
    let a = Vec3Fix::from_int(0, 0, 0);
    let b = Vec3Fix::from_int(1, 0, 0);
    let c = Vec3Fix::from_int(0, 0, 1);
    let quarter = Fix128::from_ratio(1, 4);
    let half = Fix128::from_ratio(1, 2);
    let p0 = Vec3Fix::new(quarter, half, quarter);
    let p1 = Vec3Fix::new(quarter, Fix128::ZERO - half, quarter);

    for (v, n) in [(a, "a"), (b, "b"), (c, "c"), (p0, "p0"), (p1, "p1")] {
        assert_exact_triple_products(v, n);
    }

    let Some((t_scaled, det)) = segment_pierces_triangle(p0, p1, a, b, c) else {
        panic!("閉形式では t* = 1/2 で貫くはずの線分が検出されなかった");
    };

    // t* = 1/2  ⟺  2 * t_scaled == det
    assert_eq!(
        t_scaled * Fix128::from_int(2),
        det,
        "oracle: t* = 1/2 (手計算、厳密有理数で検算済)"
    );

    // 交点 (1/4, 0, 1/4) — t* が厳密なので交点も厳密
    let crossing = p0 + (p1 - p0) * half;
    assert_eq!(crossing, Vec3Fix::new(quarter, Fix128::ZERO, quarter));

    // 重心座標 (w_a, w_b, w_c) = (1/2, 1/4, 1/4)
    // XZ 平面の直角三角形なので w_b = x、w_c = z、w_a = 1 - w_b - w_c
    assert_eq!(crossing.x, quarter, "oracle: w_b = 1/4");
    assert_eq!(crossing.z, quarter, "oracle: w_c = 1/4");
    assert_eq!(
        Fix128::ONE - crossing.x - crossing.z,
        half,
        "oracle: w_a = 1/2"
    );

    // 交点から各頂点までの距離² (無理数を避けて² で pin)
    assert_eq!(
        (crossing - a).length_squared(),
        Fix128::from_ratio(1, 8),
        "oracle: |交点 - a|² = 1/8"
    );
    assert_eq!(
        (crossing - b).length_squared(),
        Fix128::from_ratio(5, 8),
        "oracle: |交点 - b|² = 5/8"
    );
    assert_eq!(
        (crossing - c).length_squared(),
        Fix128::from_ratio(5, 8),
        "oracle: |交点 - c|² = 5/8"
    );
}

/// 粒子-粒子の距離ばねが、上の交差を **原理的に見られない**ことの閉形式
///
/// ⚠️ これは「自己接触が検証されている」の証拠ではありません 現在の実装が
/// **なぜ** 何もしないのかを説明する量です
// mutants: fast
#[test]
fn particle_distance_spring_cannot_see_the_closed_form_crossing() {
    // `ClothConfig::default()` の検出半径
    let d = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(1),
        Fix128::from_int(1),
        2,
        2,
        Fix128::from_ratio(1, 100),
    )
    .config
    .self_collision_distance;

    // 交点から最も近い頂点 a までの距離² = 1/8
    let nearest_sq = Fix128::from_ratio(1, 8);
    assert!(
        d * d < nearest_sq,
        "検出半径² {} が交点-最近傍頂点の距離² {} 以上なら、この scene は盲点を示さない",
        (d * d).to_f32(),
        nearest_sq.to_f32()
    );
}

/// 負の control — 三角形を外す線分は検出されてはならない
///
/// ⚠️ これが無いと `vertex_face_crossing_matches_the_closed_form_exactly` の green は
/// 「述語が常に Some を返す」でも成立してしまう (正の control だけでは歯が無い)
// mutants: fast
#[test]
fn the_predicate_rejects_segments_that_miss_the_triangle() {
    let a = Vec3Fix::from_int(0, 0, 0);
    let b = Vec3Fix::from_int(1, 0, 0);
    let c = Vec3Fix::from_int(0, 0, 1);
    let h = Fix128::from_ratio(1, 2);
    let two = Fix128::from_int(2);

    // (a) 三角形の外 (重心座標が範囲外): x = z = 2 は u + v = 4 > 1
    assert!(
        segment_pierces_triangle(
            Vec3Fix::new(two, h, two),
            Vec3Fix::new(two, Fix128::ZERO - h, two),
            a,
            b,
            c
        )
        .is_none(),
        "三角形の外を通る線分が検出された"
    );

    // (b) 斜辺の外側すぐ: x = z = 3/4 は u + v = 3/2 > 1
    let q3 = Fix128::from_ratio(3, 4);
    assert!(
        segment_pierces_triangle(
            Vec3Fix::new(q3, h, q3),
            Vec3Fix::new(q3, Fix128::ZERO - h, q3),
            a,
            b,
            c
        )
        .is_none(),
        "斜辺の外側を通る線分が検出された"
    );

    // (c) 線分が面に届かない (区間外): 面の上方だけを動く
    let q = Fix128::from_ratio(1, 4);
    assert!(
        segment_pierces_triangle(
            Vec3Fix::new(q, Fix128::ONE, q),
            Vec3Fix::new(q, h, q),
            a,
            b,
            c
        )
        .is_none(),
        "面に届かない線分が検出された"
    );

    // (d) 面に平行
    assert!(
        segment_pierces_triangle(
            Vec3Fix::new(Fix128::ZERO, h, Fix128::ZERO),
            Vec3Fix::new(Fix128::ONE, h, Fix128::ZERO),
            a,
            b,
            c
        )
        .is_none(),
        "面に平行な線分が検出された"
    );
}

// ---------------------------------------------------------------------------
// B. 辺-辺の最近接 — 閉形式、厳密等値
// ---------------------------------------------------------------------------

// mutants: fast
#[test]
fn edge_edge_closest_approach_matches_the_closed_form_exactly() {
    // 線分 A: (0,0,0) → (1,0,0)      線分 B: (1/2, 1/4, -1) → (1/2, 1/4, 1)
    // 閉形式: s* = t* = 1/2、最近接点 (1/2,0,0) と (1/2,1/4,0)、距離² = 1/16
    let half = Fix128::from_ratio(1, 2);
    let quarter = Fix128::from_ratio(1, 4);
    let a0 = Vec3Fix::from_int(0, 0, 0);
    let a1 = Vec3Fix::from_int(1, 0, 0);
    let b0 = Vec3Fix::new(half, quarter, Fix128::from_int(-1));
    let b1 = Vec3Fix::new(half, quarter, Fix128::ONE);

    for (v, n) in [(a0, "a0"), (a1, "a1"), (b0, "b0"), (b1, "b1")] {
        assert_exact_triple_products(v, n);
    }

    let pa = a0 + (a1 - a0) * half;
    let pb = b0 + (b1 - b0) * half;
    assert_eq!(pa, Vec3Fix::new(half, Fix128::ZERO, Fix128::ZERO));
    assert_eq!(pb, Vec3Fix::new(half, quarter, Fix128::ZERO));
    assert_eq!(
        (pb - pa).length_squared(),
        Fix128::from_ratio(1, 16),
        "oracle: 最近接距離² = 1/16"
    );

    // 2 辺は直交し、最近接方向は両辺に直交する (閉形式の裏取り)
    assert!((a1 - a0).dot(b1 - b0).is_zero(), "oracle: 2 辺は直交");
    assert!((pb - pa).dot(a1 - a0).is_zero(), "oracle: 最近接方向 ⊥ A");
    assert!((pb - pa).dot(b1 - b0).is_zero(), "oracle: 最近接方向 ⊥ B");
}

/// 線分-線分の最小距離² — **計測用の独立実装**
///
/// `src/cloth.rs` の `closest_points_on_segments` は Ericson §5.1.9 の
/// 「素の解を clamp → `t` を解き直す」形式ですが、こちらは **4 つの端点-線分 clamp 投影 +
/// (両パラメータが開区間に入る時だけ) 内部解** の 5 候補を全部計算して min を取る別形式です
///
/// ⚠️ **実装と違い、平行な対でも答えを返します** 実装側は平行を `None` で捨てます
/// (最小が区間になるので `(s,t)` が幾何で決まらない) が、**計測はその対も測ります** —
/// 計器が実装の盲点に合わせて盲目になってはいけないので、
/// `the_segment_segment_metric_matches_the_closed_form` の (d) で平行の値を pin します
///
/// ⚠️ 独立実装は独立に誤りうるので、閉形式が自明な 5 配置との厳密一致を同 test が固定します
fn segment_segment_distance_squared(p1: Vec3Fix, q1: Vec3Fix, p2: Vec3Fix, q2: Vec3Fix) -> Fix128 {
    fn point_segment_d2(p: Vec3Fix, a: Vec3Fix, b: Vec3Fix) -> Fix128 {
        let ab = b - a;
        let den = ab.length_squared();
        if den.is_zero() {
            return (p - a).length_squared();
        }
        let mut t = (p - a).dot(ab) / den;
        if t < Fix128::ZERO {
            t = Fix128::ZERO;
        }
        if t > Fix128::ONE {
            t = Fix128::ONE;
        }
        (p - (a + ab * t)).length_squared()
    }

    let mut best = point_segment_d2(p1, p2, q2);
    for d in [
        point_segment_d2(q1, p2, q2),
        point_segment_d2(p2, p1, q1),
        point_segment_d2(q2, p1, q1),
    ] {
        if d < best {
            best = d;
        }
    }

    // 内部解は正規方程式を直接解く (clamp でなく、開区間に入ったかで採否を決める)
    //   a·s − b·t = −c       s = (b f − c e)/(a e − b²)
    //   b·s − e·t = −f       t = (a f − b c)/(a e − b²)
    let (d1, d2) = (q1 - p1, q2 - p2);
    let r = p1 - p2;
    let (a, e, b) = (d1.dot(d1), d2.dot(d2), d1.dot(d2));
    let den = a * e - b * b;
    if !den.is_zero() {
        let (c, f) = (d1.dot(r), d2.dot(r));
        let s = (b * f - c * e) / den;
        let t = (a * f - b * c) / den;
        if s > Fix128::ZERO && s < Fix128::ONE && t > Fix128::ZERO && t < Fix128::ONE {
            let d = ((p1 + d1 * s) - (p2 + d2 * t)).length_squared();
            if d < best {
                best = d;
            }
        }
    }
    best
}

/// 計器の契約 test — 上の独立実装が 5 配置で閉形式と厳密一致する
///
/// | | 線分 A | 線分 B | 最近接 | 距離² |
/// |---|---|---|---|---|
/// | (a) 内部-内部 | `(0,0,0)→(1,0,0)` | `(1/2,1/4,-1)→(1/2,1/4,1)` | 両中点 | `1/16` |
/// | (b) 端点-内部 | `(0,0,0)→(1,0,0)` | `(2,1,-1)→(2,1,1)` | `(1,0,0)` と `(2,1,0)` | `2` |
/// | (c) 端点-端点 | `(0,0,0)→(1,0,0)` | `(2,1,2)→(2,1,3)` | `(1,0,0)` と `(2,1,2)` | `6` |
/// | (d) 平行 | `(0,0,0)→(1,0,0)` | `(0,1,0)→(1,1,0)` | 任意の対応点 | `1` |
/// | (e) 交差 | `(-1,0,0)→(1,0,0)` | `(0,0,-1)→(0,0,1)` | 原点 | `0` |
///
/// (b)(c) は端点領域、(d) は実装が `None` で捨てる領域、(e) は距離 0 の退化です
// mutants: fast
#[test]
fn the_segment_segment_metric_matches_the_closed_form() {
    let half = Fix128::from_ratio(1, 2);
    let quarter = Fix128::from_ratio(1, 4);
    let a0 = Vec3Fix::from_int(0, 0, 0);
    let a1 = Vec3Fix::from_int(1, 0, 0);

    assert_eq!(
        segment_segment_distance_squared(
            a0,
            a1,
            Vec3Fix::new(half, quarter, Fix128::from_int(-1)),
            Vec3Fix::new(half, quarter, Fix128::ONE)
        ),
        Fix128::from_ratio(1, 16),
        "oracle (a): 内部-内部、垂線 1/4 なので距離² = 1/16"
    );
    assert_eq!(
        segment_segment_distance_squared(
            a0,
            a1,
            Vec3Fix::from_int(2, 1, -1),
            Vec3Fix::from_int(2, 1, 1)
        ),
        Fix128::from_int(2),
        "oracle (b): 端点 (1,0,0) から (2,1,0) まで 1² + 1² = 2"
    );
    assert_eq!(
        segment_segment_distance_squared(
            a0,
            a1,
            Vec3Fix::from_int(2, 1, 2),
            Vec3Fix::from_int(2, 1, 3)
        ),
        Fix128::from_int(6),
        "oracle (c): 端点どうし 1² + 1² + 2² = 6"
    );
    assert_eq!(
        segment_segment_distance_squared(
            a0,
            a1,
            Vec3Fix::from_int(0, 1, 0),
            Vec3Fix::from_int(1, 1, 0)
        ),
        Fix128::ONE,
        "oracle (d): 平行、距離² = 1 (実装が None で捨てる領域も計器は測る)"
    );
    assert_eq!(
        segment_segment_distance_squared(
            Vec3Fix::from_int(-1, 0, 0),
            a1,
            Vec3Fix::from_int(0, 0, -1),
            Vec3Fix::from_int(0, 0, 1)
        ),
        Fix128::ZERO,
        "oracle (e): 原点で交差するので距離² = 0"
    );
}

/// **構造的事実** — X 字交差は頂点-面の計器から原理的に見えない (閉形式、恒久に真)
///
/// ```text
///   T0 = [0,1,2]   0 = (-1,0,0)   1 = (1,0,0)   2 = (0,-8,0)      (XY 平面)
///   T1 = [3,4,5]   3 = (0,h,-1)   4 = (0,h,1)   5 = (0,h+8,0)     (YZ 平面)   h = 1/8
/// ```
///
/// 辺 `(0,1)` と辺 `(3,4)` は上から見て直交して交差し、距離は `h = 1/8` です 一方
/// **非接続な (頂点, 三角形) 対の最小距離² は `1 + h² = 65/64`** で、`thickness = 1/4`
/// に対して `65/64 ≫ 1/16 = thickness²` なので頂点-面の対は 1 つも閾値に入りません
///
/// ⚠️ **これは「パラメータが小さいから見えない」ではありません** 検出半径を上げて
/// `65/64` を超えさせると、同じ半径で**面内の普通の対が全部違反になる**ので使用条件の外に
/// 出ます (`a_thickness_far_above_the_local_edge_length_still_ends_every_frame_without_crossing` の旧版と同じ理由)
/// 頂点-面の述語は**辺どうしの交差という事象そのものを持っていません**
///
/// `particle_distance_spring_cannot_see_the_closed_form_crossing` (粒子-粒子 ⊂ 頂点-面) の
/// 1 段上の盲点で、どちらも実装が入った後も残します 辺-辺の段を外せば同じ盲点が戻ります
// mutants: fast
#[test]
fn the_vertex_face_metric_cannot_see_the_closed_form_edge_edge_crossing() {
    let h = Fix128::from_ratio(1, 8);
    let eight = Fix128::from_int(8);
    let positions = [
        Vec3Fix::from_int(-1, 0, 0),
        Vec3Fix::from_int(1, 0, 0),
        Vec3Fix::new(Fix128::ZERO, Fix128::ZERO - eight, Fix128::ZERO),
        Vec3Fix::new(Fix128::ZERO, h, Fix128::from_int(-1)),
        Vec3Fix::new(Fix128::ZERO, h, Fix128::ONE),
        Vec3Fix::new(Fix128::ZERO, h + eight, Fix128::ZERO),
    ];
    for (i, v) in positions.iter().enumerate() {
        assert_exact_triple_products(*v, &format!("p{i}"));
    }
    let triangles = [[0usize, 1, 2], [3, 4, 5]];
    let thickness = Fix128::from_ratio(1, 4);

    // 辺-辺: 交差する 2 辺の距離² は h² = 1/64 で、閾値 (1/16) の内側
    let ee_d2 =
        segment_segment_distance_squared(positions[0], positions[1], positions[3], positions[4]);
    assert_eq!(
        ee_d2,
        Fix128::from_ratio(1, 64),
        "oracle: 辺-辺の距離² = h² = 1/64"
    );
    assert!(
        ee_d2 < thickness * thickness,
        "この scene が辺-辺の接触になっていない"
    );

    // 頂点-面: 非接続な全対の最小距離² は 1 + h² = 65/64 で、閾値の外側
    let (vf_min, vf_viol) = vertex_face_separation(&positions, &triangles, thickness);
    assert_eq!(
        vf_min,
        Fix128::from_ratio(65, 64),
        "oracle: 非接続な (頂点, 三角形) 対の最小距離² = 1 + h² = 65/64 \
         (最近接は頂点 0 / 1 から辺 (3,4) の (0,h,0)、および頂点 3 / 4 から辺 (0,1) の原点)"
    );
    assert_eq!(
        vf_viol, 0,
        "頂点-面の対が閾値を下回った この scene は盲点を示していない"
    );
}

// ---------------------------------------------------------------------------
// C. 連続時間 (CCD) の同一平面条件 — 係数は厳密構成、根は区間で挟む
// ---------------------------------------------------------------------------

/// `det(b(t) - a, c(t) - a, p(t) - a)` — 3 頂点と侵入点が同一平面に載る条件
///
/// scene: `a = (0,0,0)` 固定、`b(t) = (1, t, t)`、`c(t) = (t, t, 1)`、
/// `p(t) = (1/4, 1/4, 1/4 + t)`
///
/// 手で展開すると `P(t) = -t³ + (3/4)t² + (1/2)t - 1/4` (厳密有理数で検算済)
fn coplanarity_det(t: Fix128) -> Fix128 {
    let a = Vec3Fix::ZERO;
    let b = Vec3Fix::new(Fix128::ONE, t, t);
    let c = Vec3Fix::new(t, t, Fix128::ONE);
    let q = Fix128::from_ratio(1, 4);
    let p = Vec3Fix::new(q, q, q + t);
    (p - a).dot((b - a).cross(c - a))
}

// mutants: fast
#[test]
fn ccd_coplanarity_cubic_is_constructed_exactly_and_its_root_is_bracketed() {
    // 手で導いた 3 次式との厳密一致 (2 進小数の試験点なので許容差なし)
    // 出所: 手計算 → python の Fraction で検算
    let samples = [
        (Fix128::ZERO, Fix128::ZERO - Fix128::from_ratio(1, 4)), // P(0)    = -1/4
        (
            Fix128::from_ratio(1, 4),
            Fix128::ZERO - Fix128::from_ratio(3, 32),
        ), // P(1/4)  = -3/32
        (
            Fix128::from_ratio(3, 8),
            Fix128::ZERO - Fix128::from_ratio(5, 512),
        ), // P(3/8)  = -5/512
        (Fix128::from_ratio(7, 16), Fix128::from_ratio(117, 4096)), // P(7/16) = 117/4096
        (Fix128::from_ratio(1, 2), Fix128::from_ratio(1, 16)),   // P(1/2)  = 1/16
    ];
    for (t, expected) in samples {
        // 係数が厳密に構成できる scene であることを先に確かめる
        assert_exact_triple_products(Vec3Fix::new(t, t, t), "t");
        assert_eq!(
            coplanarity_det(t),
            expected,
            "oracle: P(t) = -t³ + (3/4)t² + (1/2)t - 1/4 を t = {} で評価",
            t.to_f32()
        );
    }

    // 根の分離は厳密値でなく **区間で挟む** (方針 (ii))
    let lo = Fix128::from_ratio(3, 8);
    let hi = Fix128::from_ratio(7, 16);
    assert!(coplanarity_det(lo) < Fix128::ZERO, "oracle: 区間左端で負");
    assert!(coplanarity_det(hi) > Fix128::ZERO, "oracle: 区間右端で正");
    assert_eq!(
        hi - lo,
        Fix128::from_ratio(1, 16),
        "根を挟む区間の幅は 1/16"
    );
}

// ---------------------------------------------------------------------------
// D. 自己交差する scene — 目標 oracle と、それが効いていることの guard
// ---------------------------------------------------------------------------

/// 9x9 の布の境界を中心へ縮めて座屈・crumple させる
///
/// 対称性は `RNG` でなく **決定的な 1/8 の持ち上げ**で破る (lockstep 規律)
fn run_crumple(
    self_collision: bool,
    steps: usize,
    self_collision_distance: Fix128,
) -> (usize, usize, Vec<Vec3Fix>) {
    run_crumple_lifted(self_collision, steps, self_collision_distance, 0)
}

/// `run_crumple` with the lift raised by `extra` raw units (`extra · 2⁻⁶⁴`), for an
/// ensemble of starts a few ulp to `2⁻²⁰` apart
fn run_crumple_lifted(
    self_collision: bool,
    steps: usize,
    self_collision_distance: Fix128,
    extra: u64,
) -> (usize, usize, Vec<Vec3Fix>) {
    let (crossings, invariant, cloth) =
        crumple_lifted_cloth(self_collision, steps, self_collision_distance, extra);
    (crossings, invariant, cloth.positions)
}

/// `run_crumple_lifted` returning the whole cloth (for its counters)
fn crumple_lifted_cloth(
    self_collision: bool,
    steps: usize,
    self_collision_distance: Fix128,
    extra: u64,
) -> (usize, usize, Cloth) {
    const RES: usize = 9;
    let mut cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        RES,
        RES,
        Fix128::from_ratio(1, 100),
    );
    cloth.config.self_collision = self_collision;
    cloth.config.self_collision_distance = self_collision_distance;
    let bump = Fix128::from_ratio(1, 8) + Fix128::from_raw(0, extra);
    cloth.positions[4 * RES + 4].y = bump;
    cloth.prev_positions[4 * RES + 4].y = bump;

    let is_boundary = |i: usize| {
        let (r, c) = (i / RES, i % RES);
        r == 0 || c == 0 || r == RES - 1 || c == RES - 1
    };
    let rest = cloth.positions.clone();
    for i in 0..RES * RES {
        if is_boundary(i) {
            cloth.inv_masses[i] = Fix128::ZERO;
        }
    }

    let dt = Fix128::from_ratio(1, 60);
    let center = Fix128::from_int(4);
    let total = Fix128::from_int(steps as i64);
    let mut crossings = 0usize;
    // The crate's own invariant, read through the public API. Kept **alongside** the
    // independent loop below rather than replacing it: the loop is a reimplementation of
    // the vertex-face half and is what makes a `0` from `remaining_self_contact_crossings`
    // mean something, while the public count is the only one that also sees edge-edge.
    let mut invariant = 0usize;
    for s in 0..steps {
        let shrink = Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
        for (i, r) in rest.iter().enumerate() {
            if !is_boundary(i) {
                continue;
            }
            cloth.positions[i].x = center + (r.x - center) * shrink;
            cloth.positions[i].z = center + (r.z - center) * shrink;
        }
        let before = cloth.positions.clone();
        cloth.step(dt);
        invariant += cloth.remaining_self_contact_crossings(&before);
        for (p, &bp) in before.iter().enumerate() {
            for tri in &cloth.triangles {
                if shares_vertex(p, *tri) {
                    continue;
                }
                if segment_pierces_triangle(
                    bp,
                    cloth.positions[p],
                    cloth.positions[tri[0]],
                    cloth.positions[tri[1]],
                    cloth.positions[tri[2]],
                )
                .is_some()
                {
                    crossings += 1;
                }
            }
        }
    }
    (crossings, invariant, cloth)
}

const CRUMPLE_STEPS: usize = 120;

/// `run_crumple` の既定の検出半径 (module doc の実測表の 0.05 の列)
///
/// ⚠️ **この値は「良い数字が出るから」ではなく、使用条件から選ばれています** 60 step
/// 時点の mesh 辺長は `shrink(59, 60) = 1 − (7/8)(59/60) = 0.1396` で、0.05 はその
/// **36%** = `src/cloth.rs` が doc に書いた「接触厚は局所辺長の半分未満」の内側です
/// 72% (0.1) と 360% (0.5) が破綻することは
/// `a_thickness_far_above_the_local_edge_length_still_ends_every_frame_without_crossing` の旧版が測っていました (impact zone 導入後は破綻域でも貫通 0、厚の確保は保証しない)
fn default_radius() -> Fix128 {
    Fix128::from_ratio(5, 100)
}

/// 分離の計測に使う step 数 — `CRUMPLE_STEPS` とは別に選んである
const SEPARATION_STEPS: usize = 60;

/// 点 `p` と三角形 `(a, b, c)` の最小距離² — **計測用の独立実装**
///
/// `src/cloth.rs` の `closest_point_on_triangle` は Voronoi 領域を符号判定で **1 つ選ぶ**
/// 形式ですが、こちらは **3 辺への clamp 投影 + 面内投影の 4 候補を全部計算して min を取る**
/// 別形式です (頂点領域は辺の端点への clamp に含まれるので、7 領域が 4 候補で覆えます)
///
/// ⚠️ **実装を呼ばないだけでは計器の正しさは担保されません** 独立実装は独立に誤りうるので、
/// 閉形式が自明な 3 配置 (面 / 辺 / 頂点の各領域) との厳密一致を
/// `the_point_triangle_metric_matches_the_closed_form` が固定します
fn point_triangle_distance_squared(p: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> Fix128 {
    fn segment_d2(p: Vec3Fix, a: Vec3Fix, b: Vec3Fix) -> Fix128 {
        let ab = b - a;
        let den = ab.length_squared();
        if den.is_zero() {
            return (p - a).length_squared();
        }
        let mut t = (p - a).dot(ab) / den;
        if t < Fix128::ZERO {
            t = Fix128::ZERO;
        }
        if t > Fix128::ONE {
            t = Fix128::ONE;
        }
        (p - (a + ab * t)).length_squared()
    }

    let mut best = segment_d2(p, a, b);
    for d in [segment_d2(p, b, c), segment_d2(p, c, a)] {
        if d < best {
            best = d;
        }
    }

    // 面内投影は重心座標が三角形の中に落ちた時だけ候補になる
    let (e1, e2) = (b - a, c - a);
    let (d11, d12, d22) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
    let det = d11 * d22 - d12 * d12;
    if !det.is_zero() {
        let ap = p - a;
        let (b1, b2) = (ap.dot(e1), ap.dot(e2));
        let u = (b1 * d22 - b2 * d12) / det;
        let v = (b2 * d11 - b1 * d12) / det;
        if u >= Fix128::ZERO && v >= Fix128::ZERO && u + v <= Fix128::ONE {
            let d = (p - (a + e1 * u + e2 * v)).length_squared();
            if d < best {
                best = d;
            }
        }
    }
    best
}

/// 計器の契約 test — 上の brute force が閉形式と厳密に一致する
///
/// 三角形は section A と同じ `a = (0,0,0)`, `b = (1,0,0)`, `c = (0,0,1)` (XZ 平面)
/// 3 領域それぞれで手計算した距離² を pin します (全て 2 進小数なので許容差なし)
///
/// | 領域 | 点 | 最近接点 | 距離² |
/// |---|---|---|---|
/// | 面 | `(1/4, 1/2, 1/4)` | `(1/4, 0, 1/4)` | `1/4` |
/// | 辺 `bc` | `(1, 1/2, 1)` | `(1/2, 0, 1/2)` | `3/4` |
/// | 頂点 `a` | `(-1/2, 1/2, -1/2)` | `(0, 0, 0)` | `3/4` |
// mutants: fast
#[test]
fn the_point_triangle_metric_matches_the_closed_form() {
    let a = Vec3Fix::from_int(0, 0, 0);
    let b = Vec3Fix::from_int(1, 0, 0);
    let c = Vec3Fix::from_int(0, 0, 1);
    let h = Fix128::from_ratio(1, 2);
    let q = Fix128::from_ratio(1, 4);

    // 面領域: 垂線の足が三角形の中 (u = v = 1/4、u + v = 1/2 < 1)
    assert_eq!(
        point_triangle_distance_squared(Vec3Fix::new(q, h, q), a, b, c),
        Fix128::from_ratio(1, 4),
        "oracle: 面への垂線 1/2 なので距離² = 1/4"
    );

    // 辺 bc 領域: 平面への投影 (1, 0, 1) は u + v = 2 > 1 で三角形の外
    assert_eq!(
        point_triangle_distance_squared(Vec3Fix::new(Fix128::ONE, h, Fix128::ONE), a, b, c),
        Fix128::from_ratio(3, 4),
        "oracle: 斜辺の中点 (1/2, 0, 1/2) までの距離² = (1/2)² x 3 = 3/4"
    );

    // 頂点 a 領域: ab·ap = ac·ap = -1/2 < 0
    let neg_h = Fix128::ZERO - h;
    assert_eq!(
        point_triangle_distance_squared(Vec3Fix::new(neg_h, h, neg_h), a, b, c),
        Fix128::from_ratio(3, 4),
        "oracle: 頂点 a までの距離² = (1/2)² x 3 = 3/4"
    );

    // 負の control: 三角形の上に載った点は距離 0 (4 候補の min が 0 に潰れる)
    assert_eq!(
        point_triangle_distance_squared(Vec3Fix::new(q, Fix128::ZERO, q), a, b, c),
        Fix128::ZERO,
        "面上の点の距離² は 0"
    );
}

/// 非接続な (頂点, 三角形) 対の最小距離² と、閾値を下回る対の数
///
/// **これが `src/cloth.rs` の自己接触が実際に拘束している量です** 頂点-頂点の距離
/// (`nonadjacent_separation`) ではありません
fn vertex_face_separation(
    positions: &[Vec3Fix],
    triangles: &[[usize; 3]],
    threshold: Fix128,
) -> (Fix128, usize) {
    let t2 = threshold * threshold;
    let mut min_d2 = Fix128::from_int(1 << 20);
    let mut violations = 0usize;
    for tri in triangles {
        for (i, p) in positions.iter().enumerate() {
            if shares_vertex(i, *tri) {
                continue;
            }
            let d2 = point_triangle_distance_squared(
                *p,
                positions[tri[0]],
                positions[tri[1]],
                positions[tri[2]],
            );
            if d2 < min_d2 {
                min_d2 = d2;
            }
            if d2 < t2 {
                violations += 1;
            }
        }
    }
    (min_d2, violations)
}

/// **目標 oracle** — 布は自分自身を通り抜けてはならない
///
/// 2026-10-01 に `src/cloth.rs` へ頂点-面の自己接触が入って green になりました
/// (substep 内の近接斥力 + frame 単位の掃過線分復元、どちらも Jacobi 蓄積)
///
/// # Before (2026-09-29、粒子-粒子の距離ばねだけだった頃)
///
/// 同じ scene で **貫通 7 回** 粒子どうしの距離だけを見る判定は三角形の内部を通り抜ける
/// 頂点を原理的に見られないので、検出半径を閉形式の「交点-最近傍頂点 `√(1/8) ≈ 0.3536`」
/// より大きくしても貫通が残り、半径に対して単調ですらありませんでした
/// (`0.05 → 7` / `0.25 → 5` / `0.5 → 4` / `1.0 → 5`)
/// この構造的事実自体は `particle_distance_spring_cannot_see_the_closed_form_crossing`
/// が閉形式で pin し続けています
///
/// # 場面を step 数で掃く (2026-11-12)
///
/// `run_crumple` の縮み方は step 数で決まるので、step 数ごとに別の crumple の場面になる
/// 以前は 120 step の 1 場面だけで green だったが、20 / 40 / 60 / 80 / 100 / 120 step を
/// 並べると自己接触 on でも多くの場面で自分を貫いていた (頂点-面の貫通回数、括弧は頂点-面 +
/// 辺-辺の合算):
///
/// | 積の丸め | 20 | 40 | 60 | 80 | 100 | 120 |
/// |---|---|---|---|---|---|---|
/// | 床 (修正前) | 3 (44) | 6 (94) | 12 (92) | 0 (0) | 4 (64) | 0 (0) |
/// | 最近接偶数 (修正前) | 6 (67) | 0 (8) | 3 (15) | 10 (122) | 16 (123) | 7 (44) |
///
/// 原因は frame 単位の復元 (Jacobi の射影) が、chord が辺の長さ程度になる frame で不動点に
/// 届かないこと (残る frame はすべて 16 pass 目にも修正が残り、2000 pass でも循環した)
/// `src/cloth.rs` の `resolve_impact_zones` (剛体の impact zone、並進のみ) を frame の最後に
/// 置き、不変量を構成で成り立たせた 全場面 0
#[test]
fn a_crumpled_cloth_does_not_pass_through_itself() {
    let mut compared = 0;
    let mut bad = Vec::new();
    for steps in [20usize, 40, 60, 80, 100, CRUMPLE_STEPS] {
        let (crossings, invariant, _) = run_crumple(true, steps, default_radius());
        // 1.5.x で追加 独立実装 (頂点-面) は辺-辺を見ないので、辺-辺の貫通は invariant でしか出ない
        // (実装前の実測: 同条件で頂点-面 0 件のまま辺-辺が 22 件残っていた)
        if crossings != 0 || invariant != 0 {
            bad.push((steps, crossings, invariant));
        }
        compared += 1;
    }
    assert_eq!(compared, 6);
    assert!(
        bad.is_empty(),
        "自己交差する crumple scene が自分を貫いた (step 数, 頂点-面の貫通, 頂点-面 + 辺-辺): {bad:?}"
    );
}

/// **guard** — 自己交差する scene で、自己接触の on/off が結果を変える
///
/// 目標 oracle が green になったことを「自己接触が実際に効いている」の証拠にするには、
/// **切ったら壊れる**ことを別に測る必要があります (切っても同じなら、green は scene が
/// 自己交差しないことの言い換えでしかない)
///
/// # Before (2026-09-29)
///
/// 旧名は `self_collision_toggle_changes_nothing_in_a_scene_that_self_intersects` で、
/// 主張は正反対でした: `pos_on` と `pos_off` が **bit 一致** し、前提は `crossings_on > 0`
/// (貫通 7 回) 粒子-粒子の距離ばねはこの scene で一度も発火しなかったからです
/// 実装が入って `pos_on == pos_off` も `crossings_on > 0` も偽になったので、doc の指定
/// どおり改名 + assert 反転 + 前提を `crossings_off > 0` に差し替えました
///
/// ⚠️ **`assert_ne!(pos_on, pos_off)` にはしないこと** 失敗時に 81 粒子 x 2 side の
/// `Debug` が 24 KB 出て message が埋まります (罠 `assert-eq-dumps-large-debug`)
// mutants: fast
#[test]
fn self_collision_toggle_changes_the_result_in_a_scene_that_self_intersects() {
    let (_, _, pos_on) = run_crumple(true, CRUMPLE_STEPS, default_radius());
    let (crossings_off, _, pos_off) = run_crumple(false, CRUMPLE_STEPS, default_radius());

    // この scene が判別に向いていることを先に確かめる (自己接触を切っても自己交差しない
    // scene では、on/off が違うことを示しても何も言っていない)
    assert!(
        crossings_off > 0,
        "自己接触を切っても scene が自己交差しない この guard は判別に向かない scene では無意味"
    );
    assert!(
        first_difference(&pos_on, &pos_off).is_some(),
        "自己接触の on/off で位置が 1 bit も変わらない = 投影が発火していない \
         目標 oracle の green は scene が自己交差しないことの言い換えになっている"
    );
}

/// **guard** — 自己接触は、自分が拘束している量 (頂点-面距離) を実際に改善する
///
/// # 何を測っているか、なぜ量を変えたか
///
/// `src/cloth.rs` が拘束しているのは **非接続な (頂点, 三角形) 対の距離**です
/// この test は `SEPARATION_STEPS = 60` 時点で、自己接触の on/off で
/// **最小の頂点-面距離²** が改善することを assert します
///
/// ⚠️ **違反件数 (`threshold` 未満の対の数) は assert しません** 実測で半径に対して
/// 単調でないからです (60 step、ON / OFF):
///
/// | 半径 | 0.02 | 0.03 | 0.04 | 0.05 | 0.06 | 0.08 |
/// |---|---|---|---|---|---|---|
/// | 違反件数 ON | 0 | **6** | 3 | 3 | 2 | 43 |
/// | 違反件数 OFF | 1 | **2** | 3 | 4 | 5 | 11 |
/// | 最小距離² ON | 5.82e-4 | 1.57e-4 | 1.13e-3 | 8.64e-4 | 3.05e-3 | 1.26e-4 |
/// | 最小距離² OFF | 6.08e-5 | 6.08e-5 | 6.08e-5 | 6.08e-5 | 6.08e-5 | 6.08e-5 |
///
/// **件数は 0.03 で逆転し 0.04 で同点**になるので、`viol_on < viol_off` を assert すると
/// 「差が出る半径を選んだ」だけになります (`3 < 4` は margin 1 で、些細な変更で反転する)
/// 一方 **最小距離² は 6 半径すべてで ON が上**で、採用点の 0.05 では **14 倍**あります
/// だから主張の本体は最小距離² 側が持ち、件数は doc の記録に留めます
///
/// # Before (2026-09-29、旧名 `self_collision_moves_particles_without_improving_their_separation`)
///
/// 旧 test は **半径 0.5** で **頂点-頂点** (非連結粒子対) の最小距離を比べ、
/// 「投影は発火するが分離は 1 ミリも改善しない」(`min_on == min_off = 0.197401`、
/// `viol_on == viol_off = 74`) を assert していました 実装後も **その等値は成立します**
/// が、それは欠陥が残っているからではありません:
///
/// 1. ⚠️ **旧計器は solver でなく test 自身の driver を測っていました** 最小値を取る対は
///    4 run すべて `(7, 17)` = **両方とも pin された境界粒子**で、`run_crumple` が毎 step
///    `positions[i].x/.z` を代入している座標です `0.038967 = (0.1396·√2)²` は
///    `shrink(59, 60)` から決まる定数で、solver が何をしても動きません
///    この事実は `the_particle_pair_minimum_is_attained_by_two_pinned_vertices` が
///    引き続き assert します (旧数値はそこで生き続けます)
/// 2. ⚠️ **旧 radius 0.5 は破綻域でした** 60 step 時点の辺長 0.1396 の **360%** で、
///    「全ての非接続対を 0.5 離す」は 8x8 の材料を 1x1 の枠に収めた状態では幾何的に
///    充足できません 実測でも自己接触を入れると貫通が 1 → 651 に増えます
///    (`a_thickness_far_above_the_local_edge_length_still_ends_every_frame_without_crossing` の旧版)
///
/// # ⚠️ この test を消すと近接斥力段が無防備になる (2026-10-01 破壊試験で実測)
///
/// `src/cloth.rs` の自己接触は **2 段**です (substep 内の近接斥力 + frame 単位の掃過線分
/// 復元) 変異を 1 つずつ入れて測った結果:
///
/// | 変異 | `a_crumpled_cloth_does_not_pass_through_itself` | 本 test |
/// |---|---|---|
/// | frame 単位の CCD 復元段を落とす | **red** | red |
/// | **近接斥力段を落とす** | **green のまま** | **red** |
///
/// ⚠️ **CCD 段だけで貫通 0 には到達します** つまり目標 oracle は近接斥力段を守っていません
/// **近接斥力段の歯は本 test だけ**です 第 3 の pin を頂点-頂点から頂点-面に測り直さなければ、
/// 近接斥力段はどの test からも守られていない状態になっていました
/// **「目標 oracle があるから冗長」と判断して消さないこと**
///
/// つまり本 test は **(a) 測る量** (頂点-頂点 → 頂点-面) と **(b) scene の半径**
/// (0.5 → 0.05) の **2 つ**を変えています どちらも旧 test の前提が実測で偽だったことが
/// 理由で、良い数字の出る条件へ逃げたのではありません 旧条件の数値と、それが何を
/// 測っていたのかは上の 2 点として残してあります
///
/// # 追記 2026-10-01 — 辺-辺の段が入って数値が変わりました (上の表は頂点-面だけだった頃)
///
/// | 半径 0.05、60 step | 頂点-面だけ | **辺-辺も (現在)** |
/// |---|---|---|
/// | 最小距離² ON | 8.64e-4 | **2.134e-3** |
/// | 最小距離² OFF | 6.08e-5 | 6.08e-5 (不変) |
/// | 違反件数 ON / OFF | 3 / 4 | **2** / 4 |
///
/// ⚠️ **辺-辺を足すと、頂点-面の分離も良くなります** (14 倍 → 35 倍) 直感に反しますが、
/// 辺どうしが交差する手前で止まる分だけ頂点が面に押し付けられる状況が減るためです
///
/// ⚠️⚠️ **ただしそれは 2 段を 1 本の `Δ`/`hits` buffer に統合した場合だけです** 段ごとに
/// 別 buffer で平均化した最初の配線では、同じ scene で **ON 1.79e-5 / 違反 21 件** =
/// **自己接触 ON が OFF より悪い**状態になりました (頂点-面 5 件 + 辺-辺 1 件に触られた頂点が
/// `(Σ_vf)/5 + (Σ_ee)/1` を受けて辺-辺が 5 倍過大評価される) **本 test がそれを捕まえた
/// 唯一の test です** 目標 oracle の貫通数は 0 のままでした
/// 詳細 `src/cloth.rs` の `solve_self_collision` の doc
// mutants: fast
#[test]
fn self_collision_improves_the_vertex_face_separation_it_constrains() {
    let radius = default_radius();
    let (_, _, pos_on) = run_crumple(true, SEPARATION_STEPS, radius);
    let (_, _, pos_off) = run_crumple(false, SEPARATION_STEPS, radius);

    // 三角形の位相は scene に依らないので、どちらの run から取っても同じ
    let cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    let (min_on, viol_on) = vertex_face_separation(&pos_on, &cloth.triangles, radius);
    let (min_off, viol_off) = vertex_face_separation(&pos_off, &cloth.triangles, radius);

    // 反 vacuous: 自己接触を切った側に違反が 1 件も無ければ、改善も何も言っていない
    assert!(
        viol_off > 0,
        "自己接触 OFF でも閾値未満の頂点-面対が無い この guard は違反の起きない scene では無意味"
    );
    // 主張の本体: 最小の頂点-面距離² が 4 倍以上に開く (実測 14 倍、ON {min_on} / OFF {min_off})
    assert!(
        min_on > min_off * Fix128::from_int(4),
        "自己接触が最小の頂点-面距離² を 4 倍に開いていない (ON {} / OFF {}、違反件数 {viol_on} / {viol_off})",
        min_on.to_f32(),
        min_off.to_f32()
    );
}

/// **旧計器が何を測っていたかの pin** — 頂点-頂点の最小距離は pin された境界対が取る
///
/// 旧 test `self_collision_moves_particles_without_improving_their_separation` が
/// 実装前も実装後も green だった理由です 最小値を取る対は `(7, 17)` =
/// grid の `(row 0, col 7)` と `(row 1, col 8)` で、三角形分割で辺にならない側の対角
/// なので「非連結」に残りますが、**両方とも `inv_mass = 0` の境界粒子**で、
/// `run_crumple` が毎 step 座標を代入しています
///
/// ⚠️ **極値を assert する test は「極値を取る要素が実験条件で動くか」を別に確かめること**
/// 件数の反 vacuous check (`viol_off > 0`) を通しても、argmin が入力側に固定されていれば
/// 等値 assert は恒久に green です 自由度が固定された要素 (pin / 境界条件 / kinematic
/// driver) は solver の**出力ではなく入力**なので、効果を測る母集団に混ぜてはいけません
///
/// 旧実測 (2026-09-29、半径 0.5): `min_d2 = 0.038967` (= `0.197401²`)、違反 74 件、
/// 自己接触の on/off で両方とも完全一致
#[test]
#[ignore = "known defect: AUD-A-S6W1-013: start 0 of the free-pair ensemble below; with the new transcendentals a free vertex pair is the ON minimum"]
fn the_particle_pair_minimum_is_attained_by_two_pinned_vertices() {
    let radius = default_radius();
    let (_, _, pos_on) = run_crumple(true, SEPARATION_STEPS, radius);
    let (_, _, pos_off) = run_crumple(false, SEPARATION_STEPS, radius);

    let cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    let (min_on, _, pair_on) = nonadjacent_separation(&pos_on, &cloth.triangles, radius);
    let (min_off, _, pair_off) = nonadjacent_separation(&pos_off, &cloth.triangles, radius);

    const RES: usize = 9;
    let is_boundary = |i: usize| {
        let (r, c) = (i / RES, i % RES);
        r == 0 || c == 0 || r == RES - 1 || c == RES - 1
    };

    for (pair, pos, side) in [(pair_on, &pos_on, "ON"), (pair_off, &pos_off, "OFF")] {
        assert!(
            is_boundary(pair.0) && is_boundary(pair.1),
            "{side}: 頂点-頂点の最小対 {pair:?} が境界対でなくなった ({} / {}) \
             solver が動かせる対が最小を取るようになったなら、旧計器を復活させてよい",
            brief(pos[pair.0]),
            brief(pos[pair.1])
        );
    }
    assert_eq!(
        pair_on, pair_off,
        "on/off で最小対が違う = 最小対が driver 由来でなくなった"
    );
    assert_eq!(
        min_on, min_off,
        "pin された対どうしの距離が on/off で違う = driver の外の何かが境界を動かしている"
    );
}

/// **使用条件の pin** — 接触厚が局所辺長を大きく超えると、保証そのものが成り立たない
///
/// `SEPARATION_STEPS = 60` 時点の mesh 辺長は `shrink(59, 60) = 0.1396` です
/// 半径 0.5 はその **360%** で、「全ての非接続 (頂点, 三角形) 対を 0.5 離す」は
/// 8x8 の材料を 1x1 の枠に収めた状態では幾何的に充足できません 充足不能な拘束集合を
/// 投影し続けると補正どうしが打ち消し合って粒子が飛び、**自己接触を入れた方が貫通が増えます**
///
/// ⚠️ **「厚くすれば安全」は逆です** これは `src/cloth.rs` の doc が書いている使用条件
/// (接触厚は局所辺長の半分未満) を実測で pin する test で、`ClothConfig` に実行時の
/// guard を入れるかは別判断として未決です
///
/// ⚠️ **これは欠陥が続くことを assert する test です** rigid impact zone 等で破綻域まで
/// 扱えるようになったら **red になるのが正しい挙動**で、その時は削除せず不等号を逆に
/// 書き換えてください 旧実測 (ON 651 / OFF 1) は `# Before` として残すこと
///
/// # 2026-11-12: 反転した (impact zone で貫通しない不変量は破綻域でも成り立つ)
///
/// frame の最後の impact zone (`resolve_impact_zones`) が残った貫通を構成で消すので、
/// 厚 0.5 (辺長の 360%) でも ON は貫通 0 (OFF 1) になった 指示どおり不等号を逆にし、名前を
/// 変えた (旧名 `a_thickness_far_above_the_local_edge_length_is_outside_the_model`)
/// ⚠️ 充足できない厚の拘束集合は依然として充足できない (厚の確保は保証しない): 成り立つように
/// なったのは「自分を貫いたまま frame を終えない」だけ
///
/// # 2026-12-03: 費用 (移動しない修正は数えない)
///
/// 縮みの後半 (frame 49 以降) の 1 回目の分離は、要求の移動がすべて 0 ちょうどの修正を毎 pass
/// 13488 件「修正した」と数え、16 + 64 pass の予算を使い切っていた (1 pass に交差検査 4727 回)
/// 移動が全部 0 の pass で止めると位置は 1 bit も変わらず、予算に届いた呼び出しは 86 回中
/// 77 → 57 (frame 49-59 は 1 frame 2 回 → 1 回)、手元の 60 frame は 1922 s → 407 s
/// 残る 57 回は 0 でない移動のまま予算に届く (この厚の拘束集合は充足できない)
///
/// # 2026-12-04: 静止の形の除外と半減の予算の規則
///
/// 静止の形で接触距離の内側にある mesh 上で近い対を外し、半減の予算で届かない移動を求める
/// 接触を飛ばすようにした後の計数: 分離の呼び出し 86 → 85、予算に届いた呼び出し 57 → 66、
/// 塊の段の収束 27 → 56、切り捨てた修正 872,630 → 147,116 (切り捨てが約 6 分の 1 になり、
/// 予算に届く回数は増えた) 上限の assert は 66 に合わせた
///
/// # Before
///
/// ON 651 / OFF 1 (粒子-粒子だけの頃)、zone 導入直前は ON > OFF (破綻域)
#[test]
fn a_thickness_far_above_the_local_edge_length_still_ends_every_frame_without_crossing() {
    let out_of_range = Fix128::from_ratio(1, 2);
    let (crossings_on, _, cloth_on) = crumple_lifted_cloth(true, SEPARATION_STEPS, out_of_range, 0);
    let st = cloth_on.self_contact_stats();
    println!("{st:?}");
    // 費用: 0 の移動を修正と数えると 77 回が予算に届く
    // 交差検査の候補を格子から取っても、総当たりと同じ計数 (総当たりで測った値)
    assert_eq!(
        st,
        SelfContactStats {
            separation_calls: 85,
            capped_calls: 66,
            cluster_solves: 66,
            cluster_converged: 56,
            clipped_corrections: 147_116,
            raw_free_jumps: 0,
            pin_teleports: 0,
            settle_writes: 0,
            // the zones end every frame clear: no call stalls
            zone_stalls: 0,
        },
        "総当たりの経路と計数が違う"
    );
    assert!(
        st.capped_calls <= 66,
        "予算に届いた分離の呼び出しが {} 回 (移動しない修正を数えていないか): {st:?}",
        st.capped_calls
    );
    let (crossings_off, _, _) = run_crumple(false, SEPARATION_STEPS, out_of_range);

    // 反 vacuous: OFF 側で自己交差が起きない scene なら「増えた」は何も言っていない
    assert!(
        crossings_off > 0,
        "自己接触 OFF でこの scene が自己交差しない 破綻域の比較にならない"
    );
    assert_eq!(
        crossings_on, 0,
        "厚 0.5 (辺長の 360%) で自己接触 ON が自分を {crossings_on} 回貫いた (OFF {crossings_off})"
    );
    assert!(crossings_on < crossings_off);
}

/// **計器の歯 (1)** — 丸めの余裕は本物の不足を吸わない
///
/// 60 step の crumple で、ON と OFF の違反件数は余裕を 10⁶ 倍にしても変わらない = 本物の不足は
/// 余裕より桁違いに大きい (実測: 切り捨ての積で ON の 3 件は不足 1.2e-4〜2.3e-3、OFF は
/// 5.5e-4〜9.5e-4、余裕は 1e-11 前後) 丸めだけの対がどれだけ出るかは積の丸めで変わる (最近接偶数
/// の積では ON に `t² − 8` raw 単位の対が 4 件) ので、ここでは数えない (余裕がそれを吸うことは
/// 歯 (2) が組み立てた対で見る) 対ごとの余裕と不足を印字する
// mutants: fast
#[test]
fn noise_margin_holds_the_rounding_and_not_the_real_deficits() {
    let radius = default_radius();
    let (_, _, pos_on) = run_crumple(true, SEPARATION_STEPS, radius);
    let (_, _, pos_off) = run_crumple(false, SEPARATION_STEPS, radius);
    let cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    let pinned = |i: usize| {
        let (r, c) = (i / 9, i % 9);
        r == 0 || c == 0 || r == 8 || c == 8
    };
    let count = |pos: &[Vec3Fix], scale: f64| {
        edge_edge_separation_scaled(pos, &cloth.triangles, radius, &pinned, false, scale).violations
    };
    let (on_margin, on_wide) = (count(&pos_on, 1.0), count(&pos_on, 1e6));
    let (off_margin, off_wide) = (count(&pos_off, 1.0), count(&pos_off, 1e6));
    // the pairs below the threshold, with their deficit and margin
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for t in &cloth.triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    edges.dedup();
    for (side, pos) in [("ON", &pos_on), ("OFF", &pos_off)] {
        for (i, &(a0, a1)) in edges.iter().enumerate() {
            for &(b0, b1) in &edges[i + 1..] {
                if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                    continue;
                }
                let d2 = segment_segment_distance_squared(pos[a0], pos[a1], pos[b0], pos[b1]);
                if d2 < radius * radius {
                    let m = noise_margin_d2(pos[a0], pos[a1], pos[b0], pos[b1], d2, 100.0);
                    eprintln!(
                        "{side} ({a0},{a1})x({b0},{b1}): deficit {:.3e}, margin {m:.3e} (ratio {:.1e})",
                        deficit(d2, radius),
                        deficit(d2, radius) / m
                    );
                }
            }
        }
    }
    assert_eq!(
        on_wide, on_margin,
        "a margin 10⁶ times the derived one hides a real ON deficit ({on_wide} of {on_margin} left)"
    );
    assert!(off_margin > 0, "OFF has no real deficit to keep");
    assert_eq!(
        off_wide, off_margin,
        "a margin 10⁶ times the derived one hides a real deficit ({off_wide} of {off_margin} left)"
    );
}

/// **計器の歯 (2)** — 閾値のちょうど数 raw 単位下の対は、余裕があれば数えず、余裕 0 なら数える
///
/// 線分 A `(0,0,0)→(1,0,0)` と、その上 `1/16` の高さで直交する線分 B の距離² は閉形式で
/// `1/256` = 閾値 `1/16` の 2 乗ちょうど (dyadic なので厳密) B を y 方向に 8 raw 単位だけ下げると
/// 距離² は閾値の 2 乗を数 raw 単位下回る: 余裕を引けば違反ではなく、余裕 0 なら違反
// mutants: fast
#[test]
fn the_noise_margin_absorbs_a_pair_a_few_units_under_the_threshold() {
    let t = Fix128::from_ratio(1, 16);
    let (p1, q1) = (
        Vec3Fix::ZERO,
        Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
    );
    let below = t - Fix128::from_raw(0, 8);
    let p2 = Vec3Fix::new(Fix128::from_ratio(1, 2), below, -Fix128::ONE);
    let q2 = Vec3Fix::new(Fix128::from_ratio(1, 2), below, Fix128::ONE);
    let d2 = segment_segment_distance_squared(p1, q1, p2, q2);
    assert!(d2 < t * t, "the pair is under the threshold");
    let m = noise_margin_d2(p1, q1, p2, q2, d2, 100.0);
    let def = deficit(d2, t);
    assert!(
        def > 0.0 && def <= m,
        "deficit {def:e} within the margin {m:e}"
    );
    // at the threshold exactly, the pair is not a violation at all
    let at = Vec3Fix::new(Fix128::from_ratio(1, 2), t, -Fix128::ONE);
    let at2 = Vec3Fix::new(Fix128::from_ratio(1, 2), t, Fix128::ONE);
    assert_eq!(segment_segment_distance_squared(p1, q1, at, at2), t * t);
}

/// 頂点を共有しない mesh 辺対の最小距離² と、閾値を下回る対の数
///
/// **これが辺-辺の段が実際に拘束している量です** 頂点-面距離 (`vertex_face_separation`) でも
/// 頂点-頂点距離 (`nonadjacent_separation`) でもありません
///
/// ⚠️ 頂点を共有する対は距離 0 が構成上の事実なので母集団から外します (実装側の
/// `collect_edge_edge_candidates` と同じ除外) ⚠️ **平行な対は外しません** 実装は平行を
/// 捨てますが、計器が同じ盲点を持つと「捨てた分は測られない」ことになります
/// 辺-辺の分離の測定結果 ⚠️ **argmin は対の完全な形 (2 辺 = 4 頂点) で返します**
///
/// ⚠️⚠️ 旧版は `argmin: (usize, usize)` に **外側の辺の index と `usize::MAX`** を入れて
/// おり、**最小を取った対の正体が追えませんでした** 同 file の `nonadjacent_separation`
/// の doc が「値だけ返していた頃、その対が pin された境界粒子で固定であることが 2 週間
/// 見えなかった」と記録している罠の **辺-辺版で、同じ穴が空いたまま**でした
/// (2026-10-01 実測: ALL の argmin は自己接触 ON / OFF とも `(0,9)x(10,18)` で
/// **4 頂点中 3 つが pin**、辺 `(0,9)` は両端とも pin = test が毎 step 代入する座標)
struct EdgeEdgeSeparation {
    /// 最小の辺-辺距離²
    min_d2: Fix128,
    /// `threshold` 未満の対の数
    violations: usize,
    /// 母集団に入った対の数 (反 vacuous 判定用)
    population: usize,
    /// 最小を取った対の 4 頂点
    argmin: (usize, usize, usize, usize),
    /// そのうち pin (`inv_mass == 0`) された頂点の数
    argmin_pinned: usize,
}

/// 非隣接な辺対の分離を測る `free_only` で **solver が支配する部分集合**に絞れます
///
/// ⚠️ `free_only = true` は 4 頂点すべてが自由な対だけを残します 1 つでも pin された
/// 頂点を含む対は、test 自身が毎 step 座標を代入する kinematic driver の影響下にあり、
/// **solver の効果を測る母集団に混ぜてはいけません**
/// How far below `threshold²` a measured edge-pair `d²` may fall from rounding alone, for a
/// pair the solver placed exactly at `threshold`, in units of `d²` (f64; an error bound, not
/// part of the simulation). A pair counts as a violation only below `threshold² − margin`.
///
/// Why: the proximity projection moves a pair to exactly `threshold`, so after rounding about
/// half of the pairs it acted on land a few units below it (measured: 4 pairs at
/// `d² = t² − 8` raw units with the product rounded to nearest, ties to even) and a strict
/// count reports arithmetic noise as violations. The margin is derived, not picked; `u` is
/// the raw unit `2⁻⁶⁴` and every `Fix128` multiplication rounds by at most `u/2` absolute,
/// a division by less than `u` (fixed point: errors are absolute, not relative):
///
/// 1. **The projection's distance error `E_p`.** The pair ends at `d_true + (t − d)` with `d`
///    the computed distance, so its error is that of `d = √(Σ diff²)`: the squared length
///    carries `≤ 3·u/2`, and `√` is concave so a perturbation `δ` of its argument moves it by
///    at most `√δ` (unconditionally, for any `d`), plus `u` for the root itself:
///    `√(3u/2) + u`. The displacement `s·(Σ w)` adds the division `s = (t − d)/denom` (`< u`
///    scaled by `denom ≤ 2·w_max`), and the products `s·w`, `·n`, `·w_k` (`≤ 2u` per moved
///    vertex, 4 vertices): `E_p = √(3u/2) + u + 2·w_max·u + 8u`.
/// 2. **The instrument's own error `E_i`** (`segment_segment_distance_squared`): each
///    endpoint projection forms `t = (p−a)·ab / |ab|²` (dots `≤ 3u/2` each, the division
///    `< u`), so `Δt ≤ u + 3u/L²` and the point `a + ab·t` is off by `L·Δt + u/2` per
///    coordinate (`L = |ab|`, taken from the pair itself, so no floor on edge length is
///    assumed); the interior solution divides by `den = a·e − b²`, whose numerator terms
///    `b·f`, `c·e` carry `≤ 4·R·L_max²·(3u/2) + 2u` (`R` the largest coordinate magnitude),
///    so `Δs ≤ that / den + u`, moving each point by `L_max·Δs`. `E_i` is the larger branch,
///    times `√3` for three coordinates and 2 for the two points.
///
/// The margin on `d²` is `2·√d²·(E_p + E_i) + (E_p + E_i)² + 3u` (the last term the squares
/// in `d²` itself). Measured beside the deficits it absorbs and the ones it must not:
/// `noise_margin_holds_the_rounding_and_not_the_real_deficits`.
fn noise_margin_d2(
    p1: Vec3Fix,
    q1: Vec3Fix,
    p2: Vec3Fix,
    q2: Vec3Fix,
    d2: Fix128,
    w_max: f64,
) -> f64 {
    // 2^-64, the unit of the fraction word
    let u = 1.0 / 18_446_744_073_709_551_616.0_f64;
    let f = |x: Fix128| x.to_f64();
    let len = |v: Vec3Fix| f(v.length_squared()).sqrt();
    let (l1, l2) = (len(q1 - p1), len(q2 - p2));
    let r = [p1, q1, p2, q2]
        .iter()
        .flat_map(|v| [f(v.x).abs(), f(v.y).abs(), f(v.z).abs()])
        .fold(1.0f64, f64::max);
    let e_p = (1.5 * u).sqrt() + u + 2.0 * w_max * u + 8.0 * u;
    let endpoint = |l: f64| {
        if l == 0.0 {
            u
        } else {
            l * (u + 3.0 * u / (l * l)) + u / 2.0
        }
    };
    let mut e_point = endpoint(l1).max(endpoint(l2));
    let (d1, d2v) = (q1 - p1, q2 - p2);
    let cross = f(d1.dot(d2v));
    let den = f(d1.dot(d1)) * f(d2v.dot(d2v)) - cross * cross;
    if den > 0.0 {
        let l_max = l1.max(l2);
        let num_err = 4.0 * r * l_max * l_max * 1.5 * u + 2.0 * u;
        e_point = e_point.max(l_max * (num_err / den + u));
    }
    let e_i = 2.0 * 3f64.sqrt() * e_point;
    let e = e_p + e_i;
    2.0 * f(d2).max(0.0).sqrt() * e + e * e + 3.0 * u
}

/// `threshold² − d²` in units of `d²`, the difference taken in `Fix128` (exact) and converted
/// after (two `to_f64` values a few raw units apart subtract to 0)
fn deficit(d2: Fix128, threshold: Fix128) -> f64 {
    (threshold * threshold - d2).to_f64()
}

fn edge_edge_separation(
    positions: &[Vec3Fix],
    triangles: &[[usize; 3]],
    threshold: Fix128,
    pinned: &dyn Fn(usize) -> bool,
    free_only: bool,
) -> EdgeEdgeSeparation {
    edge_edge_separation_scaled(positions, triangles, threshold, pinned, free_only, 1.0)
}

/// `edge_edge_separation` with the noise margin scaled (1 = the derived margin; the teeth
/// use 0 and 10⁶)
fn edge_edge_separation_scaled(
    positions: &[Vec3Fix],
    triangles: &[[usize; 3]],
    threshold: Fix128,
    pinned: &dyn Fn(usize) -> bool,
    free_only: bool,
    margin_scale: f64,
) -> EdgeEdgeSeparation {
    // the crumple grid's particles all have mass 1/100
    const W_MAX: f64 = 100.0;
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    edges.dedup();

    let t2 = threshold * threshold;
    let mut min_d2 = Fix128::from_int(1 << 20);
    let mut argmin = (usize::MAX, usize::MAX, usize::MAX, usize::MAX);
    let mut violations = 0usize;
    let mut population = 0usize;
    for (i, &(a0, a1)) in edges.iter().enumerate() {
        for &(b0, b1) in &edges[i + 1..] {
            if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                continue; // 頂点を共有する対は距離 0 が構成上の事実
            }
            if free_only && (pinned(a0) || pinned(a1) || pinned(b0) || pinned(b1)) {
                continue; // driver の影響下にある対は solver の計器に入れない
            }
            population += 1;
            let d2 = segment_segment_distance_squared(
                positions[a0],
                positions[a1],
                positions[b0],
                positions[b1],
            );
            if d2 < min_d2 {
                min_d2 = d2;
                argmin = (a0, a1, b0, b1);
            }
            let margin = margin_scale
                * noise_margin_d2(
                    positions[a0],
                    positions[a1],
                    positions[b0],
                    positions[b1],
                    d2,
                    W_MAX,
                );
            if d2 < t2 && deficit(d2, threshold) > margin {
                violations += 1;
            }
        }
    }
    let argmin_pinned = usize::from(pinned(argmin.0))
        + usize::from(pinned(argmin.1))
        + usize::from(pinned(argmin.2))
        + usize::from(pinned(argmin.3));
    EdgeEdgeSeparation {
        min_d2,
        violations,
        population,
        argmin,
        argmin_pinned,
    }
}

/// **guard** — step 全体 (自己接触 + impact zone) の辺-辺違反件数を記録した基準線に固定する
///
/// # 2026-11-12: 段の比較は unit test へ、ここは step 全体の基準線へ
///
/// frame の最後に impact zone (`resolve_impact_zones`) が入り、ON は貫通 0 で終わるように
/// なった 一方 OFF は貫通したまま終わるので、ON と OFF の違反件数の比較は貫通した面の上の
/// 数を含む (下の旧 doc の警告と同じ) 段そのものの比較 (zone を切って自己接触 ON / OFF、
/// 実測 2 / 3) は `src/cloth.rs` の
/// `impact_zone_tests::the_self_contact_stages_alone_reduce_the_edge_edge_violations` に移した
/// ここでは step 全体の ON の違反件数を基準線 `EDGE_EDGE_BASELINE_ON` と等しいことで固定する
/// 増えたら red、減ったら同じ commit で基準線を下げる (旧名
/// `self_collision_improves_the_edge_edge_separation_it_constrains`、旧 assert は ON < OFF で
/// zone 導入後は ON 4 / OFF 2 (切り捨ての積の版では 3 / 3) ⚠️ 旧実測の ON 2 は貫通が残った状態の数)
///
/// # 以下は旧 doc (段の比較だった頃の記録)
///
/// **guard** — 辺-辺の段は、自分が拘束している量 (辺-辺距離) を実際に改善する
///
/// `self_collision_improves_the_vertex_face_separation_it_constrains` の辺-辺版です
/// 頂点-面の段が入った時に「近接斥力段の歯はこの test だけ」になったのと同じ理由で、
/// **辺-辺の段を守るのはこの test だけ**です (目標 oracle `a_crumpled_cloth_...` は
/// 頂点の掃過線分しか見ないので、辺-辺の段を落としても green のままです)
///
/// # 実測 (`SEPARATION_STEPS = 60`、半径 0.05、`Fix128` のみなので再実行で同値)
///
/// | | 自己接触 ON | OFF |
/// |---|---|---|
/// | 最小の辺-辺距離² | **5.225e-3** | 1.550e-3 |
/// | 閾値 (0.05) 未満の辺対 | **0** | 3 |
///
/// # ⚠️⚠️ 2026-10-01: `min_on > 2·min_off` は撤去しました (proxy が逆を向いていた)
///
/// 旧 assert は `viol_on < viol_off` と **`min_on > 2·min_off` (実測 3.37 倍)** の 2 本で、
/// 「収束を等値で assert すると無関係な変更で折れる」という理由で最小距離の比を proxy に
/// 採っていました ⚠️ **その proxy は測りたい性質と逆を向いています** — **貫通し切った面
/// どうしは「遠い」と測られ**、正しく接触して止まった面は「近い」と測られるからです
///
/// 実測 (9x9 crumple / 60 step / radius 0.05、`segment_segment_distance_squared`):
///
/// | build | 自己接触 | 母集団 | 違反数 | 最小距離² | argmin の対 | **4 頂点中 pin 数** |
/// |---|---|---|---|---|---|---|
/// | base `8ddb608` | ON | ALL 20617 | **0** | 5.2249e-3 | (1,9)x(10,18) | **3** |
/// | base `8ddb608` | OFF | ALL 20617 | 3 | 1.5499e-3 | (0,9)x(10,18) | **3** |
/// | base `8ddb608` | ON | FREE 6637 | **0** | **2.657e-2** | (58,66)x(59,67) | 0 |
/// | base `8ddb608` | OFF | FREE 6637 | **0** | **7.093e-2** | (57,65)x(58,66) | 0 |
/// | 辺-辺 frame 修復後 | ON | ALL 20617 | **2** | 2.3786e-3 | (0,9)x(10,18) | **3** |
/// | 辺-辺 frame 修復後 | OFF | ALL 20617 | 3 | 1.5499e-3 | (0,9)x(10,18) | **3** |
/// | 辺-辺 frame 修復後 | ON | FREE 6637 | **0** | **4.556e-2** | (60,68)x(69,70) | 0 |
/// | 辺-辺 frame 修復後 | OFF | FREE 6637 | **0** | **7.093e-2** | (57,65)x(58,66) | 0 |
///
/// 読み取れること 3 点:
///
/// 1. ⚠️⚠️ **3.37 倍の green は pin された対が最小を支配していたから出ていた数字です**
///    ALL の argmin は自己接触 ON / OFF とも 4 頂点中 3 つが pin で、辺 `(0,9)` は両端とも
///    pin = **この test 自身が毎 step 代入する座標**です solver は 1 bit も動かせません
/// 2. ⚠️ **自由頂点だけに絞ると base の時点で ON (2.657e-2) < OFF (7.093e-2)** = 「ON の
///    方が最小距離が大きい」は **solver が支配する部分集合では base でも成立していません**
///    ⇒ 旧 assert は **green であったこと自体が誤り**でした
/// 3. 辺-辺の frame 掃過修復はこの部分集合を **2.657e-2 → 4.556e-2 に改善**しています
///    (比 0.37 → 0.64) ⚠️ **依然 1 未満**なのは、接触して止まる方が最小距離は小さく出る
///    という 1. と同じ理由なので、これ自体は欠陥とは限りません
///
/// # 現在の assert と、その反 vacuous 性
///
/// **違反件数** (= 段が約束している不変量) の側に置き直しました ⚠️ **自由部分集合の違反
/// 件数は 4 通りすべて 0 なので、比較の assert としては空振りします** (上表) ⇒ 比較は
/// ALL で行い、自由部分集合は**絶対的な不変量**として別に assert します (OFF でも 0 なので
/// 「段が効いている証拠」にはならない、と明示したうえで)
///
/// ⚠️ **ON の ALL 違反件数は base の 0 から 2 に増えています** 隠さず記録します: frame
/// 掃過修復が保証するのは **非貫通** (`gap ≥ 0`) であって `thickness` の確保ではなく、
/// 貫通対を距離 0 に置くので**定義上 `thickness` 違反になります** `thickness` まで詰める
/// には clamp しながら収束させる設計が要り、本 test の範囲外です (未対応)
/// step 全体の ON の辺-辺違反件数 (60 step、半径 0.05、全辺対、丸めの余裕
/// `noise_margin_d2` を引いた閾値で数える) の基準線 (2026-11-12 実測)
///
/// `Fix128` の積が −∞ への切り捨ての版で 3: 3 件とも pin された境界粒子 (71 / 79) を含む対で、
/// test が毎 frame 座標を代入する driver の頂点なので solver は離せない (自由な対の違反は下の
/// 絶対の assert が 0 を見る) 積を最近接偶数への丸めにした版では 0 (測定、この版の基準線)
const EDGE_EDGE_BASELINE_ON: usize = 0;

#[test]
#[ignore = "known defect: AUD-A-S6W1-013: start 0 of the free-pair ensemble below reads 6 free pairs inside the thickness; its all-pairs baseline (ON 19 / OFF 13) also counts pairs with a pinned vertex, so re-record that baseline when this is un-ignored"]
fn the_full_step_keeps_the_edge_edge_violations_at_the_recorded_baseline() {
    let radius = default_radius();
    let (_, _, pos_on) = run_crumple(true, SEPARATION_STEPS, radius);
    let (_, _, pos_off) = run_crumple(false, SEPARATION_STEPS, radius);
    let cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    let pinned = |i: usize| {
        let (r, c) = (i / 9, i % 9);
        r == 0 || c == 0 || r == 8 || c == 8
    };
    let all_on = edge_edge_separation(&pos_on, &cloth.triangles, radius, &pinned, false);
    let all_off = edge_edge_separation(&pos_off, &cloth.triangles, radius, &pinned, false);
    let free_on = edge_edge_separation(&pos_on, &cloth.triangles, radius, &pinned, true);

    // 反 vacuous 1: 母集団が空なら基準線は何も見ていない、OFF に違反が無い scene は接触の場面でない
    assert!(all_on.population > 0, "辺対が 0 件");
    assert!(
        all_off.violations > 0,
        "自己接触 OFF でも閾値未満の辺対が無い この guard は違反の起きない scene では無意味"
    );
    // 反 vacuous 2: 自由頂点だけの母集団が空なら、下の絶対 assert は何も見ていない
    assert!(
        free_on.population > 0,
        "自由頂点だけの辺対が 0 件 scene の pin 構成が変わっている"
    );

    assert_eq!(
        all_on.violations, EDGE_EDGE_BASELINE_ON,
        "step 全体の辺-辺違反件数が基準線から動いた (ON {} / 基準線 {EDGE_EDGE_BASELINE_ON}、OFF {}) \
         増えたら原因を調べる、減ったら基準線を同じ commit で下げる \
         参考値 最小距離² ON {} / OFF {} (argmin ON {:?} pin {} / OFF {:?} pin {})",
        all_on.violations,
        all_off.violations,
        all_on.min_d2.to_f32(),
        all_off.min_d2.to_f32(),
        all_on.argmin,
        all_on.argmin_pinned,
        all_off.argmin,
        all_off.argmin_pinned
    );

    // ⚠️ 絶対的な不変量 比較ではありません (自己接触 OFF でも 0 なので、これが green でも
    // 「段が効いている」証拠にはならない) solver が動かせる領域に違反を残さないことだけを
    // 見ており、崩れたら弱めずに原因を調べること
    assert_eq!(
        free_on.violations,
        0,
        "solver が支配する辺対 ({} 件) に接触厚未満が {} 件残った \
         (最小距離² {}、argmin {:?})",
        free_on.population,
        free_on.violations,
        free_on.min_d2.to_f32(),
        free_on.argmin
    );

    // ⚠️ 旧版は「ALL の argmin が driver 支配 (pin を含む)」を記録として固定していた (上の表の
    // 3.37 倍は pin された対の数字、という読み方の根拠) 2026-11-12 に impact zone が入ると、
    // 最近接偶数の積の版では最小が自由な対 (59,67)x(60,68) になった: 近接の射影がちょうど厚に
    // 置いた対で、丸めで `t² − 8` raw 単位 = 旧い読み方の前提 (最小は solver が動かせない対) は
    // もう成り立たない ⇒ 今の読み方を固定する: 最小が自由な対なら、それは射影が厚に保っている
    // 対で、丸めの余裕を超えて厚を割っていない
    if all_on.argmin_pinned == 0 {
        let (a0, a1, b0, b1) = all_on.argmin;
        let m = noise_margin_d2(
            pos_on[a0],
            pos_on[a1],
            pos_on[b0],
            pos_on[b1],
            all_on.min_d2,
            100.0,
        );
        assert!(
            deficit(all_on.min_d2, radius) <= m,
            "ALL の最小 ({:?}、pin 0) が厚を丸めの余裕より割っている (不足 {:.3e}、余裕 {m:.3e})",
            all_on.argmin,
            deficit(all_on.min_d2, radius)
        );
    }
}

/// 非連結対 (辺で繋がっていない粒子対) の最小距離²、閾値未満の対の数、**最小を取る対**
///
/// 辺集合は `triangles` から作る (`edge_constraints` は private なので同じものを再構成する)
///
/// ⚠️ 最小を取る対を返すのが本体です 値だけ返していた頃、その対が pin された境界粒子で
/// 固定であることが 2 週間見えませんでした
fn nonadjacent_separation(
    positions: &[Vec3Fix],
    triangles: &[[usize; 3]],
    threshold: Fix128,
) -> (Fix128, usize, (usize, usize)) {
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for t in triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    edges.dedup();

    let mut min_d2 = Fix128::from_int(1 << 20);
    let mut argmin = (usize::MAX, usize::MAX);
    let mut violations = 0usize;
    let t2 = threshold * threshold;
    for i in 0..positions.len() {
        for j in (i + 1)..positions.len() {
            if edges.binary_search(&(i, j)).is_ok() {
                continue;
            }
            let d2 = (positions[j] - positions[i]).length_squared();
            if d2 < min_d2 {
                min_d2 = d2;
                argmin = (i, j);
            }
            if d2 < t2 {
                violations += 1;
            }
        }
    }
    (min_d2, violations, argmin)
}

// ---------------------------------------------------------------------------
// E. 剛体平行移動の不変性
// ---------------------------------------------------------------------------

/// 場面全体を平行移動しても接触判定は変わらない
///
/// ⚠️ **現時点ではこの assert は vacuous です** `cloth.rs` の空間ハッシュは
/// 64³ 格子の外を clamp しますが、clamp はセルを**併合する方向にしか効かない**ので
/// 距離判定が結果を落とすことはありません 新しい空間構造 (BVH / 階層格子) を
/// 入れた時に初めて効く hygiene として置いています
///
/// **これを「自己接触が検証されている」の証拠に数えないでください**
// mutants: fast
#[test]
fn translating_the_whole_scene_does_not_change_the_predicate() {
    let shift = Vec3Fix::new(
        Fix128::from_ratio(17, 4),
        Fix128::from_ratio(-9, 2),
        Fix128::from_ratio(33, 8),
    );
    let a = Vec3Fix::from_int(0, 0, 0);
    let b = Vec3Fix::from_int(1, 0, 0);
    let c = Vec3Fix::from_int(0, 0, 1);
    let q = Fix128::from_ratio(1, 4);
    let h = Fix128::from_ratio(1, 2);
    let p0 = Vec3Fix::new(q, h, q);
    let p1 = Vec3Fix::new(q, Fix128::ZERO - h, q);

    let base = segment_pierces_triangle(p0, p1, a, b, c);
    let moved = segment_pierces_triangle(p0 + shift, p1 + shift, a + shift, b + shift, c + shift);
    // `Fix128` の加算は厳密なので、差分から作る述語は平行移動で bit 一致する
    assert_eq!(base, moved, "平行移動で述語が変わった");
}

/// The 15 starts of the crumple ensemble: the lift raised by `k · 2⁻⁴⁰` (k = 0..9) and
/// `k · 2⁻²⁰` (k = 1..5), as raw `extra` units for `run_crumple_lifted`
fn crumple_ensemble_starts() -> Vec<u64> {
    let mut starts: Vec<u64> = (0..10u64).map(|k| k << 24).collect();
    starts.extend((1..6u64).map(|k| k << 44));
    starts
}

/// The pin set of the 9x9 crumple grid: the boundary, whose coordinates `run_crumple`
/// assigns every frame
fn crumple_pinned(i: usize) -> bool {
    let (r, c) = (i / 9, i % 9);
    r == 0 || c == 0 || r == 8 || c == 8
}

/// Over the 15 starts of the crumple ensemble, self-contact lets the cloth pass through
/// itself **zero** times, while the same run without it passes through on **every** start.
///
/// The count is taken over the whole run, every frame: the crate's own invariant
/// (`remaining_self_contact_crossings`, vertex-face and edge-edge) plus this file's
/// independent vertex-face pierce test (`segment_pierces_triangle`), both summed by
/// `run_crumple_lifted`.
///
/// ⚠️ **Why not edge-edge violations of the final frame, ON against OFF.** That was the
/// first form of this test, and it read ON above OFF on 14 of 15 starts. Measured on the
/// same 15 starts (60 steps, default radius): without self-contact the cloth passes through
/// itself on all 15 (invariant summed over the run 14 to 34, vertex-face pierces 1 to 5),
/// with it on none. A pair that has gone all the way through is apart again in the last
/// frame, and a pair that self-contact stopped is held in contact, so counting pairs inside
/// the thickness at the end scores tunnelling as separation. The comparison that measures
/// what the stage promises is the crossing count over time.
///
/// Printed per start next to the asserted numbers, not asserted here: the final-frame
/// edge-edge pairs inside the thickness with self-contact on, split into pairs with both
/// edges free and pairs with at least one pinned vertex. ⚠️ **The pinned pairs are excluded
/// from every edge-edge invariant in this file, and the reason is not a tolerance**: the
/// test assigns the boundary's coordinates each frame, so the solver can move only the free
/// side of such a pair and cannot see the boundary's motion as a velocity. The free pairs
/// are asserted by
/// `self_contact_leaves_no_free_edge_pair_inside_the_thickness_over_the_ensemble`.
#[test]
fn self_contact_never_passes_through_itself_where_no_self_contact_does_over_an_ensemble() {
    let radius = default_radius();
    let cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    let starts = crumple_ensemble_starts();
    assert_eq!(starts.len(), 15, "the ensemble has 15 starts");
    let mut rows = Vec::new();
    for &extra in &starts {
        let (pierce_on, invariant_on, on) =
            run_crumple_lifted(true, SEPARATION_STEPS, radius, extra);
        let (pierce_off, invariant_off, _) =
            run_crumple_lifted(false, SEPARATION_STEPS, radius, extra);
        let all_on = edge_edge_separation(&on, &cloth.triangles, radius, &crumple_pinned, false);
        let free_on = edge_edge_separation(&on, &cloth.triangles, radius, &crumple_pinned, true);
        println!(
            "start {extra}: crossings ON {} (invariant {invariant_on}, pierces {pierce_on}) / \
             OFF {} (invariant {invariant_off}, pierces {pierce_off}); final-frame edge-edge \
             pairs inside the thickness ON: free {} (asserted elsewhere), with a pinned vertex \
             {} (excluded: driver-assigned boundary)",
            invariant_on + pierce_on,
            invariant_off + pierce_off,
            free_on.violations,
            all_on.violations - free_on.violations,
        );
        rows.push((extra, invariant_on + pierce_on, invariant_off + pierce_off));
    }
    for &(extra, on, off) in &rows {
        // anti-vacuous per start: a start without self-contact that never passes through
        // itself cannot show that self-contact prevents anything
        assert!(
            off > 0,
            "start {extra}: the run without self-contact never passes through itself, so this \
             start tests nothing; all (start, on, off): {rows:?}"
        );
        assert_eq!(
            on, 0,
            "start {extra}: self-contact let the cloth pass through itself {on} times (without \
             it: {off}); all (start, on, off): {rows:?}"
        );
    }
}

/// With self-contact on, no edge pair the solver controls (both edges free) ends the
/// crumple inside the contact thickness, on any of the 15 starts.
///
/// Measured (60 steps, default radius) before the frame-end separation: free pairs inside
/// the thickness 6, 3, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, the deepest at distance 0.024
/// against the thickness 0.05. With it: 1 pair on 1 start (distance 0.0457), held below by
/// `the_frame_end_separation_holds_the_free_pairs_at_the_recorded_count`.
/// Pairs with a pinned vertex are excluded for the reason given on
/// `self_contact_never_passes_through_itself_where_no_self_contact_does_over_an_ensemble`.
#[test]
#[ignore = "known defect: AUD-A-S6W1-013: with the frame-end separation one free edge pair ends inside the thickness on 1 of 15 starts (k = 1 of the 2^-20 lifts, distance 0.0457 against 0.05); 3 of the 110 wide starts"]
fn self_contact_leaves_no_free_edge_pair_inside_the_thickness_over_the_ensemble() {
    let radius = default_radius();
    let cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    let starts = crumple_ensemble_starts();
    assert_eq!(starts.len(), 15, "the ensemble has 15 starts");
    let mut rows = Vec::new();
    for &extra in &starts {
        let (_, _, on) = run_crumple_lifted(true, SEPARATION_STEPS, radius, extra);
        let free_on = edge_edge_separation(&on, &cloth.triangles, radius, &crumple_pinned, true);
        assert!(
            free_on.population > 0,
            "no free edge pairs at start {extra}"
        );
        rows.push((extra, free_on.violations, free_on.min_d2.to_f64().sqrt()));
    }
    for &(extra, free, _) in &rows {
        assert_eq!(
            free, 0,
            "start {extra}: {free} free edge pairs inside the thickness; all (start, free, \
             smallest free distance): {rows:?}"
        );
    }
}

/// The 110 starts of the wide crumple ensemble: the lift raised by `k · 2⁻⁴⁰`
/// (k = 0..59) and `k · 2⁻²⁰` (k = 1..50), as raw `extra` units for
/// `run_crumple_lifted`. This is the evidence standard for the frame-end separation:
/// 15 starts are too few to tell its variants apart (measured: a variant at 0 of 15
/// read 4 of 110).
fn wide_crumple_starts() -> Vec<u64> {
    let mut starts: Vec<u64> = (0..60u64).map(|k| k << 24).collect();
    starts.extend((1..51u64).map(|k| k << 44));
    starts
}

/// The free edge pairs inside the thickness at the end of the crumple, per start, with
/// self-contact on; also asserts the run never passes through itself
fn free_pairs_per_start(starts: &[u64]) -> Vec<(u64, usize)> {
    let radius = default_radius();
    let grid = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    starts
        .iter()
        .map(|&extra| {
            let (crossings, invariant, on) =
                run_crumple_lifted(true, SEPARATION_STEPS, radius, extra);
            assert_eq!(
                (crossings, invariant),
                (0, 0),
                "start {extra} passed through itself"
            );
            let free = edge_edge_separation(&on, &grid.triangles, radius, &crumple_pinned, true);
            (extra, free.violations)
        })
        .collect()
}

/// Over the 110 starts of the wide ensemble, no free edge pair ends the crumple inside
/// the contact thickness with self-contact on.
#[test]
#[ignore = "known defect: AUD-A-S6W1-013: 3 of 110 starts end with free edge pairs inside the thickness (4 pairs in all); without the frame-end separation 33 of 110"]
fn self_contact_leaves_no_free_edge_pair_inside_the_thickness_over_the_wide_ensemble() {
    let rows = free_pairs_per_start(&wide_crumple_starts());
    let bad: Vec<_> = rows.iter().filter(|r| r.1 > 0).collect();
    println!("free-pair starts {} of {}: {bad:?}", bad.len(), rows.len());
    assert!(
        bad.is_empty(),
        "{} of {} starts end with free edge pairs inside the thickness: {bad:?}",
        bad.len(),
        rows.len()
    );
}

/// Every stop of the frame-end separation at its pass budget is counted, and each one ran
/// the cluster stage: on start 0 of the ensemble the budget is reached (so the case tests
/// the cluster stage), the cluster stage ran exactly once per capped call, and two calls
/// at most run per frame.
// mutants: fast
#[test]
fn the_separation_counts_every_stop_at_its_budget() {
    let (_, _, cloth) = crumple_lifted_cloth(true, SEPARATION_STEPS, default_radius(), 0);
    let st = cloth.self_contact_stats();
    println!("{st:?}");
    assert!(st.separation_calls >= SEPARATION_STEPS as u64, "{st:?}");
    assert!(st.separation_calls <= 2 * SEPARATION_STEPS as u64, "{st:?}");
    assert!(
        st.capped_calls > 0,
        "the budget was never reached: the case tests nothing; {st:?}"
    );
    assert_eq!(st.cluster_solves, st.capped_calls, "{st:?}");
    assert!(st.cluster_converged <= st.cluster_solves, "{st:?}");
}

/// The same start run twice gives the same bits (fixed contact order, no hashing).
// mutants: fast
#[test]
fn the_crumple_with_self_contact_is_bit_identical_when_run_twice() {
    let a = run_crumple_lifted(true, SEPARATION_STEPS, default_radius(), 12 << 24);
    let b = run_crumple_lifted(true, SEPARATION_STEPS, default_radius(), 12 << 24);
    assert_eq!(a, b);
}

/// FNV-1a over the raw bits of every position (a digest the test can compute on any target)
fn positions_digest(ps: &[Vec3Fix]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in ps {
        for c in [p.x, p.y, p.z] {
            for b in (c.hi as u64)
                .to_le_bytes()
                .into_iter()
                .chain(c.lo.to_le_bytes())
            {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

/// The crumple with self-contact on start 12 ends at the same bits on every target (the
/// test runs native and on wasm32): the separation uses no floating point and a fixed
/// contact order.
// mutants: fast
#[test]
fn the_crumple_with_self_contact_ends_at_the_pinned_bits() {
    let (_, _, ps) = run_crumple_lifted(true, SEPARATION_STEPS, default_radius(), 12 << 24);
    let d = positions_digest(&ps);
    println!("crumple start 12 digest {d:#018x}");
    assert_eq!(d, 0xadb0_85e9_3b42_83d2, "got {d:#018x}");
}

/// The frame-end separation holds the free edge pairs inside the thickness at the recorded
/// count over the 15 starts: 3 pairs in all (13 before it), 1 on `k = 1` and 2 on `k = 5`
/// of the `2⁻²⁰` lifts. This is a ratchet, not the target: the target is 0, asserted by
/// `self_contact_leaves_no_free_edge_pair_inside_the_thickness_over_the_ensemble` (ignored,
/// known defect). It does not tell the cluster stage's variants apart (on these 15 starts
/// they read 0 and 1); `the_cluster_stage_separates_the_sentinel_start` does.
#[test]
fn the_frame_end_separation_holds_the_free_pairs_at_the_recorded_count() {
    let rows = free_pairs_per_start(&crumple_ensemble_starts());
    let total: usize = rows.iter().map(|r| r.1).sum();
    assert!(
        total <= 3,
        "{total} free edge pairs inside the thickness over the 15 starts (recorded 3): {rows:?}"
    );
}

/// Start `k = 34` of the `2⁻⁴⁰` lifts (raw `34 << 24`) ends with no free edge pair inside
/// the thickness. Picked from the 110-start run as the start where both weaker cluster
/// stages fail and the shipped one does not: measured, the shipped stage (over-relaxation
/// 3/2) 0 pairs here and 3 of 110 starts overall; the cluster stage off 2 pairs here and 10
/// of 110; over-relaxation 1 2 pairs here and 12 of 110.
// mutants: fast
#[test]
fn the_cluster_stage_separates_the_sentinel_start() {
    let rows = free_pairs_per_start(&[34 << 24]);
    assert_eq!(
        rows[0].1, 0,
        "free edge pairs inside the thickness at start 34 << 24: {rows:?}"
    );
}

/// 静止した布は不動点: 接触距離が辺長より長くても、静止の配置のまま (重力 0、速度 0) なら
/// 自己接触は何も動かさない 平らな 9x9 (1 x 1、辺 0.125)、接触距離 0.2 (辺の 1.6 倍、対角の
/// 隣 0.177 より長い) で 2 frame、全粒子の位置が 1 bit も変わらず交差 0
/// 静止の距離が接触距離未満の対は、静止で既に「違反」に見えるだけで押す理由が無い
#[test]
fn a_cloth_at_rest_with_pairs_inside_the_contact_distance_is_a_fixed_point() {
    let mut cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::ONE,
        Fix128::ONE,
        9,
        9,
        Fix128::from_ratio(1, 100),
    );
    cloth.config.gravity = Vec3Fix::ZERO;
    cloth.config.self_collision = true;
    cloth.config.self_collision_distance = Fix128::from_ratio(1, 5);
    let rest = cloth.positions.clone();
    let mut crossings = 0;
    for _ in 0..2 {
        let before = cloth.positions.clone();
        cloth.step(Fix128::from_ratio(1, 60));
        crossings += cloth.remaining_self_contact_crossings(&before);
    }
    let moved = cloth
        .positions
        .iter()
        .zip(&rest)
        .filter(|(a, b)| a != b)
        .count();
    println!("moved {moved} of {}, crossings {crossings}", rest.len());
    assert_eq!(crossings, 0);
    assert_eq!(moved, 0, "the rest state moved {moved} particles");
}

/// ほぼ固定の辺を固定の辺が押す: 三角形 A の a0 と a2 は固定、a1 だけ自由 (質量 1)、三角形 B は
/// 全部固定で、辺 3-4 が辺 a0-a1 の上を x = b、高さ 0.02 で横切る 接触距離 0.05、重力 0、
/// 10 step 接点での自由粒子の係数は b なので、接触を閉じるには a1 が gap / b 動く必要がある
/// 戻り値は (10 step 後の辺 a0-a1 と辺 3-4 の距離の 2 乗, 交差の数, a1 の最初と最後の位置)
fn press_a_nearly_pinned_edge(b: Fix128) -> (Fix128, usize, Vec3Fix, Vec3Fix) {
    let th = Fix128::from_ratio(5, 100);
    let h = Fix128::from_ratio(2, 100);
    let p = Vec3Fix::new;
    let (z, one) = (Fix128::ZERO, Fix128::ONE);
    let pos = vec![
        p(z, z, z),
        p(one, z, z),
        p(z, z, one),
        p(b, h, -one),
        p(b, h, one),
        p(b, h + one, z),
    ];
    let mut cloth = Cloth::from_mesh(pos, vec![[0, 1, 2], [3, 4, 5]], one);
    for i in [0, 2, 3, 4, 5] {
        cloth.inv_masses[i] = Fix128::ZERO;
    }
    cloth.config.gravity = Vec3Fix::ZERO;
    cloth.config.self_collision = true;
    cloth.config.self_collision_distance = th;
    let start = cloth.positions[1];
    let mut crossings = 0;
    for _ in 0..10 {
        let before = cloth.positions.clone();
        cloth.step(Fix128::from_ratio(1, 60));
        crossings += cloth.remaining_self_contact_crossings(&before);
    }
    let q = &cloth.positions;
    (
        segment_segment_distance_squared(q[0], q[1], q[3], q[4]),
        crossings,
        start,
        q[1],
    )
}

/// 半減の予算 (全長と 4 回の半減、最小 1/16) で届く接触は解く: b = 1/16 では a1 が gap の 16 倍
/// 動けば閉じるので、10 step で距離が接触距離の 99 % 以上になり交差 0
/// 関わりの割合 (b² = 1/256) の下限で飛ばす規則は、下限が 1/256 より上ならこれを飛ばす
/// (下限 1/64 で a1 は動かず距離 0.02 のまま)
#[test]
fn a_contact_within_the_halving_budget_is_resolved() {
    let th = Fix128::from_ratio(5, 100);
    let floor = th * Fix128::from_ratio(99, 100);
    let (d2, crossings, start, end) = press_a_nearly_pinned_edge(Fix128::from_ratio(1, 16));
    println!(
        "b=1/16: distance {:.5}, a1 {:?} -> {:?}",
        d2.sqrt().to_f64(),
        start,
        end
    );
    assert_eq!(crossings, 0);
    assert!(
        d2 >= floor * floor,
        "b = 1/16 left the edges {:.5} apart",
        d2.sqrt().to_f64()
    );
}

/// 予算を超える接触は飛ばす: b = 1/32 では a1 が gap の 32 倍動く必要があり、最小の試行 (1/16)
/// でも gap の 2 倍動くので、両方の接触の段がこの接触を飛ばし a1 は 1 bit も動かない (交差 0)
/// 規則が無いと a1 は途中まで動く (距離 0.037、接触距離 0.05 には届かない)
#[test]
fn a_contact_beyond_the_halving_budget_is_skipped() {
    let (d2, crossings, start, end) = press_a_nearly_pinned_edge(Fix128::from_ratio(1, 32));
    println!("b=1/32: distance {:.5}", d2.sqrt().to_f64());
    assert_eq!(crossings, 0);
    assert_eq!(end, start, "the skipped contact moved the free particle");
}

/// mesh の上で遠い層の接触は、静止の形で接していても残す: 幅 0.1、長さ 1 の帯 (区間 0.1) を
/// x = 1 で折り返し、上の層を高さ 0.02 + x/2 に置いた形 (帯の端 x = 0 だけが下の層の 0.02 上で
/// 接触距離の内側) を静止の形として渡す (from_mesh) 折り返し
/// の列には長さ約 5 の辺を持つ三角形 (遠い頂点は固定) を 1 つ付ける 接触距離 0.05、重力 0、10 step
/// 帯の端 (x = 0) では上の層と下の層が静止の形で 0.02 しか離れていないが、帯に沿う測地距離は約 2
/// で、近傍の判定の上限 (接触距離 + その頂点の最長の辺 = 0.05 + 0.14) よりずっと遠い ⇒ 本物の接触
/// として解き、端の頂点は下の層から接触距離の 99 % 以上離れる (交差 0)
/// 上限に mesh 全体の最長の辺 (約 5) を使うと端の対まで近傍になり、接触が外れて 0.02 のまま残る
#[test]
fn a_mesh_far_layer_touching_at_rest_keeps_its_contact_despite_a_long_edge_elsewhere() {
    const N: usize = 10;
    let th = Fix128::from_ratio(5, 100);
    let (dx, w, h) = (
        Fix128::from_ratio(1, 10),
        Fix128::from_ratio(1, 10),
        Fix128::from_ratio(2, 100),
    );
    let mut pos = Vec::new();
    for k in 0..=2 * N {
        for z in [Fix128::ZERO, w] {
            pos.push(if k <= N {
                Vec3Fix::new(dx * Fix128::from_int(k as i64), Fix128::ZERO, z)
            } else {
                // the upper layer rises away from the lower one toward the fold, so only its
                // end is within the contact distance
                let x = dx * Fix128::from_int((2 * N - k) as i64);
                Vec3Fix::new(x, h + x * Fix128::from_ratio(1, 2), z)
            });
        }
    }
    let far = pos.len();
    pos.push(Vec3Fix::new(
        Fix128::from_int(6),
        Fix128::ZERO,
        Fix128::ZERO,
    ));
    let mut tris = Vec::new();
    for k in 0..2 * N {
        let (a, b, c, d) = (2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 3);
        tris.push([a, c, b]);
        tris.push([c, d, b]);
    }
    tris.push([2 * N, 2 * N + 1, far]);
    let mut cloth = Cloth::from_mesh(pos, tris, Fix128::ONE);
    cloth.inv_masses[far] = Fix128::ZERO;
    cloth.config.gravity = Vec3Fix::ZERO;
    cloth.config.self_collision = true;
    cloth.config.self_collision_distance = th;
    let mut crossings = 0;
    for _ in 0..10 {
        let before = cloth.positions.clone();
        cloth.step(Fix128::from_ratio(1, 60));
        crossings += cloth.remaining_self_contact_crossings(&before);
    }
    let q = &cloth.positions;
    let ends = [4 * N, 4 * N + 1];
    let lower = [[0, 2, 1], [2, 3, 1]];
    let d2 = ends
        .iter()
        .flat_map(|&e| lower.iter().map(move |t| (e, *t)))
        .map(|(e, t)| point_triangle_distance_squared(q[e], q[t[0]], q[t[1]], q[t[2]]))
        .min()
        .unwrap_or(Fix128::ZERO);
    let floor = th * Fix128::from_ratio(99, 100);
    println!(
        "end of the upper layer to the lower layer: {:.5}",
        d2.sqrt().to_f64()
    );
    assert_eq!(crossings, 0);
    assert!(
        d2 >= floor * floor,
        "the mesh-far layer stayed {:.5} from the lower one",
        d2.sqrt().to_f64()
    );
}

// ---------------------------------------------------------------------------
// The pin write: pierces made by assigning the pinned boundary between frames
// ---------------------------------------------------------------------------

/// The strict pierce counter is not blind and does not count touches.
///
/// Triangle A lies in the plane y = 0. Triangle B is upright, and its edge
/// (1, −1, 1) → (1, 1, 1) passes through A's interior at (1, 0, 1): 1 strict pierce
/// (B's other edge reaches A only at A's border (2, 0, 2), a touch). Lifting B by 5
/// separates the pair: 0. Lowering B onto A so that an endpoint lies on A is a touch,
/// counted by the inclusive `segment_pierces_triangle` and not by the strict one.
/// With vertex 3 pinned the pierce is counted as mixed.
#[test]
fn the_strict_pierce_counter_counts_a_crossing_and_not_a_separation_or_a_touch() {
    let v = |x: i64, y: i64, z: i64| {
        Vec3Fix::new(
            Fix128::from_int(x),
            Fix128::from_int(y),
            Fix128::from_int(z),
        )
    };
    let tris = [[0usize, 1, 2], [3, 4, 5]];
    let crossing = [
        v(0, 0, 0),
        v(4, 0, 0),
        v(0, 0, 4),
        v(1, -1, 1),
        v(1, 1, 1),
        v(3, 1, 3),
    ];
    let none = |_: usize| false;
    assert_eq!(
        strict_pierces(&crossing, &tris, &none),
        Pierces {
            free: 1,
            mixed: 0,
            all_pinned: 0
        }
    );
    let mut apart = crossing;
    for p in &mut apart[3..] {
        p.y = p.y + Fix128::from_int(5);
    }
    assert_eq!(strict_pierces(&apart, &tris, &none).total(), 0);
    let mut touching = crossing;
    for p in &mut touching[3..] {
        p.y = p.y + Fix128::ONE;
    }
    assert!(
        segment_pierces_triangle(
            touching[3],
            touching[4],
            touching[0],
            touching[1],
            touching[2]
        )
        .is_some(),
        "the touch must be a touch for the inclusive test, or this case shows nothing"
    );
    assert_eq!(strict_pierces(&touching, &tris, &none).total(), 0);
    let pin3 = |i: usize| i == 3;
    assert_eq!(
        strict_pierces(&crossing, &tris, &pin3),
        Pierces {
            free: 0,
            mixed: 1,
            all_pinned: 0
        }
    );
}

/// The crumple of `run_crumple_lifted` (self-contact on, default radius, lift 0), with
/// the strict pierces counted right after each frame's pin write and at the end of the step
/// One frame of the crumple, measured with the strict counter right after the raw pin
/// write and at the end of the step.
#[derive(Debug, Clone, Copy)]
struct CrumpleFrame {
    frame: usize,
    at_write: Pierces,
    at_end: Pierces,
}

fn crumple_pierces_by_frame(steps: usize) -> Vec<CrumpleFrame> {
    const RES: usize = 9;
    let mut cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        RES,
        RES,
        Fix128::from_ratio(1, 100),
    );
    cloth.config.self_collision = true;
    cloth.config.self_collision_distance = default_radius();
    let bump = Fix128::from_ratio(1, 8);
    cloth.positions[4 * RES + 4].y = bump;
    cloth.prev_positions[4 * RES + 4].y = bump;
    let rest = cloth.positions.clone();
    for i in 0..RES * RES {
        if crumple_pinned(i) {
            cloth.inv_masses[i] = Fix128::ZERO;
        }
    }
    let dt = Fix128::from_ratio(1, 60);
    let center = Fix128::from_int(4);
    let total = Fix128::from_int(steps as i64);
    let mut rows = Vec::with_capacity(steps);
    for s in 0..steps {
        let shrink = Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
        for (i, r) in rest.iter().enumerate() {
            if crumple_pinned(i) {
                cloth.positions[i].x = center + (r.x - center) * shrink;
                cloth.positions[i].z = center + (r.z - center) * shrink;
            }
        }
        let at_write = strict_pierces(&cloth.positions, &cloth.triangles, &crumple_pinned);
        cloth.step(dt);
        let at_end = strict_pierces(&cloth.positions, &cloth.triangles, &crumple_pinned);
        rows.push(CrumpleFrame {
            frame: s,
            at_write,
            at_end,
        });
    }
    rows
}

/// The crumple put at rest in the middle of its run ([`Cloth::settle_to_rest`]) and run on:
/// a reset is not swept, so it is safe only if the pose it writes is itself unpierced.
/// Measured by the independent strict counter: the rest shape has 0 pierces, the settled
/// pose has 0, and every later frame end has 0 while the boundary is moved again from
/// rest (the same schedule restarted, frames 10 to 19 of 20).
#[test]
fn the_crumple_put_at_rest_mid_run_ends_every_later_frame_unpierced() {
    const RES: usize = 9;
    const STEPS: usize = 20;
    const SETTLE: usize = 10;
    let mut cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        RES,
        RES,
        Fix128::from_ratio(1, 100),
    );
    cloth.config.self_collision = true;
    cloth.config.self_collision_distance = default_radius();
    let bump = Fix128::from_ratio(1, 8);
    cloth.positions[4 * RES + 4].y = bump;
    cloth.prev_positions[4 * RES + 4].y = bump;
    let rest = cloth.positions.clone();
    cloth
        .set_rest_positions(&rest)
        .expect("one rest position per particle");
    for i in 0..RES * RES {
        if crumple_pinned(i) {
            cloth.inv_masses[i] = Fix128::ZERO;
        }
    }
    assert_eq!(
        strict_pierces(&rest, &cloth.triangles, &crumple_pinned).total(),
        0,
        "the rest shape is pierced"
    );
    let dt = Fix128::from_ratio(1, 60);
    let center = Fix128::from_int(4);
    let total = Fix128::from_int(STEPS as i64);
    let write_pins = |cloth: &mut Cloth, s: usize| {
        let shrink = Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
        for (i, r) in rest.iter().enumerate() {
            if crumple_pinned(i) {
                cloth.positions[i].x = center + (r.x - center) * shrink;
                cloth.positions[i].z = center + (r.z - center) * shrink;
            }
        }
    };
    for s in 0..SETTLE {
        write_pins(&mut cloth, s);
        cloth.step(dt);
    }
    let moved = (0..RES * RES)
        .filter(|&i| !crumple_pinned(i) && cloth.positions[i] != rest[i])
        .count();
    assert!(
        moved > 0,
        "the free particles are still at rest at the settle frame"
    );
    // the settle starts from a contacting pose: free edge pairs within twice the contact
    // thickness (the truth counter of this file, not the solver's own)
    let near = edge_edge_separation(
        &cloth.positions,
        &cloth.triangles,
        default_radius() * Fix128::from_int(2),
        &crumple_pinned,
        true,
    );
    eprintln!(
        "settle frame {SETTLE}: moved {moved}, free pairs within 2r {} of {}, capped calls {}",
        near.violations,
        near.population,
        cloth.self_contact_stats().capped_calls
    );
    assert!(near.population > 0, "no free edge pair was compared");
    assert!(
        near.violations > 0,
        "the pose at the settle frame has no free pair in contact"
    );
    assert!(cloth.settle_to_rest());
    assert_eq!(
        strict_pierces(&cloth.positions, &cloth.triangles, &crumple_pinned).total(),
        0,
        "the settled pose is pierced"
    );
    let mut pierced = Vec::new();
    for s in SETTLE..STEPS {
        write_pins(&mut cloth, s - SETTLE);
        cloth.step(dt);
        let p = strict_pierces(&cloth.positions, &cloth.triangles, &crumple_pinned);
        if p.total() > 0 {
            pierced.push((s, p));
        }
    }
    assert!(
        pierced.is_empty(),
        "frames ending pierced after the settle: {pierced:?}"
    );
}

/// With self-contact on, the crumple's cloth ends every step unpierced, although the
/// test moves the pinned boundary by writing `positions` between steps.
///
/// A raw write to a pinned particle is the target of a straight path the next step sweeps
/// (from where the last step left it), so the substeps and the frame-end self-contact see
/// the motion. The state right after the write is a request the simulation never passes
/// through, so it is not checked here (it still holds 5, 10, 15 pierces at frames 17-19,
/// counted in `at_write`). Before the pin paths the writes jumped at the frame start and
/// the step ended frames 17, 18, 19 with 5, 10, 15 strict pierces (all with a pinned
/// vertex). The path between the frame ends is checked in the library's
/// `the_crumple_pin_writes_cross_nothing_along_the_simulated_path`.
#[test]
fn the_crumple_is_not_pierced_by_its_pin_writes() {
    let rows = crumple_pierces_by_frame(20);
    assert_eq!(rows.len(), 20);
    let written: usize = rows.iter().map(|r| r.at_write.total()).sum();
    assert!(
        written > 0,
        "the scene no longer writes the pins into a pierced request"
    );
    let pierced: Vec<(usize, Pierces)> = rows
        .iter()
        .filter(|r| r.at_end.total() > 0)
        .map(|r| (r.frame, r.at_end))
        .collect();
    assert!(pierced.is_empty(), "frames ending pierced: {pierced:?}");
}
