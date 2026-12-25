# Temporary: pins the new scene and moves the identifier. Not for main.
import hashlib, pathlib, re, struct, sys
R = pathlib.Path(sys.argv[1]); OLD = '40110118b5361f4f7a49fb9c8b1b46df78282ee1a0bbd0b2ad059db0d1123cf5'
rd = lambda p: (R / p).read_text(encoding='utf-8')
def wr(p, t): (R / p).write_text(t, encoding='utf-8')
def sub(p, pairs):
    t = rd(p)
    for a, b, n in pairs:
        assert t.count(a) == n, (p, t.count(a), a)
        t = t.replace(a, b)
    wr(p, t)
def fold(t):
    code = re.sub(r'//[^\n]*', '', t)
    def table(name):
        i = code.index(f'{name}: '); i = code.index('= &[', i); j = code.index('\n];', i)
        return re.findall(r'\(\s*"([^"]+)",\s*hex32\(\s*"([0-9a-f]{64})",?\s*\),?\s*\)', code[i:j]), code[i:j].count('hex32(')
    out = []
    for name, pre in (('PHYSICS_SEMANTICS_PINS', ''), ('DET_MATH_PINS', 'det-math ')):
        rows, n = table(name); assert rows and len(rows) == n, (name, len(rows), n)
        out += [((pre + a).encode(), bytes.fromhex(b)) for a, b in rows]
    peers, n = table('PHYSICS_PEER_IDS'); assert n == len(peers) == 2 and code.count('PHYSICS_PEER_IDS[') >= 2
    out += [(a.encode(), bytes.fromhex(b)) for a, b in peers]
    h = hashlib.sha256()
    for a, b in sorted(out): h.update(struct.pack('>I', len(a)) + a + b)
    return h.hexdigest()

digest = re.search(r'const PAIR_DIGEST: &str =\s*"([0-9a-f]{64})"', rd('tests/analytic_fluid_pair_balance.rs'))[1]
assert digest != '0' * 64
s = rd('src/semantics.rs'); assert fold(s) == OLD, fold(s)
def one(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one('''        hex32("e8248d7f1ffd0362c6f50b020eeb61a389bb3793df3c7f6b40dd3ce53828f61f"),
    ),
''', f'''        hex32("e8248d7f1ffd0362c6f50b020eeb61a389bb3793df3c7f6b40dd3ce53828f61f"),
    ),
    // steps in which a neighbour grid built too early, or a search from outside a periodic
    // range, misses a pair of the particle fluid: the viscosity, the cohesion, the vorticity
    (
        "fluid pair balance",
        hex32("{digest}"),
    ),
''')
NEW = fold(s); print('new', NEW); s = s.replace(OLD, NEW)
i = s.index("/// to that release's own steps). It lists two:"); j = s.index("/// Why each older identifier is not listed:\n///\n")
s = s[:i] + "/// to that release's own steps). It lists none.\n///\n" + s[j:]
one("/// Why each older identifier is not listed:\n///\n", '''/// Why each older identifier is not listed:
///
/// * `40110118…`, `bdb72ddc…` and `b79b260a…`, the identifiers of 8.2.0, 8.1.0 and 8.0.0: the
///   viscosity, the cohesion and the vorticity of the particle fluid read a neighbour grid built
///   after the last thing that moves a particle now, and a particle outside a periodic range
///   looks for its neighbours from its place inside it. A step in which those builds missed a
///   pair (`tests/analytic_fluid_pair_balance.rs`) gives other bits here, so a stored world of
///   theirs is refused (`tests/world_snapshot_xv_b79b260a.rs`). Until then the two older ones
///   were listed: friction and hanging drops had moved no other pin.
''')
k = s.index('pub const PREVIOUS_PHYSICS_SEMANTICS_IDS: &[[u8; 32]] = &['); e = s.index('\n];', k) + 3
s = s[:k] + 'pub const PREVIOUS_PHYSICS_SEMANTICS_IDS: &[[u8; 32]] = &[];' + s[e:]
wr('src/semantics.rs', s)
sub('src/law_id.rs', [(OLD, NEW, 1)])
sub('crates/alice-physics/tests/facade_identity.rs', [(OLD, NEW, 1)])
s = rd('tests/physics_semantics_id.rs')
one(f'const PINNED_ID_HEX: &str = "{OLD}";', f'const PINNED_ID_HEX: &str = "{NEW}";')
one('    ("fluid friction", Since::FunctionPins),\n', '    ("fluid friction", Since::FunctionPins),\n    ("fluid pair balance", Since::FunctionPins),\n')
i = s.index('/// The earlier identifiers a cross-version oracle covers:'); j = s.index('/// Why `test` (`<file>::<fn>`) is not a test that runs')
s = s[:i] + f'''/// The earlier identifiers a cross-version oracle covers: `(identifier, the test that restores a
/// snapshot written by that release and steps it to the release's own bits)`, one row for each
/// entry of `PREVIOUS_PHYSICS_SEMANTICS_IDS` and none for an identifier that left it. None now
const COVERED_BY_A_CROSS_VERSION_ORACLE: &[(&str, &str)] = &[];

/// Identifiers that had a row above and left it: `(identifier, the test that restores a state
/// under it and is refused)`
const LEFT_THE_LIST: &[(&str, &str)] = &[
    (
        "88cf6f85f1943db5d348d22275e4962602082837a0213c4ca3219d105e1fe7a6",
        "tests/world_snapshot_xv_88cf6f85.rs::the_first_fixture_is_refused_every_way",
    ),
    (
        "b79b260a0c9a76918559f1c127659ac09c7d2f3d9624823b90ebfd45226dadb1",
        "tests/world_snapshot_xv_b79b260a.rs::a_state_of_8_0_0_is_refused",
    ),
    (
        "bdb72ddc774273be6501aed90203551c878972b8f558e7db7caf2a88ff948089",
        "tests/world_snapshot_xv_b79b260a.rs::a_state_of_8_1_0_is_refused",
    ),
    (
        "{OLD}",
        "tests/world_snapshot_xv_b79b260a.rs::a_state_under_the_identifier_of_8_2_0_is_refused",
    ),
];

''' + s[j:]
one('''    let mut out = Vec::new();
    if listed.is_empty() && rows.is_empty() {
        out.push("nothing to compare: no earlier identifier and no row".to_string());
    }
''', '''    let mut out = Vec::new();
''')
one('    assert_eq!(count(&[], &[]), 1, "nothing compared");\n', '''    assert_eq!(count(&[], &[]), 0, "a list without entries needs no row");
''')
one('''/// Every earlier identifier this build accepts has a row, and the row names a test that exists
''', '''/// Every earlier identifier this build accepts has a row, and the row names a test that exists.
/// The list may hold none, so the identifiers that left it are looked at too
''')
one('''        Vec::<String>::new()
    );

    // the check itself: an invented name, a row missing, a row left over, a test that does not
    // run, and nothing to compare are each reported
''', '''        Vec::<String>::new()
    );
    let left: Vec<[u8; 32]> = LEFT_THE_LIST.iter().map(|(h, _)| unhex32(h)).collect();
    assert_eq!(left.len(), 4);
    assert_eq!(
        oracle_problems(&left, LEFT_THE_LIST, on_disk),
        Vec::<String>::new()
    );
    for id in left {
        assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&id), "{}", hex(&id));
    }

    // the check itself: an invented name, a row missing, a row left over and a test that does not
    // run are each reported
''')
i = s.index('/// The fluid friction and the held drops are the only pins between 8.0.0'); j = s.index('fn fold_without(')
s = s[:i] + '''/// The entries without the pins added since fold to the identifiers 8.0.0, 8.1.0 and 8.2.0
/// stamped: every other pinned path steps to the bits it had there
''' + s[j:]
one('fold_without(&["fluid friction", "held drops"])', 'fold_without(&["fluid friction", "held drops", "fluid pair balance"])')
one('fold_without(&["held drops"])', 'fold_without(&["held drops", "fluid pair balance"])')
one('''/// Stepping paths pinned after the 3.x releases''', f'''#[test]
fn the_pins_without_the_fluid_pair_balance_fold_to_the_identifier_of_8_2_0() {{
    assert_eq!(
        fold_without(&["fluid pair balance"]),
        "{OLD}"
    );
}}

/// Stepping paths pinned after the 3.x releases''')
wr('tests/physics_semantics_id.rs', s)
sub('tests/determinism_golden_coverage.rs', [
    ('''        "determinism_fluid_friction",
        "",
    ),
''', '''        "determinism_fluid_friction",
        "",
    ),
    (
        "fluid pair balance",
        "analytic_fluid_pair_balance.rs",
        "steps_with_pairs_that_were_missed_are_pinned",
        "",
    ),
''', 1),
    ('    ("fluid friction", &["set_body_friction("], 1),\n', '''    ("fluid friction", &["set_body_friction("], 1),
    // the particle fluid's stages on pairs moved apart after the constraint and over a period
    (
        "fluid pair balance",
        &["with_sdf_body(", "PeriodicAxis::new("],
        1,
    ),
''', 1)])
for p in ('Cargo.toml', 'crates/alice-physics/Cargo.toml', 'README.md', 'README_JP.md', 'web/package.json', 'web/package-lock.json', 'unreal-plugin/AlicePhysics.uplugin', 'Cargo.lock', 'consumers/no_std/Cargo.lock', 'scripts/lazy-link-probe/Cargo.lock', 'fuzz/Cargo.lock'):
    t = rd(p); assert '8.2.0' in t; wr(p, t.replace('8.2.0', '9.0.0'))
t = rd('alice-law-conformance.toml'); a = '(src/semantics.rs, 40110118... with the pin held drops added (a new step of the particle system, no older output changed); '; assert t.count(a) == 1
t = t.replace(a, f'(src/semantics.rs, {NEW[:8]}... with the pin fluid pair balance added (the viscosity, the cohesion and the vorticity of the particle fluid find every pair from both sides: steps in which a pair was missed changed); 40110118... before it, with the pin held drops added (a new step of the particle system, no older output changed); ')
a = 'bdb72ddc... and b79b260a... are listed in PREVIOUS: tests/world_snapshot_xv_b79b260a.rs steps states written by 8.1.0 and 8.0.0 to the bits of those builds; '; assert t.count(a) == 1
t = t.replace(a, 'these two and b79b260a... are not listed in PREVIOUS since the fluid stepping changed: tests/world_snapshot_xv_b79b260a.rs checks that states written by 8.1.0 and 8.0.0 are refused; '); a = "PREVIOUS_PHYSICS_SEMANTICS_IDS holds only e90000da... (the identifier with alice-det-math 0.5.2 at 2d01c63f folded whole; no stepping pin moved, only the det-math entries and the peer identifiers did): tests/world_snapshot_xv_e90000da.rs is its cross-version oracle (a snapshot written by that build, restored and stepped 40 times here, byte-equal to that build's own steps), listed in COVERED_BY_A_CROSS_VERSION_ORACLE; 88cf6f85... and 31eb4ab8... are not listed since the stepping changed after them."; assert t.count(a) == 1
t = t.replace(a, "PREVIOUS_PHYSICS_SEMANTICS_IDS is empty: an entry needs a row in COVERED_BY_A_CROSS_VERSION_ORACLE (a snapshot written by that build, restored and stepped here, byte-equal to that build's own steps); 88cf6f85..., 31eb4ab8..., e90000da... and the identifiers of 8.0.0, 8.1.0 and 8.2.0 are not listed since the stepping changed after them (LEFT_THE_LIST names the refusal tests).")
a = 'kept in PREVIOUS_PHYSICS_SEMANTICS_IDS with the cross-version oracle tests/world_snapshot_xv_e90000da.rs'; assert t.count(a) == 1
t = t.replace(a, 'once kept in PREVIOUS_PHYSICS_SEMANTICS_IDS (tests/world_snapshot_xv_e90000da.rs, its files are refused now)')
wr('alice-law-conformance.toml', t)
t = rd('scripts/id_move.toml'); t, n = re.subn(r'previous-tests = \[[^\n]*\n', '', t); assert n == 1; wr('scripts/id_move.toml', t)
sub('tests/world_snapshot_previous_semantics.rs', [('''//! (The list holds the identifiers of 8.0.0 and 8.1.0, `b79b260a…` and `bdb72ddc…`; see
//! `tests/world_snapshot_xv_b79b260a.rs`.)
''', '''//! (The list is empty: the identifiers it held later, `88cf6f85…` and those of 8.0.0 and 8.1.0,
//! left it when the stepping changed; see `tests/world_snapshot_xv_88cf6f85.rs` and
//! `tests/world_snapshot_xv_b79b260a.rs`.)
''', 1)])
sub('src/fluid.rs', [('''//! - cost of the last build and of the shift, together, counted in instructions a step on
//!   scenes without a solid, gravity, cohesion or vorticity (one substep; 1 / 4 / 10
//!   iterations): 250 particles in one piece +1.0 to +2.3 / +0.3 to +0.4 / -0.1 to 0.0 %,
//!   2,000 particles 0.6 to 1.4 % less than before; 250 particles standing 4 spacings apart +51 to +54 /
//!   +16 to +18 / +7 to +8 %, because a build costs the number of cells beside the number of
//!   particles and the rest of their step is small. More substeps were not counted.
''', '''//! - cost of the last build and of the shift, together, against a step without them, counted in
//!   instructions on scenes without a solid and without gravity, one substep a step, with none,
//!   one and three periodic axes. A body in one piece, viscosity alone, at 1 / 4 / 10 iterations:
//!   250 particles +1.0 to +2.3 / +0.3 to +0.4 / -0.1 to 0.0 %, 2,000 particles 0.6 to 1.4 %
//!   less. The same bodies at 4 iterations with cohesion or vorticity: 0.2 to 1.7 % less.
//!   250 particles spread out, 4 spacings apart, viscosity alone: +51 to +54 / +16 to +18 /
//!   +7 to +8 %, because a build costs the number of cells beside the number of particles and
//!   the rest of their step is small. Not counted: more than one substep, particles 10 spacings
//!   apart, and time.
''', 1)])
t = rd('CHANGELOG.md').split('\n')
j = [k for k, l in enumerate(t) if l.startswith('- 版を 8.2.0 にした')]; assert len(j) == 1; t[j[0]] = t[j[0]].replace('8.2.0', '9.0.0')
n = 0
for k, l in enumerate(t):
    for x in ('`bdb72ddc…` (8.1.0) と `b79b260a…` (8.0.0) で保存した状態は読める', '`b79b260a…` (8.0.0) で保存した状態は読める'):
        if l.count(x) == 1:
            t[k] = l.replace(x, x[:-3] + 'この変更だけなら読める (上の流体の組の修正の後は読まない)'); n += 1; break
assert n == 2, n
i = t.index('### Added')
new = f'''### Fixed
- **Breaking:** 粒子の流体 (`fluid::Fluid`) の粘性・凝集・渦の段が、近い 2 粒の組を片側からしか見ないことがあったのを直す 近傍の格子を、粒を動かす最後の処理 (密度の拘束・物との接触・摩擦・水槽) の後に作り直す 3 つの段の係数がすべて 0 なら作らない 粘性と凝集は速度の合計を丸め (1 成分あたり粒の数 × 2⁻⁶⁴ m/s) まで保つ
- **Breaking:** 周期の軸 (`FluidConfig::periodic`) で範囲の外に一時的に立つ粒は、範囲の中へ周期の整数倍だけ戻した場所から近傍を探す 密度と上の 3 つの段に効く
  - 試験 `tests/analytic_fluid_pair_balance.rs` は全ての組の和 (格子なし、f64) と比べる 費用は `fluid` の MODEL に書いた (一かたまりの体は 4 回反復で増えないか +0.4 % まで、離れて散った粒は 4 間隔で +16〜18 %)
  - semantics id moved: pin 'fluid pair balance' (`{digest[:8]}…`、`tests/analytic_fluid_pair_balance.rs::steps_with_pairs_that_were_missed_are_pinned`) を足したので `PHYSICS_SEMANTICS_ID` が `40110118…` → `{NEW[:8]}…` に動く (`{NEW}`) 他の pin は動かない 組を見落とす step の bit が変わるので `40110118…`・`bdb72ddc…` (8.1.0)・`b79b260a…` (8.0.0) で保存した状態は読まない (`tests/world_snapshot_xv_b79b260a.rs`) `PREVIOUS_PHYSICS_SEMANTICS_IDS` は空になる
'''.split('\n')
t[i:i] = new
wr('CHANGELOG.md', '\n'.join(t))
