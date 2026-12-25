# Temporary: moves the pin behind a feature and the identifier with it. Not for main. usage: <repo> <new value>
import hashlib, pathlib, re, struct, sys
R = pathlib.Path(sys.argv[1]); VALUE = sys.argv[2]; assert re.fullmatch('[0-9a-f]{64}', VALUE)
WAS = 'f4fa6abc48f8652652a0d940c35c3d9580713d8fbe55d79a65d67aae97e25ae4'
OLD = '0d5190c78f941eb697bce7d4be9688ee9256c358a72bc14cd7526e0d09862f09'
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
    peers, n = table('PHYSICS_PEER_IDS'); assert n == len(peers) == 2
    out += [(a.encode(), bytes.fromhex(b)) for a, b in peers]
    h = hashlib.sha256()
    for a, b in sorted(out): h.update(struct.pack('>I', len(a)) + a + b)
    return h.hexdigest()
s = rd('src/semantics.rs'); assert fold(s) == OLD, fold(s)
assert s.count(WAS) == 1; s = s.replace(WAS, VALUE); NEW = fold(s); print('new', NEW)
assert s.count(OLD) == 3; s = s.replace(OLD, NEW); wr('src/semantics.rs', s)
sub('tests/determinism_law_outputs.rs', [(WAS, VALUE, 1)])
for p in ('src/law_id.rs', 'crates/alice-physics/tests/facade_identity.rs'): sub(p, [(OLD, NEW, 1)])
call = 'fold_without('
sub('tests/physics_semantics_id.rs', [(OLD, NEW, 1),
('''/// The entries without the pins added since fold to the identifiers 8.0.0, 8.1.0 and 8.2.0
/// stamped: every other pinned path steps to the bits it had there
fn fold_without(left_out: &[&str]) -> String {
    let all = all_entries();
    let before: Vec<_> = all
        .iter()
        .filter(|(n, _)| !left_out.contains(&n.as_str()))
        .cloned()
        .collect();
''', f'''/// The pin that 9.0.0 moved, with its value in 8.0.0, 8.1.0 and 8.2.0: a solid in a block of
/// water, where those builds missed pairs of particles
const MOVED_IN_9_0_0: (&str, &str) = (
    "law output: binding_api",
    "{WAS}",
);

/// The entries without the pins added since, and with the one moved pin put back, fold to the
/// identifiers 8.0.0, 8.1.0 and 8.2.0 stamped: every other pinned path steps to the bits it had
/// there
fn fold_without(left_out: &[&str]) -> String {{
    let all = all_entries();
    let mut before: Vec<_> = all
        .iter()
        .filter(|(n, _)| !left_out.contains(&n.as_str()))
        .cloned()
        .collect();
    let (name, was) = MOVED_IN_9_0_0;
    let moved: Vec<_> = before.iter_mut().filter(|(n, _)| n == name).collect();
    assert_eq!(moved.len(), 1, "one entry is {{name}}");
    for entry in moved {{
        assert_ne!(entry.1, unhex32(was), "{{name}} did not move");
        entry.1 = unhex32(was);
    }}
''', 1)])
a = f"{OLD[:8]}... with the pin fluid pair balance added ("
sub('alice-law-conformance.toml', [(a, f"{NEW[:8]}... with the pin fluid pair balance added and the pin law output: binding_api moved (", 1)])
t = rd('CHANGELOG.md')
a = f"`{OLD[:8]}…` に動く (`{OLD}`) 他の pin は動かない "
assert t.count(a) == 1
t = t.replace(a, f"`{NEW[:8]}…` に動く (`{NEW}`) 水の塊に入れた体の pin 'law output: binding_api' (`tests/determinism_law_outputs.rs::law_output_binding_api`、feature `wasm`) も `{WAS[:8]}…` → `{VALUE[:8]}…` に動く これまでの build がこの場面で組を見落としていた ")
t = t.replace("を足したので `PHYSICS_SEMANTICS_ID` が `40110118…` → `" + NEW[:8], "を足し、下の pin が 1 つ動くので `PHYSICS_SEMANTICS_ID` が `40110118…` → `" + NEW[:8])
wr('CHANGELOG.md', t)
