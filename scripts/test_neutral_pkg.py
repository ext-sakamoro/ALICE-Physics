#!/usr/bin/env python3
"""Tests of scripts/neutral_pkg.py and scripts/neutral_leak_check.py (python3 scripts/test_neutral_pkg.py)

A made-up engine name stands in for the real one: it is planted in every place a name can
reach a package (the wasm export names, the glue's class and method names, a source path and
a home path in the wasm data, a panic location string, an error message, the custom sections
`name` and `producers`, a comment in the glue). The neutral package must hold none of them,
the leak check must find each of them in the input, and the same inputs give the same bytes.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


npk = load("neutral_pkg")
nlc = load("neutral_leak_check")

ENGINE = "Zorblat"  # made up; stands in for the engine's name
USER = "quuxuser"  # made up; stands in for a home directory's owner
KEY = b"0123456789abcdef0123456789abcdef-test-only"


def section(sid: int, payload: bytes) -> bytes:
    return bytes([sid]) + npk.enc_uleb(len(payload)) + payload


def custom(name: str, body: bytes) -> bytes:
    n = name.encode()
    return section(0, npk.enc_uleb(len(n)) + n + body)


def module() -> bytes:
    exports = npk.enc_exports([
        ("memory", 2, 0),
        ("zorblatworld_new", 0, 0),
        ("zorblatworld_addFrobBody", 0, 1),
        ("zorblatVersion", 0, 2),
        ("__wbg_zorblatworld_free", 0, 3),
        ("__wbindgen_malloc", 0, 4),
    ])
    data = (b"\x01\x00\x0b"  # one active segment (flags 0 would need an offset expr; passive = 1)
            + npk.enc_uleb(0)
            + b"/Users/" + USER.encode() + b"/.rustup/toolchains/x/lib/rustlib/src/rust/library/core/src/fmt/mod.rs"
            + b"\0src/frob_quux.rs\0assertion failed: zorblat index\0" + ENGINE.encode() + b"Error: bad\0kept text\0")
    # rebuild the data payload: a vec of 1 passive segment holding the bytes above
    blob = data[3 + 1:]
    data_payload = npk.enc_uleb(1) + b"\x01" + npk.enc_uleb(len(blob)) + blob
    return (b"\0asm\x01\0\0\0" + section(7, exports) + section(11, data_payload)
            + custom("name", b"\x00\x05" + ENGINE.encode()) + custom("producers", b"rustc " + ENGINE.encode()))


JS = """/** The Zorblat engine. */
export class ZorblatWorld {
    free() { wasm.__wbg_zorblatworld_free(this.__wbg_ptr); }
    static new() { return wasm.zorblatworld_new(); }
    /** add a body */
    addFrobBody(x) { return wasm.zorblatworld_addFrobBody(this.__wbg_ptr, x); }
}
export function zorblatVersion() { return wasm.zorblatVersion(); }
// load
const url = new URL('p_bg.wasm', import.meta.url);
"""
DTS = """/** The Zorblat engine. */
export class ZorblatWorld {
  free(): void;
  static new(): ZorblatWorld;
  addFrobBody(x: number): number;
}
export function zorblatVersion(): string;
"""


def package(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "p_bg.wasm").write_bytes(module())
    (d / "p.js").write_text(JS)
    (d / "p.d.ts").write_text(DTS)
    return d


def run_check(tokens: list[str], *paths: Path) -> tuple[int, str]:
    t = Path(tempfile.mkdtemp()) / "tokens.json"
    t.write_text(json.dumps(tokens))
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = nlc.main(["--tokens", str(t), *map(str, paths)])
    return code, out.getvalue() + err.getvalue()


def made_up_tokens(result_tokens: dict) -> dict:
    extra = [ENGINE.lower(), USER, "rustup", "frob_quux.rs", "mod.rs"]
    ins = sorted(set(result_tokens["insensitive"]) | {hashlib.sha256(t.encode()).hexdigest() for t in extra})
    return {"insensitive": ins, "sensitive": result_tokens["sensitive"]}


class NeutralPackage(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.src = package(root / "in")
        self.out = root / "out"
        self.r = npk.process(self.src, self.out, KEY, [ENGINE], [USER, "rustup", "frob_quux.rs", "mod.rs"])
        self.tokens = made_up_tokens(self.r["tokens"])

    def test_the_output_is_four_hash_named_files(self):
        names = sorted(p.name for p in self.out.iterdir())
        base = self.r["base"]
        self.assertRegex(base, r"^p-[0-9a-f]{12}$")
        self.assertEqual(names, [f"{base}.d.ts", f"{base}.js", f"{base}.manifest.json", f"{base}.wasm"])
        wasm = (self.out / f"{base}.wasm").read_bytes()
        self.assertEqual(base[2:], hashlib.sha256(wasm).hexdigest()[:12])
        self.assertIn(f"{base}.wasm", (self.out / f"{base}.js").read_text())

    def test_the_leak_check_finds_every_planted_form_in_the_input(self):
        code, out = run_check(self.tokens, self.src)
        self.assertEqual(code, 1, out)
        # each kind of place is found: the glue (class, method, comment), the wasm (exports, paths, message)
        self.assertIn("p.js", out)
        self.assertIn("p.d.ts", out)
        self.assertIn("p_bg.wasm", out)

    def test_the_neutral_package_holds_none_of_them(self):
        code, out = run_check(self.tokens, self.out)
        self.assertEqual(code, 0, out)
        wasm = next(self.out.glob("*.wasm")).read_bytes()
        for planted in (b"zorblat", b"Zorblat", USER.encode(), b".rs", b"rustup", b"name", b"producers"):
            self.assertNotIn(planted, wasm.lower() if planted.islower() else wasm, planted)
        self.assertIn(b"kept text", wasm)  # data that names nothing is untouched

    def test_offsets_do_not_move_and_sections_are_dropped(self):
        before = dict((sid, p) for sid, p in npk.sections(module()) if sid == 11)
        after = dict((sid, p) for sid, p in npk.sections(next(self.out.glob("*.wasm")).read_bytes()) if sid == 11)
        self.assertEqual(len(before[11]), len(after[11]))
        self.assertEqual([sid for sid, _ in npk.sections(next(self.out.glob("*.wasm")).read_bytes())], [7, 11])

    def test_every_exported_identifier_is_renamed_consistently(self):
        js = next(self.out.glob("*.js")).read_text()
        dts = next(self.out.glob("*.d.ts")).read_text()
        m = self.r["mapping"]
        for name in ("ZorblatWorld", "addFrobBody", "zorblatVersion", "zorblatworld_addFrobBody", "__wbg_zorblatworld_free"):
            self.assertIn(name, m)
            self.assertRegex(m[name], r"^n[0-9a-f]{10}$")
        self.assertIn(m["addFrobBody"], dts)
        self.assertIn(f"wasm.{m['zorblatworld_addFrobBody']}(", js)
        exp = [n for n, _, _ in npk.exports(next(p for s, p in npk.sections(next(self.out.glob('*.wasm')).read_bytes()) if s == 7))]
        self.assertIn(m["zorblatworld_addFrobBody"], exp)
        self.assertIn("memory", exp)
        self.assertIn("__wbindgen_malloc", exp)
        self.assertNotIn("/*", js)

    def test_the_same_inputs_give_the_same_bytes_and_another_key_other_names(self):
        again = Path(tempfile.mkdtemp())
        r2 = npk.process(self.src, again, KEY, [ENGINE], [])
        self.assertEqual(r2["base"], self.r["base"])
        for f in self.out.iterdir():
            self.assertEqual(f.read_bytes(), (again / f.name).read_bytes(), f.name)
        r3 = npk.process(self.src, Path(tempfile.mkdtemp()), KEY + b"x", [ENGINE], [])
        self.assertNotEqual(r3["mapping"]["ZorblatWorld"], self.r["mapping"]["ZorblatWorld"])

    def test_the_name_map_is_private(self):
        p = Path(tempfile.mkdtemp()) / "sub" / "map.json"
        p.parent.mkdir()
        p.write_text("{}")
        p.chmod(0o644)
        npk.write_private(p, {"a": "n0"})
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        self.assertEqual(json.loads(p.read_text()), {"a": "n0"})

    def test_no_key_is_an_input_error(self):
        with self.assertRaises(npk.InputError):
            npk.keychain_key("no-such-service-for-a-test", "none")


class LeakCheck(unittest.TestCase):
    def test_each_form_of_a_token_is_found(self):
        d = Path(tempfile.mkdtemp())
        tokens = [hashlib.sha256(b"zorblat").hexdigest()]
        for text in ("x = zorblatVersion()", "ZORBLAT", "a_zorblat_b", "/srv/zorblat/src/a.rs", "init.zorblat",
                     "theZorblatWorld"):
            (d / "f.txt").write_text(text)
            code, out = run_check(tokens, d)
            self.assertEqual(code, 1, (text, out))
            self.assertNotIn("zorblat", out.lower())  # a finding never prints the token

    def test_a_binary_file_is_read_by_its_printable_runs(self):
        d = Path(tempfile.mkdtemp())
        (d / "m.wasm").write_bytes(b"\0\xff\x01xxzorblat_index\0\x80")
        self.assertEqual(run_check([hashlib.sha256(b"zorblat").hexdigest()], d)[0], 1)

    def test_a_clean_file_passes_and_nothing_compared_exits_2(self):
        d = Path(tempfile.mkdtemp())
        (d / "f.txt").write_text("plain words only")
        tokens = [hashlib.sha256(b"zorblat").hexdigest()]
        self.assertEqual(run_check(tokens, d)[0], 0)
        self.assertEqual(run_check(tokens, Path(tempfile.mkdtemp()))[0], 2)  # no file
        self.assertEqual(run_check([], d)[0], 2)  # no token
        self.assertEqual(run_check(["not-a-hash"], d)[0], 2)

    def test_a_malformed_token_set_exits_2(self):
        d = Path(tempfile.mkdtemp())
        (d / "f.txt").write_text("plain words only")
        for bad in ([["x"]], 5, {"insensitive": 5}, {"insensitive": [], "sensitive": [1]}):
            self.assertEqual(run_check(bad, d)[0], 2, bad)
        t = Path(tempfile.mkdtemp()) / "tokens.json"
        t.write_text("{not json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(nlc.main(["--tokens", str(t), str(d)]), 2)


class DataLiterals(unittest.TestCase):
    """an engine identifier overwritten in the wasm data must not be a string the source uses,
    unless reviewed, and never one that is hashed"""

    SOURCES = {
        "src/scene.rs": 'let a = read(obj, "frob_index")?;\n',
        "src/law.rs": 'let id = law_id_of("frob_tag");\n',
    }

    def test_a_reviewed_literal_and_a_derived_name_pass(self):
        r = npk.check_data_literals(["frob_index", "FrobOutOfRange"], self.SOURCES, {("frob_index", "src/scene.rs")})
        self.assertEqual(r, {"checked": 2, "literals": 1})

    def test_an_unreviewed_literal_stops(self):
        with self.assertRaisesRegex(npk.CheckError, "not on the reviewed list"):
            npk.check_data_literals(["frob_index"], self.SOURCES, {("other_name", "src/x.rs")} | set())

    def test_a_hashed_literal_stops_even_when_reviewed(self):
        with self.assertRaisesRegex(npk.CheckError, "reaches a hash"):
            npk.check_data_literals(["frob_tag"], self.SOURCES, {("frob_tag", "src/law.rs")})

    def test_a_stale_reviewed_line_stops(self):
        with self.assertRaisesRegex(npk.CheckError, "stale"):
            npk.check_data_literals(["frob_index"], self.SOURCES,
                                    {("frob_index", "src/scene.rs"), ("frob_gone", "src/scene.rs")})

    def test_an_identifier_inside_a_longer_literal_counts(self):
        sources = {"src/law.rs": 'h.update(b"world/frob_key/v1");\n'}
        with self.assertRaisesRegex(npk.CheckError, "not on the reviewed list"):
            npk.check_data_literals(["frob_key"], sources, {("x_y", "src/x.rs")})
        with self.assertRaisesRegex(npk.CheckError, "reaches a hash at line 1"):
            npk.check_data_literals(["frob_key"], sources, {("frob_key", "src/law.rs")})

    def test_a_bound_literal_hashed_on_another_line_stops(self):
        sources = {"src/law.rs": 'const TAG: &str = "frob_tag";\nfn id() -> u64 { law_id_of(TAG) }\n'}
        with self.assertRaisesRegex(npk.CheckError, "reaches a hash at line 2"):
            npk.check_data_literals(["frob_tag"], sources, {("frob_tag", "src/law.rs")})
        labelled = {"src/x.rs": 'const S: &str = "frob_tag";\nlet n = r.len(S, 8)?;\n'}
        self.assertEqual(npk.check_data_literals(["frob_tag"], labelled, {("frob_tag", "src/x.rs")}),
                         {"checked": 1, "literals": 1})

    def test_each_binding_form_and_hash_word_is_seen(self):
        for bind in ('let tag = "frob_tag";', 'static TAG: &str = "frob_tag";', 'let mut tag = "frob_tag";'):
            name = bind.split("=")[0].split()[-1].rstrip(":") if ":" not in bind.split("=")[0] else bind.split(":")[0].split()[-1]
            src = {"src/a.rs": f"{bind}\nlet h = digest_of({name});\n"}
            with self.assertRaisesRegex(npk.CheckError, "reaches a hash at line 2", msg=bind):
                npk.check_data_literals(["frob_tag"], src, {("frob_tag", "src/a.rs")})
        for call in ("hash_of", "law_id", "lawid", "digest", "Sha256::new", "sha3", "checksum", "fingerprint", "blake3",
                     "fnv1a", "crc32", "h.update"):
            src = {"src/a.rs": f'let x = {call}("frob_tag");\n'}
            with self.assertRaisesRegex(npk.CheckError, "reaches a hash", msg=call):
                npk.check_data_literals(["frob_tag"], src, {("frob_tag", "src/a.rs")})

    def test_a_hash_word_inside_the_literal_itself_is_no_hash(self):
        # an error name that contains a hash word, returned as text: nothing hashes it
        src = {"src/e.rs": 'Self::FrobChecksumBad { .. } => "FrobChecksumBad",\n'}
        self.assertEqual(npk.check_data_literals(["FrobChecksumBad"], src, {("FrobChecksumBad", "src/e.rs")}),
                         {"checked": 1, "literals": 1})
        # the same literal handed to a hash on its line still stops
        hashed = {"src/e.rs": 'h.update(b"FrobChecksumBad");\n'}
        with self.assertRaisesRegex(npk.CheckError, "reaches a hash at line 1"):
            npk.check_data_literals(["FrobChecksumBad"], hashed, {("FrobChecksumBad", "src/e.rs")})

    def test_a_literal_in_a_comment_is_no_data_and_a_hash_word_in_a_comment_is_no_call(self):
        src = {"src/e.rs": '/// throws `"FrobChecksumBad"` when the digest differs\nfn f() {}\n'}
        with self.assertRaisesRegex(npk.CheckError, "stale"):
            # listing it is refused: the comment holds no literal of the build
            npk.check_data_literals(["FrobChecksumBad"], src, {("FrobChecksumBad", "src/e.rs")})
        bound = {"src/e.rs": 'const S: &str = "frob_tag";\nlet n = len(S); // not a hash of S\n'}
        self.assertEqual(npk.check_data_literals(["frob_tag"], bound, {("frob_tag", "src/e.rs")}),
                         {"checked": 1, "literals": 1})

    def test_a_list_is_checked_also_when_no_identifier_is_overwritten(self):
        with self.assertRaisesRegex(npk.CheckError, "stale"):
            npk.check_data_literals([], self.SOURCES, {("frob_index", "src/scene.rs")})

    def test_no_source_is_an_input_error(self):
        with self.assertRaises(npk.InputError):
            npk.check_data_literals(["frob_index"], {}, {("frob_index", "src/scene.rs")})

    def test_the_reviewed_list_needs_a_role_and_an_entry(self):
        self.assertEqual(npk.read_reviewed("# c\nfrob_index src/scene.rs json key\n"), {("frob_index", "src/scene.rs")})
        with self.assertRaises(npk.InputError):
            npk.read_reviewed("frob_index src/scene.rs\n")
        with self.assertRaises(npk.InputError):
            npk.read_reviewed("# only a comment\n")

    def test_the_package_refuses_data_identifiers_without_a_review(self):
        root = Path(tempfile.mkdtemp())
        src = package(root / "in")
        with self.assertRaises(npk.InputError):
            npk.process(src, root / "out", KEY, [], [USER], {"ZorblatError"})
        seen = []
        npk.process(src, root / "out2", KEY, [], [USER], {"ZorblatError"}, seen.append)
        self.assertEqual(seen, [["ZorblatError"]])
        seen.clear()
        npk.process(src, root / "out3", KEY, [], [USER], set(), seen.append)
        self.assertEqual(seen, [[]])  # the list is still checked


class CommandLine(unittest.TestCase):
    """main() wires the source check in; the key is replaced by a test key"""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.src = package(self.root / "in")
        (self.root / "repo" / "src").mkdir(parents=True)
        (self.root / "repo" / "src" / "err.rs").write_text('let k = "ZorblatError";\n')
        self.ids = self.root / "api.txt"
        self.ids.write_text("pub enum zorblat_core::ZorblatError\n")
        self.orig = npk.keychain_key
        npk.keychain_key = lambda *a: KEY

    def tearDown(self):
        npk.keychain_key = self.orig

    def main(self, *extra: str) -> int:
        n = len(list(self.root.glob("out*")))
        args = ["--in", str(self.src), "--out", str(self.root / f"out{n}"), "--map", str(self.root / "m" / "map.json"),
                "--tokens", str(self.root / f"t{n}.json"), "--token", USER, "--identifiers", str(self.ids),
                "--crate", "zorblat_core", *extra]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return npk.main(args)

    def test_the_check_runs_from_the_command_line(self):
        listed = self.root / "ok.txt"
        listed.write_text("ZorblatError src/err.rs error kind returned as text\n")
        other = self.root / "other.txt"
        other.write_text("ZorblatOther src/err.rs not this one\n")
        repo = str(self.root / "repo")
        self.assertEqual(self.main("--source-root", repo, "--data-literals", str(listed)), 0)
        self.assertEqual(self.main("--source-root", repo, "--data-literals", str(other)), 1)
        self.assertEqual(self.main("--source-root", repo), 2)  # one without the other
        self.assertEqual(self.main(), 2)  # identifiers in the data and no list
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(self.main("--source-root", str(empty), "--data-literals", str(listed)), 2)


    def test_a_check_build_uses_the_fixed_key_and_never_the_keychain(self):
        def no_keychain(*a):
            raise AssertionError("the Keychain was read for a check build")
        npk.keychain_key = no_keychain
        listed = self.root / "ok.txt"
        listed.write_text("ZorblatError src/err.rs error kind returned as text\n")
        repo = str(self.root / "repo")
        self.assertEqual(self.main("--source-root", repo, "--data-literals", str(listed), "--check-key"), 0)
        self.assertGreaterEqual(len(npk.CHECK_KEY), 32)


class CommittedList(unittest.TestCase):
    """the repository's reviewed list matches its source (each line still names a literal, none hashed)"""

    def test_the_committed_list_matches_the_source(self):
        repo = HERE.parent
        reviewed = npk.read_reviewed((HERE / "neutral_data_literals.txt").read_text(encoding="utf-8"))
        sources = npk.read_sources(repo)
        self.assertGreater(len(sources), 100)
        # the identifiers the list names, as if each were overwritten: no stale line, no hash
        r = npk.check_data_literals(sorted({i for i, _ in reviewed}), sources, reviewed)
        self.assertEqual(r["literals"], len(reviewed))


# where a page reads a word that isn't written at the call: what is handed to `set_name`, or the
# entrance that returns it, and the Rust function whose string literals are the words
WORD_SOURCES = {  # one place, or several where a word is passed on
    "set_name(e.kind()) in restore_world": ("src/solver/world_snapshot.rs", "pub fn kind(&self)"),
    "set_name(why.kind()) in heat_gas": ("src/binding_api.rs", "pub(crate) const fn kind(self)"),
    "returned by gas_stopped": ("src/gas_tube.rs", "pub const fn name(self)"),
    "set_name(why.word()) in heat_atoms": ("src/atom_box.rs", "pub const fn word(self)"),
    "returned by atoms_stopped": ("src/atom_box.rs", "pub const fn name(self)"),
    "set_name(why.word()) in warm_melt": ("src/melting_box.rs", "pub const fn word(self)"),
    "set_name(why.word().unwrap_or(\"range\")) in add_bimetal_strip": ("src/bimetal_strip.rs", "pub const fn word(self) -> Option<"),
    "set_name(why.word()) in strip_changed": ("src/bimetal_strip.rs", "pub const fn word(self) -> &"),
    "set_name(why.word().unwrap_or(\"range\")) in add_river_land": ("src/river_land.rs", "pub const fn word(self) -> Option<"),
    "set_name(why.word()) in land_changed": ("src/river_land.rs", "pub const fn word(self) -> &"),
    "set_name(why.word()) in add_split_block": [("src/binding_api.rs", "pub(crate) fn word(self)"), ("src/split_block.rs", "pub const fn word(self) -> Option<")],
    "set_name(why.word()) in list_split_ball": [("src/binding_api.rs", "pub(crate) const fn word(self)"), ("src/split_block.rs", "pub const fn word(self) -> Option<")],
    "returned by split_ball_place": ("src/split_block/fall.rs", "pub const fn word(self) -> &"),
    "returned by split_ball_outside": ("src/split_block/resident.rs", 'match self {\n            Self::Fast => "fast",'),
    "reason s.refusal.reason.word() in step_error": ("src/split_block/resident.rs", 'match self {\n            Self::Substep => "substep",'),
}
# entrances that return text a page isn't meant to compare: a version, a coded input log
FREE_TEXT = {"alice_physics_version", "to_code"}


def fn_body(code: str, start: int) -> str:
    """the text from `start` to the end of the function's outer braces"""
    depth = 0
    for i in range(code.index("{", start), len(code)):
        depth += {"{": 1, "}": -1}.get(code[i], 0)
        if depth == 0:
            return code[start:i + 1]
    raise AssertionError("a function without an end")


def page_words(entrance: str, read) -> dict[str, str]:
    """every word a page can receive from the browser entrances (the text of src/wasm.rs) as an error's
    name or a returned string, each with where it comes from; what can't be followed is an error"""
    code = re.sub(r"^\s*//.*$", "", entrance.split("#[cfg(test)]\nmod tests")[0], flags=re.M)
    words = {}

    def add(found: list[str], where: str) -> None:
        if not found:
            raise AssertionError(f"{where}: no word found")
        words.update((w, where) for w in found)

    def from_source(where: str) -> None:
        if where not in WORD_SOURCES:
            raise AssertionError(f"{where}: not known where its words come from (WORD_SOURCES)")
        places = WORD_SOURCES[where]
        for path, head in places if isinstance(places, list) else [places]:
            text = read(path)
            if text.count(head) != 1:
                raise AssertionError(f"{path}: {head!r} is there {text.count(head)} times")
            add(re.findall(r'"([^"]+)"', fn_body(text, text.index(head))), where)

    for m in re.finditer(r"\bfn (\w+)[^{;]*\{", code):
        name, body = m.group(1), fn_body(code, m.start())
        returned = re.search(r"\)\s*->\s*([^{]*)\{", m.group(0))
        if returned and re.search(r"\b(String|str)\b", returned.group(1)) and name not in FREE_TEXT:
            from_source(f"returned by {name}")
        for arg in re.findall(r"\.set_name\((.*)\);", body):
            if re.fullmatch(r'"[^"]+"', arg):
                add([arg[1:-1]], name)
            elif re.fullmatch(r"\w+", arg):
                given = re.findall(rf'(?<![.\w]){arg}(?:\s*:[^=;]*)?\s*=(?![=>])\s*([^;]*);', body)
                if any(not re.fullmatch(r'"[^"]+"', g) for g in given):
                    raise AssertionError(f"{name}: {arg} is given something that is no text written there")
                add([g[1:-1] for g in given], name)
            else:
                from_source(f"set_name({arg}) in {name}")
        # a word put on an error under a name of its own
        for key, arg in re.findall(r'\("(\w+)", JsValue::from_str\((.+)\)\),', body):
            from_source(f"{key} {arg} in {name}")
    if len(re.findall(r"\bset_name\(", code)) != len(re.findall(r"\.set_name\(.*\);", code)):
        raise AssertionError("a set_name that isn't one call on one line")
    # the name of a property is no word of an answer
    if len(re.findall(r"\bfrom_str\((?!name\))", code)) != len(re.findall(r'\("\w+", JsValue::from_str\(.+\)\),', code)):
        raise AssertionError("a text handed to the page that isn't followed")
    return words


class PageWords(unittest.TestCase):
    """a page compares the names of refusals as text, and the package overwrites engine names in the text
    of the wasm: a word of the package's own form for such names (`distinctive`) may reach the page as
    something else, so new words are plain (`"drag"`)"""

    # out before this check; they change with the next major version. Lines are only taken away.
    OLD = {
        "BadMagic", "CallbackCountMismatch", "ChecksumMismatch", "ClothConstraintRestNotStored", "DanglingIndex",
        "FieldState", "InvalidValue", "LawIdMismatch", "LegacyDampingNeedsStep", "LegacySleepFramesNeedsStep",
        "ParticipantMismatch", "ParticipantState", "ReservedNotZero", "SdfFieldCountMismatch", "SemanticsMismatch",
        "StepError", "TrailingBytes", "UnsupportedVersion", "WalledQueryRefusal", "WorkRefusal",
    }

    @staticmethod
    def words(entrance: str) -> dict[str, str]:
        return page_words(entrance, lambda p: (HERE.parent / p).read_text(encoding="utf-8"))

    def setUp(self):
        self.entrance = (HERE.parent / "src" / "wasm.rs").read_text(encoding="utf-8")

    def test_no_new_word_has_the_form_the_package_overwrites(self):
        words = self.words(self.entrance)
        self.assertGreater(len(words), len(self.OLD))
        self.assertLessEqual({"drag", "thin", "cold", "strong", "index", "hot", "drift", "small", "miss", "coarse", "shut", "damping", "weak", "held", "pushed", "moved", "through", "short", "substeps", "range"}, set(words))
        self.assertEqual({w for w in words if npk.distinctive(w)}, self.OLD,
                         "a new word must be plain lower case; a word that is gone leaves the list")
        self.assertLessEqual(len(self.OLD), 20, "the list only gets shorter")

    def test_a_word_is_found_in_every_form_it_is_written(self):
        planted = self.entrance.replace('name = "drag";', 'name = "DragRefusal";')
        self.assertIn("DragRefusal", self.words(planted))
        literal = '\nfn planted(e: &js_sys::Error) {\n    e.set_name("TooPlanted");\n}\n'
        self.assertIn("TooPlanted", self.words(literal))

    def test_what_cannot_be_followed_is_an_error(self):
        for code in ("fn a(e: &E) {\n    e.set_name(why.name());\n}\n",
                     "fn b(e: &E, name: &str) {\n    e.set_name(name);\n}\n",
                     'fn h(e: &E) {\n    let mut name = "plain";\n    if e.odd() {\n        name = why.word();\n    }\n    e.set_name(name);\n}\n',
                     "fn c(e: &E) {\n    e.set_name(\n        name,\n    );\n}\n",
                     "pub fn d(&self) -> Option<String> {\n    None\n}\n",
                     'fn f(e: &E) {\n    for (name, value) in [\n        ("why", JsValue::from_str(e.word())),\n    ] {}\n}\n',
                     "fn g(e: &E) -> JsValue {\n    JsValue::from_str(e.word())\n}\n",
                     "pub fn e(&self) -> Result<Option<String>, JsValue> {\n    Ok(None)\n}\n"):
            with self.assertRaises(AssertionError, msg=code):
                self.words(code)


# the input log's names: methods of its own class, not of the world
LOG = ("stepAt", "inputAt", "toCode", "fromCode", "codeHead", "record", "length")


def fake_glue(names: list[str], rename, overrides: dict[str, str] = {}, extra: str = "", module_extra: str = "") -> str:
    """a stand-in for the wasm-bindgen glue with the engine's API (method bodies return values of the
    kind the real API returns); `rename` maps an API name to the name the glue uses"""
    def body(n: str) -> str:
        if n in overrides:
            return overrides[n]
        # a start too small is refused
        if n == "addMeltingBox":
            return 'if (a[12][1] > 0) { const e = new Error("too thin"); e.name = "small"; throw e; } return this.ids++;'
        # a coil too strongly bent is refused
        if n == "addBimetalStrip":
            return 'if (a[3] > 500) { const e = new Error("too bent"); e.name = "bent"; throw e; } return this.ids++;'
        # a land without an open edge is refused
        if n == "addRiverLand":
            return 'if (!a[9].includes(1)) { const e = new Error("no way out"); e.name = "shut"; throw e; } return this.ids++;'
        # a block that would break before it splits is refused
        if n == "addSplitBlock":
            return 'if (a[12] < 1e7) { const e = new Error("too weak"); e.name = "weak"; throw e; } return this.ids++;'
        if n.startswith(("add", "register")):
            return "return this.ids++;"
        if n == "getBodyType":
            return "return 0;"
        if n in ("serializeState",):
            return "return new Uint8Array([1, 2, this.ids]);"
        # the whole-world state follows a step counter, so a digest moves with steps and a restore rewinds it
        if n == "step":
            return ('if (a[0] > 0.03) { const e = new Error("too long"); e.name = "StepError"; e.reason = "substep"; e.block = 0; e.ball = 1; throw e; } '
                    "this.steps = (this.steps || 0) + 1;")
        if n in ("snapshotWorld", "stateDigest"):
            return "return new Uint8Array([7, this.steps || 0]);"
        if n == "lawId":
            return "return new Uint8Array(32).fill(3);"
        if n == "restoreWorld":
            return "this.steps = a[0][1];"
        if n.startswith(("get", "cast", "observe", "raycast", "overlap")) or n == "ropePositions":
            return "return new Float64Array([this.ids, 0.5]);"
        if n == "bodyAxisLock":
            return "return 28;"
        if n == "magnetForceAt":
            return "return new Float64Array([0.25, -1.5, 0]);"
        # the potential energy of an attraction is a number
        if n == "nbodyPotential":
            return "return -0.75;"
        # the cloth exports: a grab gives a handle, the readings arrays, the switches booleans
        if n == "clothGrab":
            return "return this.ids++;"
        if n in ("clothPositions", "clothRestPositions"):
            return "return new Float64Array([this.ids, 0.25, 0.5]);"
        if n == "clothTriangles":
            return "return new Uint32Array([0, 1, 2]);"
        if n in ("clothStateBytes", "clothStateDigest"):
            return "return new Uint8Array([5, this.ids]);"
        if n in ("clothAsleep", "clothMoveGrab", "clothRelease", "clothReleaseWithVelocity"):
            return "return true;"
        if n.endswith("Count"):
            return "return this.ids;"
        # the water exports: a coupling and a decoupling report whether they took, the particles an array
        if n in ("coupleWaterBody", "decoupleWaterBody"):
            return "return true;"
        if n == "fluidPositions":
            return "return new Float64Array([0.05, 0.05, 0.05]);"
        # the film exports: the volume a pour added, the depths, the ledger and the work
        if n == "pourWater":
            return "return 4e-8;"
        if n in ("waterFilmDepths", "waterFilmLedger", "waterFilmWork"):
            return "return new Float64Array([1e-4, 2e-4]);"
        # the smoke exports: whether a source or a puff was taken, the two fields and the ledger
        if n in ("addSmokeSource", "addSmokePuff"):
            return "return true;"
        if n in ("smokeHeat", "smokeSoot", "smokeLedger"):
            return "return new Float64Array([0.5, 0.25]);"
        # the spray exports: the parcels in the air and where the water is
        if n in ("waterSprayParcels", "waterSprayLedger"):
            return "return new Float64Array([3e-4, 4e-4]);"
        # the car exports: whether the driver was taken, and the engine and wheels
        if n == "driveVehicle":
            return "return true;"
        if n == "vehicleState":
            return "return new Float64Array([800, 0, 1, 0.05]);"
        # the wave exports: whether a source was driven, the field and its clock
        if n == "driveWave":
            return "return true;"
        if n in ("waveField", "waveState"):
            return "return new Float64Array([0.25, -0.5]);"
        # the soft block exports: how many vertices a poke met, the vertices and the skin
        if n == "pokeSoftBlock":
            return "return 3;"
        if n == "softBlockPositions":
            return "return new Float64Array([0.1, 0.2, 0.3]);"
        if n == "softBlockSurface":
            return "return new Uint32Array([0, 1, 2]);"
        # the medium exports: its velocity and its momentum
        if n in ("mediumVelocity", "mediumMomentum"):
            return "return new Float64Array([0.5, 0, -0.5]);"
        if n == "setSubsteps":
            return 'if (a[0] === 4) { const e = new Error("too few"); e.name = "drag"; throw e; }'
        # the gas exports: whether a pulse was taken, the gas and its clock
        if n == "heatGas":
            return 'if (a[1] === 99) { const e = new Error("no such cell"); e.name = "cell"; throw e; } return true;'
        # the tube that empties has a body before it in its world, the other one is the first thing added
        if n == "gasStopped":
            return 'return a[0] > 0 ? "cold" : undefined;'
        if n in ("gasTube", "gasState"):
            return "return new Float64Array([1, 0.25, 0.75]);"
        # the atom exports: whether a factor was taken, the places and the clock; the atoms run
        if n == "heatAtoms":
            return 'if (a[1] === 3) { const e = new Error("no such factor"); e.name = "factor"; throw e; } return true;'
        if n == "atomsStopped":
            return "return undefined;"
        if n in ("atomPositions", "atomState"):
            return "return new Float64Array([2, 0.5, 1.5]);"
        # the melting exports: whether warmth was taken, the surface, the cells and the clock
        if n == "warmMelt":
            return 'if (a[1] < 0) { const e = new Error("no cell"); e.name = "miss"; throw e; } return true;'
        if n == "meltSurface":
            return "return { positions: new Float64Array([0, 1, 2]), triangles: new Uint32Array([0, 1, 2]) };"
        if n in ("meltSolid", "meltTemperature", "meltState"):
            return "return new Float64Array([0.5, 1, 0]);"
        # the strip exports: whether warmth and new air were taken, the shape, the heat and the clock
        if n == "warmStrip":
            return 'if (a[1] > 0.5) { const e = new Error("no element"); e.name = "miss"; throw e; } return true;'
        if n == "setStripAir":
            return 'if (a[1] > 1000) { const e = new Error("too hot"); e.name = "limit"; throw e; } return true;'
        if n in ("stripShape", "stripTemperature", "stripState"):
            return "return new Float64Array([0.25, 1, 0]);"
        # the land exports: whether the changes were taken, the heights, the water, its areas and the clock
        if n == "raiseLand":
            return 'if (a[1] < 0) { const e = new Error("no cell"); e.name = "miss"; throw e; } return true;'
        if n == "setLandUplift":
            return 'if (a[1] > 0.1) { const e = new Error("too fast"); e.name = "limit"; throw e; } return true;'
        if n == "setLandSea":
            return 'if (a[1] > 100000) { const e = new Error("too high"); e.name = "limit"; throw e; } return true;'
        if n in ("landHeights", "landWater", "landState"):
            return "return new Float64Array([2.5, 1, 0]);"
        # the split block exports: a ball in a slit under the depth it can be put at, the block, its arms and its ball
        if n == "listSplitBall":
            return 'if (this.ids > 2) { const e = new Error("too deep"); e.name = "deep"; throw e; } return true;'
        if n == "unlistSplitBall" or n == "splitBallCompared":
            return "return true;"
        if n == "splitBallBody":
            return "return 1;"
        if n == "splitBallPlace":
            return 'return "held";'
        if n == "splitBallOutside":
            return 'return "pushed";'
        if n in ("splitBlockState", "splitBlockBend", "splitBlockSearches", "splitBallMotion"):
            return "return new Float64Array([0.25, 1, 0]);"
        if n == "landArea":
            return "return new Uint32Array([1, 2, 3]);"
        if n.startswith(("remove", "clear", "deserialize")) or n in (
                "setCollisionRadius", "setBodyShape", "setBodyMaterial", "setRotation", "setAngularVelocity",
                "setBodyInertia",
                "setBodyAxisLock", "holdBody", "moveHold", "releaseHold", "formBodies"):
            return "return true;"
        if n in ("applyRadialImpulse", "releaseHolds"):
            return "return 2;"
        return "return undefined;"
    methods = "\n".join(f"  {rename(n)}(...a) {{ {body(n)} }}" for n in names
                         if n not in ("withConfig", "alicePhysicsVersion", "semanticsId", "WasmPhysicsWorld", *LOG, "WasmInputLog"))
    # the input log is a class of its own in the glue
    log = ""
    if "WasmInputLog" in names:
        log = (f"export class {rename('WasmInputLog')} {{\n  constructor() {{ this.e = []; }}\n"
               f"  {rename('record')}(s, b) {{ this.e.push([s, b]); return true; }}\n"
               # a getter (`#[wasm_bindgen(getter)]`) under a JS builtin name the renamer keeps
               f"  get length() {{ return this.e.length; }}\n"
               + (f"  {rename('stepAt')}(i) {{ return this.e[i][0]; }}\n" if "stepAt" in names else "")
               + (f"  {rename('inputAt')}(i) {{ return this.e[i][1]; }}\n" if "inputAt" in names else "")
               + (f"  {rename('toCode')}(d) {{ return \"c\" + this.e.length; }}\n" if "toCode" in names else "")
               + (f"  static {rename('fromCode')}(c) {{ const l = new this(); l.e = [[1, new Uint8Array([1])]]; return l; }}\n" if "fromCode" in names else "")
               + (f"  static {rename('codeHead')}(c) {{ return new Uint8Array([1, 2, 3, 4]); }}\n" if "codeHead" in names else "")
               + "  free() {}\n}\n")
    return (f"export function initSync() {{}}\n"
            f"export class {rename('WasmPhysicsWorld')} {{\n  constructor() {{ this.ids = 0; }}\n"
            f"  static {rename('withConfig')}() {{ return new this(); }}\n{methods}\n{extra}\n  free() {{}}\n}}\n"
            + (f"export function {rename('alicePhysicsVersion')}() {{ return \"0.0.0\"; }}\n"
               if "alicePhysicsVersion" in names else "")
            + (f"export function {rename('semanticsId')}() {{ return new Uint8Array(32).fill(5); }}\n"
               if "semanticsId" in names else "") + log + module_extra)


class Equivalence(unittest.TestCase):
    """scripts/neutral_equivalence.mjs against a stand-in package: it passes only when every export is
    called and every value is present, non-empty and equal"""

    # a `js_name` in front of `name: type` names an argument, not an export
    NAMES = sorted(set(re.findall(r'js_name = "([A-Za-z]+)"(?![^\]]*\]\s*\w+\s*:)', (HERE.parent / "src" / "wasm.rs").read_text(encoding="utf-8")))
                   | {"step", "WasmPhysicsWorld", "WasmInputLog", "record", "length"})

    def run_pair(self, orig: dict = {}, neutral: dict = {}, orig_extra: str = "", drop: str = "", orig_module: str = "") -> int:
        d = Path(tempfile.mkdtemp())
        # `length` keeps its name, as scripts/neutral_pkg.py JS_BUILTINS does
        mapping = {n: "n" + hashlib.sha256(n.encode()).hexdigest()[:10] for n in self.NAMES if n != "length"}
        (d / "o").mkdir()
        (d / "o" / "p.js").write_text(fake_glue(self.NAMES, lambda n: n, orig, orig_extra, orig_module))
        (d / "o" / "p_bg.wasm").write_bytes(b"\0asm")
        (d / "n").mkdir()
        names = [n for n in self.NAMES if n != drop]
        (d / "n" / "p-0123456789ab.js").write_text(fake_glue(names, mapping.get, neutral))
        (d / "n" / "p-0123456789ab.wasm").write_bytes(b"\0asm")
        (d / "map.json").write_text(json.dumps({"api": mapping}))
        r = subprocess.run(["node", str(HERE / "neutral_equivalence.mjs"), str(d / "o"), str(d / "n"), str(d / "map.json")],
                           capture_output=True, text=True)
        self.last = r.stdout + r.stderr
        return r.returncode

    def test_the_stand_in_names_are_the_engine_api(self):
        self.assertGreater(len(self.NAMES), 40)

    def test_equal_packages_pass_with_every_export_called(self):
        self.assertEqual(self.run_pair(), 0, self.last)
        self.assertRegex(self.last, r"API exports called: (\d+) of \1")

    def test_a_different_value_fails(self):
        self.assertEqual(self.run_pair(neutral={"getPositions": "return new Float64Array([9]);"}), 1, self.last)

    def test_a_missing_name_stops(self):
        self.assertEqual(self.run_pair(drop="castCapsule"), 2, self.last)
        self.assertEqual(self.run_pair(drop="alicePhysicsVersion"), 2, self.last)
        self.assertEqual(self.run_pair(drop="semanticsId"), 2, self.last)
        self.assertEqual(self.run_pair(drop="setFriction"), 2, self.last)  # a setter returns nothing

    def test_an_export_no_scene_calls_stops(self):
        self.assertEqual(self.run_pair(orig_extra="  neverCalled() { return 1; }"), 2, self.last)
        self.assertIn("neverCalled", self.last)
        self.assertEqual(self.run_pair(orig_extra="  static neverStatic() { return 1; }"), 2, self.last)
        self.assertIn("neverStatic", self.last)
        self.assertEqual(self.run_pair(orig_module="export function neverFree() { return 1; }\n"), 2, self.last)
        self.assertIn("neverFree", self.last)

    def test_the_water_exports_are_compared_and_required(self):
        # a different value of the particles or of a coupling's report fails
        self.assertEqual(self.run_pair(neutral={"fluidPositions": "return new Float64Array([9]);"}), 1, self.last)
        self.assertEqual(self.run_pair(neutral={"coupleWaterBody": "return false;"}), 1, self.last)
        # no particles on both sides compares nothing, and a missing water export stops
        empty = {"fluidPositions": "return new Float64Array([]);"}
        self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        self.assertEqual(self.run_pair(drop="fluidPositions"), 2, self.last)
        self.assertEqual(self.run_pair(drop="coupleWaterBody"), 2, self.last)

    def test_the_film_exports_are_compared_and_required(self):
        for n in ("waterFilmDepths", "waterFilmLedger", "waterFilmWork"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        self.assertEqual(self.run_pair(neutral={"pourWater": "return 5e-8;"}), 1, self.last)
        for n in ("addWaterFilm", "pourWater", "waterFilmDepths", "waterFilmLedger", "waterFilmWork"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_smoke_exports_are_compared_and_required(self):
        for n in ("smokeHeat", "smokeSoot", "smokeLedger"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        for n in ("addSmokeSource", "addSmokePuff"):
            self.assertEqual(self.run_pair(neutral={n: "return false;"}), 1, self.last)
        for n in ("addSmokeBox", "addSmokeSource", "addSmokePuff", "smokeHeat", "smokeSoot", "smokeLedger"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_spray_exports_are_compared_and_required(self):
        for n in ("waterSprayParcels", "waterSprayLedger"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        for n in ("addWaterSpray", "waterSprayParcels", "waterSprayLedger"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_car_exports_are_compared_and_required(self):
        self.assertEqual(self.run_pair(neutral={"vehicleState": "return new Float64Array([9]);"}), 1, self.last)
        empty = {"vehicleState": "return new Float64Array([]);"}
        self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        for n in ("driveVehicle", "setBodyInertia"):
            self.assertEqual(self.run_pair(neutral={n: "return false;"}), 1, self.last)
        for n in ("addVehicle", "driveVehicle", "vehicleState", "setBodyInertia"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_wave_exports_are_compared_and_required(self):
        for n in ("waveField", "waveState"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        self.assertEqual(self.run_pair(neutral={"driveWave": "return false;"}), 1, self.last)
        for n in ("addWaveField", "driveWave", "waveField", "waveState"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_soft_block_exports_are_compared_and_required(self):
        for n, kind in (("softBlockPositions", "Float64Array"), ("softBlockSurface", "Uint32Array")):
            self.assertEqual(self.run_pair(neutral={n: f"return new {kind}([9]);"}), 1, self.last)
            empty = {n: f"return new {kind}([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        self.assertEqual(self.run_pair(neutral={"pokeSoftBlock": "return 4;"}), 1, self.last)
        for n in ("addSoftBlock", "pokeSoftBlock", "softBlockPositions", "softBlockSurface"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_medium_exports_are_compared_and_required(self):
        for n in ("mediumVelocity", "mediumMomentum"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        for n in ("addDragMedium", "mediumVelocity", "mediumMomentum"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_a_refusal_must_keep_its_name_in_both_packages(self):
        lost = {"setSubsteps": 'if (a[0] === 4) { const e = new Error("too few"); e.name = "n0f3a"; throw e; }'}
        self.assertEqual(self.run_pair(neutral=lost), 2, self.last)
        self.assertIn("got n0f3a", self.last)
        silent = {"setSubsteps": "return undefined;"}
        self.assertEqual(self.run_pair(orig=silent, neutral=silent), 2, self.last)

    def test_the_gas_exports_are_compared_and_required(self):
        for n in ("gasTube", "gasState"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        self.assertEqual(self.run_pair(neutral={"gasStopped": "return a[0] > 0 ? 'cold' : 'thin';"}), 1, self.last)
        lost = {"gasStopped": "return a[0] > 0 ? 'n0f3a' : undefined;"}
        self.assertEqual(self.run_pair(neutral=lost), 2, self.last)
        self.assertEqual(self.run_pair(orig={"heatGas": "return true;"}, neutral={"heatGas": "return true;"}), 2, self.last)
        for n in ("addGasTube", "heatGas", "gasTube", "gasState", "gasStopped"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_atom_exports_are_compared_and_required(self):
        for n in ("atomPositions", "atomState"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        self.assertEqual(self.run_pair(neutral={"atomsStopped": "return 'drift';"}), 1, self.last)
        self.assertEqual(self.run_pair(orig={"heatAtoms": "return true;"}, neutral={"heatAtoms": "return true;"}), 2, self.last)
        for n in ("addAtomBox", "heatAtoms", "atomPositions", "atomState", "atomsStopped"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_melting_exports_are_compared_and_required(self):
        for n in ("meltSolid", "meltTemperature", "meltState"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        for p, t in ("[0, 1, 9]", "[0, 1, 2]"), ("[0, 1, 2]", "[0, 1, 9]"):
            moved = f"return {{ positions: new Float64Array({p}), triangles: new Uint32Array({t}) }};"
            self.assertEqual(self.run_pair(neutral={"meltSurface": moved}), 1, self.last)
        for n, silent in ("warmMelt", "return true;"), ("addMeltingBox", "return this.ids++;"):
            self.assertEqual(self.run_pair(orig={n: silent}, neutral={n: silent}), 2, self.last)
        for n in ("addMeltingBox", "warmMelt", "meltSurface", "meltSolid", "meltTemperature", "meltState"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_strip_exports_are_compared_and_required(self):
        for n in ("stripShape", "stripTemperature", "stripState"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        for n, silent in ("warmStrip", "return true;"), ("setStripAir", "return true;"), ("addBimetalStrip", "return this.ids++;"):
            self.assertEqual(self.run_pair(orig={n: silent}, neutral={n: silent}), 2, self.last)
        for n in ("addBimetalStrip", "warmStrip", "setStripAir", "stripShape", "stripTemperature", "stripState"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_land_exports_are_compared_and_required(self):
        for n in ("landHeights", "landWater", "landArea", "landState"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        changes = ("raiseLand", "setLandUplift", "setLandSea")
        for n, silent in *((c, "return true;") for c in changes), ("addRiverLand", "return this.ids++;"):
            self.assertEqual(self.run_pair(orig={n: silent}, neutral={n: silent}), 2, self.last)
        for n in ("addRiverLand", *changes, "landHeights", "landWater", "landArea", "landState"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_the_split_block_exports_are_compared_and_required(self):
        for n in ("splitBlockState", "splitBlockBend", "splitBlockSearches", "splitBallMotion"):
            self.assertEqual(self.run_pair(neutral={n: "return new Float64Array([9]);"}), 1, self.last)
            empty = {n: "return new Float64Array([]);"}
            self.assertEqual(self.run_pair(orig=empty, neutral=empty), 2, self.last)
        # each refusal has to come, and by its name
        for n, silent in (("addSplitBlock", "return this.ids++;"), ("listSplitBall", "return true;"), ("step", "this.steps = (this.steps || 0) + 1;"),
                          ("unlistSplitBall", "return false;"), ("splitBallPlace", "return undefined;"), ("splitBallOutside", "return undefined;")):
            self.assertEqual(self.run_pair(orig={n: silent}, neutral={n: silent}), 2, self.last)
        # the error's own name is overwritten in the package, its reason isn't
        renamed = 'if (a[0] > 0.03) { const e = new Error("too long"); e.name = "n6ef678e4"; e.reason = "substep"; e.block = 0; e.ball = 1; throw e; } this.steps = (this.steps || 0) + 1;'
        self.assertEqual(self.run_pair(neutral={"step": renamed}), 0, self.last)
        # a reason that changed its word
        other = 'if (a[0] > 0.03) { const e = new Error("too long"); e.name = "StepError"; e.reason = "other"; e.block = 0; e.ball = 1; throw e; } this.steps = (this.steps || 0) + 1;'
        self.assertEqual(self.run_pair(neutral={"step": other}), 2, self.last)
        for n in ("addSplitBlock", "listSplitBall", "unlistSplitBall", "splitBlockState", "splitBlockBend", "splitBlockSearches", "splitBallBody",
                  "splitBallPlace", "splitBallMotion", "splitBallOutside", "splitBallCompared"):
            self.assertEqual(self.run_pair(drop=n), 2, self.last)

    def test_a_refused_add_or_an_empty_value_stops(self):
        self.assertEqual(self.run_pair(orig={"addHingeJoint": "return undefined;"},
                                       neutral={"addHingeJoint": "return undefined;"}), 2, self.last)
        self.assertEqual(self.run_pair(orig={"castSphere": "return new Float64Array([]);"},
                                       neutral={"castSphere": "return new Float64Array([]);"}), 2, self.last)
        self.assertEqual(self.run_pair(orig={"setBodyShape": "return undefined;"},
                                       neutral={"setBodyShape": "return undefined;"}), 2, self.last)


if __name__ == "__main__":
    unittest.main(verbosity=1)
