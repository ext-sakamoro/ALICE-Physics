#!/usr/bin/env python3
"""Tests of scripts/c_header.py: the header writer refuses a header that does not
declare every extern fn of the source, the bindings check finds each kind of
difference and refuses an empty read, and (with cbindgen at the pin) the
checked-in header is what cbindgen writes now, and an extern signature changed
without regenerating makes it differ.

ALICE_REQUIRE_CBINDGEN=1 (the CI job that installs the pin) turns a missing or
other-version cbindgen into a failure instead of a skip. The runner fails when
no test ran.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_header as c  # noqa: E402
import ledgers  # noqa: E402

ROOT = c.ROOT
PY = sys.executable

RUST = '''
#[no_mangle]
pub unsafe extern "C" fn alice_physics_a(world: *const PhysicsWorld) -> u32 { 0 }

/// doc
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn alice_physics_b() {}

pub unsafe extern "C" fn not_exported() {}
'''

HEADER = '''
#include <stdint.h>
typedef struct AlicePhysicsWorld AlicePhysicsWorld;
/* a comment with alice_physics_fake(int x); inside */
typedef struct {
  double x;
  double y;
} AliceVec2;
uint32_t alice_physics_a(const AlicePhysicsWorld *world);
const char *alice_physics_name(void);
int32_t alice_physics_query(const AlicePhysicsWorld *world,
                            AliceVec2 at,
                            uint8_t *out_found);
'''

UE = '''
extern "C" {
typedef void* AlicePhysicsWorldHandle;
struct AliceVec2 { double x; double y; };
uint32_t alice_physics_a(const AlicePhysicsWorldHandle world);
int32_t alice_physics_query(AlicePhysicsWorldHandle world, AliceVec2 at, uint8_t* out_found);
}
class W { bool F() { return alice_physics_a(nullptr) != 0; } };
'''

CS = '''
    [StructLayout(LayoutKind.Sequential)]
    public struct AliceVec2
    {
        public double x;
        public double y;
        public AliceVec2(double x, double y) { this.x = x; this.y = y; }
        public static readonly AliceVec2 Zero = new AliceVec2(0, 0);
    }
    [DllImport(DLL)] public static extern uint alice_physics_a(IntPtr world);
    [DllImport(DLL)] public static extern int alice_physics_query(IntPtr world, AliceVec2 at, out byte found);
'''


def problems_of(ue=UE, cs=CS, header=HEADER):
    hp, hs = c.c_prototypes(header), c.c_structs(header)
    u = c.extern_c_block(ue)
    p1, n1 = c.compare("ue", c.c_prototypes(u), c.c_structs(u), hp, hs)
    p2, n2 = c.compare("cs", c.cs_prototypes(cs), c.cs_structs(cs), hp, hs)
    return p1 + p2, n1 + n2


class Parsers(unittest.TestCase):
    def test_extern_fns_are_the_no_mangle_ones(self):
        self.assertEqual(c.rust_externs(RUST), ["alice_physics_a", "alice_physics_b"])

    def test_prototypes_skip_comments_and_read_multi_line_and_pointer_returns(self):
        p = c.c_prototypes(HEADER)
        self.assertEqual(sorted(p), ["alice_physics_a", "alice_physics_name", "alice_physics_query"])
        self.assertEqual(p["alice_physics_a"], ("uint32_t", ["AlicePhysicsWorld*"]))
        self.assertEqual(p["alice_physics_name"], ("char*", []))
        self.assertEqual(p["alice_physics_query"], ("int32_t", ["AlicePhysicsWorld*", "AliceVec2", "uint8_t*"]))
        self.assertEqual(c.c_structs(HEADER), {"AliceVec2": ["double", "double"]})

    def test_csharp_types_map_to_c(self):
        self.assertEqual(c.cs_type("out byte"), "uint8_t*")
        self.assertEqual(c.cs_type("[Out] AliceQueryTarget[]"), "AliceQueryTarget*")
        self.assertEqual(c.cs_type("ulong"), "uint64_t")
        self.assertEqual(c.cs_type("IntPtr"), c.PTR)
        self.assertEqual(c.cs_structs(CS), {"AliceVec2": ["double", "double"]})


class Compare(unittest.TestCase):
    def test_matching_bindings_pass(self):
        problems, n = problems_of()
        self.assertEqual(problems, [])
        self.assertEqual(n, 6)  # 2 prototypes + 1 struct in each binding

    def test_each_kind_of_difference_is_found(self):
        cases = {
            "a changed parameter type": (UE.replace("AliceVec2 at, uint8_t*", "AliceVec2 at, uint32_t*"), CS),
            "a dropped parameter": (UE, CS.replace(", out byte found", "")),
            "a changed return type": (UE.replace("int32_t alice_physics_query", "uint8_t alice_physics_query"), CS),
            "a changed struct field": (UE, CS.replace("public double y;", "public float y;")),
            "a prototype the header lacks": (UE.replace("uint32_t alice_physics_a(", "uint32_t alice_physics_gone("),
                                             CS),
        }
        for what, (ue, cs) in cases.items():
            problems, _ = problems_of(ue, cs)
            self.assertEqual(len(problems), 1, f"{what}: {problems}")

    def test_an_empty_read_fails(self):
        problems, _ = problems_of(ue="// no extern block\n", cs="")
        self.assertEqual(len(problems), 4, problems)  # no prototype and no struct, in each file

    def test_the_repository_bindings_match_its_header(self):
        problems, n = c.check_bindings(ROOT)
        self.assertEqual(problems, [])
        self.assertGreater(n, 100)


class Writer(unittest.TestCase):
    def fake_root(self, header_text: str) -> Path:
        d = Path(tempfile.mkdtemp(prefix="test_c_header-"))
        self.addCleanup(shutil.rmtree, d)
        (d / "src").mkdir()
        (d / "src" / "ffi.rs").write_text(RUST, encoding="utf-8")
        (d / "cbindgen.toml").write_text("", encoding="utf-8")
        exe = d / "fake_cbindgen.py"
        exe.write_text(
            "import sys\nout = sys.argv[sys.argv.index('--output') + 1]\n"
            f"open(out, 'w').write({header_text!r})\n", encoding="utf-8")
        wrapper = d / "fake_cbindgen"
        wrapper.write_text(f"#!/bin/sh\nexec {PY} {exe} \"$@\"\n", encoding="utf-8")
        wrapper.chmod(0o755)
        return d

    def test_a_header_missing_an_extern_fn_is_refused(self):
        d = self.fake_root("uint32_t alice_physics_a(void);\n")
        with self.assertRaises(RuntimeError) as e:
            c.generate(d, d / "out.h", str(d / "fake_cbindgen"))
        self.assertIn("alice_physics_b", str(e.exception))

    def test_a_header_with_every_extern_fn_is_written(self):
        d = self.fake_root("uint32_t alice_physics_a(void);\nvoid alice_physics_b(void);\n")
        c.generate(d, d / "out.h", str(d / "fake_cbindgen"))
        self.assertIn("alice_physics_b", (d / "out.h").read_text(encoding="utf-8"))


REQUIRE = os.environ.get("ALICE_REQUIRE_CBINDGEN") == "1"
HAVE = c.cbindgen_version() == ledgers.CBINDGEN_VERSION


class Cbindgen(unittest.TestCase):
    def setUp(self):
        if not HAVE:
            if REQUIRE:
                self.fail(f"cbindgen {ledgers.CBINDGEN_VERSION} is required (ALICE_REQUIRE_CBINDGEN=1), "
                          f"found {c.cbindgen_version() or 'none'}: "
                          f"cargo install cbindgen --locked --version {ledgers.CBINDGEN_VERSION}")
            self.skipTest(f"cbindgen {ledgers.CBINDGEN_VERSION} not installed")

    def copy(self, ffi_text: str | None = None) -> Path:
        d = Path(tempfile.mkdtemp(prefix="test_c_header-cbindgen-"))
        self.addCleanup(shutil.rmtree, d)
        (d / "src").mkdir()
        shutil.copy(ROOT / c.CONFIG, d / c.CONFIG)
        text = (ROOT / c.SOURCE).read_text(encoding="utf-8")
        (d / c.SOURCE).write_text(text if ffi_text is None else ffi_text, encoding="utf-8")
        return d

    def test_the_checked_in_header_is_what_cbindgen_writes(self):
        d = self.copy()
        c.generate(d, d / "out.h")
        self.assertEqual((d / "out.h").read_bytes(), (ROOT / c.HEADER).read_bytes())

    def test_a_signature_changed_without_regenerating_differs(self):
        text = (ROOT / c.SOURCE).read_text(encoding="utf-8")
        fn = 'pub unsafe extern "C" fn alice_physics_world_cast_ray('
        self.assertEqual(text.count(fn), 1)  # the signature the mutant changes
        i = text.index(fn)
        j = text.index("max_t: f64", i)
        self.assertLess(j - i, 200)  # within that signature
        d = self.copy(text[:j] + "max_t: f32" + text[j + len("max_t: f64"):])
        c.generate(d, d / "out.h")
        self.assertNotEqual((d / "out.h").read_bytes(), (ROOT / c.HEADER).read_bytes())


def main() -> int:
    result = unittest.main(exit=False, argv=[sys.argv[0]]).result
    if result.testsRun == 0:
        print("error: no test ran", file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
