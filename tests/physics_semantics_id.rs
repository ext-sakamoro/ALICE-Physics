//! `PHYSICS_SEMANTICS_ID` and its table, checked against the goldens.
//!
//! `alice_physics_core::PHYSICS_SEMANTICS_PINS` holds one SHA-256 digest per
//! stepping combination the determinism goldens pin, plus the semantics
//! identifier of `alice-det-math`; `PHYSICS_SEMANTICS_ID` is their fold.
//! This file checks, on the source of the goldens (no value is copied here):
//!
//! * every entry equals the digest constant asserted by the golden test that
//!   the `PINS` table of `tests/determinism_golden_coverage.rs` (or the
//!   `LAW_OUTPUT_PINS` table of `tests/determinism_law_outputs.rs`) names for it;
//! * the entry names are exactly the `PINS` combinations, the Law outputs of
//!   the `LAW_OUTPUT_PINS` table of `tests/determinism_law_outputs.rs` (one
//!   per src file calling the Law max / min / clamp), the peers, and
//!   `"alice-det-math"` (the known gaps are not entries);
//! * the det-math entry equals `alice_det_math::SEMANTICS_ID`;
//! * the fold of the table is `PHYSICS_SEMANTICS_ID`, and both equal the hex
//!   literal pinned here. The table and the identifier are not behind any
//!   `cfg`, and CI runs this file with and without `parallel` and
//!   `gpu-solver-bridge`, so the value is the same in every build;
//! * the fold separates what it should (one changed bit, length-prefix
//!   collisions) and ignores what it should (entry order).
//!
//! # Fold
//!
//! The `SEMANTICS_ID` fold of `alice-det-math`: entries sorted by name,
//! an empty table, a repeated name, an empty name or a non-ASCII name is
//! rejected, then SHA-256 over `u32` big-endian name length ‖ name ‖ 32
//! digest bytes for each entry. A known-answer vector computed outside this
//! crate pins the byte layout (`the_fold_matches_a_known_answer`).
//!
//! # How a digest is located
//!
//! As in the coverage check: comments and string literals are blanked, the
//! `fn` items of the golden file are collected, the functions the named test
//! reaches (same file, transitively) are followed, and a digest constant
//! (`const X: &str = "<64 hex digits>"`, or `const X: u64 = 0x<16 hex>`)
//! counts when it is named inside a statement containing `assert`. Exactly
//! one 64-digit constant must be asserted. A test that asserts only a `u64`
//! constant (`physics2d`) resolves to the one other test of the same file
//! that asserts that same `u64` constant and exactly one 64-digit constant,
//! so the SHA-256 entry is tied to the state the `u64` pin already fixes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use alice_physics_core::{
    check_peer, PeerMismatch, DET_MATH_FUNCTIONS, DET_MATH_PINS, PHYSICS_PEER_IDS,
    PHYSICS_PINS_BY_DET_MATH, PHYSICS_SEMANTICS_BY_DET_MATH, PHYSICS_SEMANTICS_ID,
    PHYSICS_SEMANTICS_PINS, PREVIOUS_PHYSICS_SEMANTICS_IDS,
};
use sha2::{Digest, Sha256};

/// The identifier, pinned. A change here is a change of the stepping
/// semantics (a golden moved, a gap was filled, a peer moved, or an
/// alice-det-math function this crate calls changed).
const PINNED_ID_HEX: &str = "e91ee3f181616ab9dea506189c1b6972ffc89b150b38e0a6cf3a65c10ca52cb4";

const DET_MATH: &str = "alice-det-math";

/// The name prefix of the Law output entries (`LAW_OUTPUT_PINS`)
const LAW_OUTPUT: &str = "law output: ";

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(root().join(rel))
        .unwrap_or_else(|e| panic!("{rel}: {e}"))
        .replace("\r\n", "\n")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex32(s: &str) -> [u8; 32] {
    assert_eq!(s.len(), 64, "{s:?} is not 64 hex digits");
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap_or_else(|e| panic!("{s:?}: {e}"));
    }
    out
}

// ── Fold ────────────────────────────────────────────────────────────────────

fn fold(entries: &[(&str, [u8; 32])]) -> Result<[u8; 32], String> {
    if entries.is_empty() {
        return Err("the table is empty".into());
    }
    let mut sorted = entries.to_vec();
    sorted.sort_unstable_by_key(|(name, _)| *name);
    for pair in sorted.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(format!("`{}` appears twice", pair[0].0));
        }
    }
    let mut h = Sha256::new();
    for (name, digest) in sorted {
        if name.is_empty() || !name.is_ascii() {
            return Err(format!("name {name:?} is empty or not ASCII"));
        }
        let len = u32::try_from(name.len()).map_err(|e| e.to_string())?;
        h.update(len.to_be_bytes());
        h.update(name.as_bytes());
        h.update(digest);
    }
    Ok(h.finalize().into())
}

/// Every entry the identifier folds: [`PHYSICS_SEMANTICS_PINS`] and, under
/// `det-math <function>`, [`DET_MATH_PINS`]
fn all_entries() -> Vec<(String, [u8; 32])> {
    PHYSICS_SEMANTICS_PINS
        .iter()
        .map(|(n, d)| ((*n).to_string(), *d))
        .chain(
            DET_MATH_PINS
                .iter()
                .map(|(n, d)| (format!("det-math {n}"), *d)),
        )
        .collect()
}

fn fold_all(entries: &[(String, [u8; 32])]) -> Result<[u8; 32], String> {
    let borrowed: Vec<(&str, [u8; 32])> = entries.iter().map(|(n, d)| (n.as_str(), *d)).collect();
    fold(&borrowed)
}

// ── Source scanning (the method of tests/determinism_golden_coverage.rs) ────

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

fn ident_at(s: &str) -> String {
    s.chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

/// Comments, string and char literals replaced by spaces (newlines and byte
/// offsets kept).
fn blank_literals(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for c in &mut out[from..to] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
    };
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => {
                let end = src[i..].find('\n').map_or(b.len(), |n| i + n);
                blank(&mut out, i, end);
                i = end;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                let end = src[i + 2..].find("*/").map_or(b.len(), |n| i + 2 + n + 2);
                blank(&mut out, i, end);
                i = end;
            }
            b'r' if (b.get(i + 1) == Some(&b'"') || b.get(i + 1) == Some(&b'#'))
                && (i == 0 || !is_ident(b[i - 1])) =>
            {
                let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
                let open = i + 1 + hashes;
                if b.get(open) != Some(&b'"') {
                    i += 1;
                    continue;
                }
                let close = format!("\"{}", "#".repeat(hashes));
                let end = src[open + 1..]
                    .find(&close)
                    .map_or(b.len(), |n| open + 1 + n + close.len());
                blank(
                    &mut out,
                    open + 1,
                    end.saturating_sub(close.len()).max(open + 1),
                );
                i = end;
            }
            b'"' => {
                let mut j = i + 1;
                while j < b.len() && b[j] != b'"' {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
                blank(&mut out, i + 1, j.min(b.len()));
                i = j + 1;
            }
            b'\'' => {
                let close = if b.get(i + 1) == Some(&b'\\') {
                    src[i + 2..].find('\'').map(|n| i + 2 + n)
                } else if b.get(i + 2) == Some(&b'\'') {
                    Some(i + 2)
                } else {
                    None
                };
                match close {
                    Some(c) if c - i <= 10 => {
                        blank(&mut out, i + 1, c);
                        i = c + 1;
                    }
                    _ => i += 1,
                }
            }
            _ => i += 1,
        }
    }
    // multi-byte characters only occur inside comments and literals, which
    // are blanked byte by byte, so the result is ASCII
    String::from_utf8(out).expect("blanked source is ASCII")
}

/// The end (exclusive) of the brace group opening at `open`.
fn matching_brace(code: &str, open: usize) -> usize {
    let mut depth = 0usize;
    for (k, &ch) in code.as_bytes()[open..].iter().enumerate() {
        if ch == b'{' {
            depth += 1;
        } else if ch == b'}' {
            depth -= 1;
            if depth == 0 {
                return open + k + 1;
            }
        }
    }
    code.len()
}

struct FnItem {
    body: String,
    attrs: String,
}

/// Every `fn` item with a body (blanked source): name -> item.
fn fn_items(code: &str) -> BTreeMap<String, FnItem> {
    let b = code.as_bytes();
    let mut out = BTreeMap::new();
    let mut from = 0;
    while let Some(n) = code[from..].find("fn ") {
        let at = from + n;
        from = at + 3;
        if at > 0 && is_ident(b[at - 1]) {
            continue;
        }
        let name = ident_at(&code[at + 3..]);
        if name.is_empty() {
            continue;
        }
        let Some(open_rel) = code[at..].find(['{', ';']) else {
            break;
        };
        let open = at + open_rel;
        if b[open] == b';' {
            continue;
        }
        let end = matching_brace(code, open);
        let line_start = code[..at].rfind('\n').map_or(0, |p| p + 1);
        let mut attrs = String::new();
        let mut cursor = line_start;
        while cursor > 0 {
            let prev = code[..cursor - 1].rfind('\n').map_or(0, |p| p + 1);
            let line = code[prev..cursor - 1].trim();
            if line.starts_with("#[") {
                attrs.insert_str(0, &format!("{line}\n"));
                cursor = prev;
            } else {
                break;
            }
        }
        out.entry(name).or_insert_with(|| FnItem {
            body: code[open + 1..end.saturating_sub(1)].to_string(),
            attrs,
        });
    }
    out
}

/// The same-file fns `test` reaches (itself included), transitively.
fn reachable_fns(items: &BTreeMap<String, FnItem>, test: &str) -> Vec<String> {
    let mut seen = BTreeSet::from([test.to_string()]);
    let mut stack = vec![test.to_string()];
    let mut order = Vec::new();
    while let Some(name) = stack.pop() {
        let Some(item) = items.get(&name) else {
            continue;
        };
        order.push(name.clone());
        let body = item.body.as_bytes();
        for (i, _) in item.body.match_indices('(') {
            let start = body[..i]
                .iter()
                .rposition(|&c| !is_ident(c))
                .map_or(0, |p| p + 1);
            let callee = &item.body[start..i];
            if items.contains_key(callee) && seen.insert(callee.to_string()) {
                stack.push(callee.to_string());
            }
        }
    }
    order
}

/// A digest constant of a golden file.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DigestConst {
    Sha256([u8; 32]),
    Word(u64),
}

/// `const X: &str = "<64 hex>"` and `const X: u64 = 0x<16 hex digits>`, read raw.
fn digest_consts(raw: &str) -> BTreeMap<String, DigestConst> {
    let mut out = BTreeMap::new();
    for item in raw.split("const ").skip(1) {
        let name = ident_at(item);
        let decl = item.split(';').next().unwrap_or("");
        let value: String = decl
            .split('=')
            .nth(1)
            .unwrap_or("")
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if value.len() == 66
            && value.starts_with('"')
            && value.ends_with('"')
            && value[1..65].bytes().all(|c| c.is_ascii_hexdigit())
        {
            out.insert(name, DigestConst::Sha256(unhex32(&value[1..65])));
        } else if let Some(h) = value.strip_prefix("0x") {
            let digits: String = h.chars().filter(|&c| c != '_').collect();
            if digits.len() == 16 && digits.bytes().all(|c| c.is_ascii_hexdigit()) {
                let w = u64::from_str_radix(&digits, 16).expect("16 hex digits");
                out.insert(name, DigestConst::Word(w));
            }
        }
    }
    out
}

fn mentions_ident(text: &str, ident: &str) -> bool {
    let b = text.as_bytes();
    text.match_indices(ident).any(|(i, _)| {
        let before = i == 0 || !is_ident(b[i - 1]);
        let after = b.get(i + ident.len()).is_none_or(|&c| !is_ident(c));
        before && after
    })
}

/// The digest constants named inside an `assert` statement of the code `test` reaches.
fn asserted_consts(
    items: &BTreeMap<String, FnItem>,
    consts: &BTreeMap<String, DigestConst>,
    test: &str,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for name in reachable_fns(items, test) {
        for stmt in items[&name].body.split(';') {
            if !stmt.contains("assert") {
                continue;
            }
            for c in consts.keys() {
                if mentions_ident(stmt, c) {
                    out.insert(c.clone());
                }
            }
        }
    }
    out
}

fn is_active_test(item: &FnItem) -> bool {
    item.attrs.contains("#[test]") && !item.attrs.contains("#[ignore")
}

/// The 32-byte golden the test `test` of `raw` pins (see the module doc).
fn golden_of(raw: &str, test: &str) -> Result<[u8; 32], String> {
    let code = blank_literals(raw);
    let items = fn_items(&code);
    let item = items.get(test).ok_or(format!("no fn {test}"))?;
    if !is_active_test(item) {
        return Err(format!("{test} is not an active #[test]"));
    }
    let consts = digest_consts(raw);
    let asserted = asserted_consts(&items, &consts, test);
    let sha = |names: &BTreeSet<String>| -> Vec<(String, [u8; 32])> {
        names
            .iter()
            .filter_map(|n| match &consts[n] {
                DigestConst::Sha256(d) => Some((n.clone(), *d)),
                DigestConst::Word(_) => None,
            })
            .collect()
    };
    let direct = sha(&asserted);
    match direct.len() {
        1 => return Ok(direct[0].1),
        0 => {}
        _ => {
            return Err(format!(
                "{test} asserts several SHA-256 digests: {direct:?}"
            ))
        }
    }
    let words: BTreeSet<String> = asserted
        .iter()
        .filter(|n| matches!(consts[*n], DigestConst::Word(_)))
        .cloned()
        .collect();
    if words.is_empty() {
        return Err(format!("{test} asserts no digest constant"));
    }
    // a u64 pin: the other test of the file pinning the same state as SHA-256
    let mut found = Vec::new();
    for (name, other) in &items {
        if name == test || !is_active_test(other) {
            continue;
        }
        let a = asserted_consts(&items, &consts, name);
        let s = sha(&a);
        if words.is_subset(&a) && s.len() == 1 {
            found.push((name.clone(), s[0].1));
        }
    }
    match found.as_slice() {
        [(_, d)] => Ok(*d),
        [] => Err(format!(
            "{test} pins only {words:?}; no other test asserts it together with one SHA-256 digest"
        )),
        many => Err(format!(
            "{test}: several SHA-256 tests pin {words:?}: {many:?}"
        )),
    }
}

/// The rows of `PINS` in tests/determinism_golden_coverage.rs: (combination, file, test).
fn pins_rows() -> Vec<(String, String, String)> {
    let src = read("tests/determinism_golden_coverage.rs");
    let start = src
        .find("const PINS: &[(&str, &str, &str, &str)] = &[")
        .expect("PINS table not found");
    let end = start + src[start..].find("\n];").expect("PINS table not closed");
    let lits: Vec<String> = src[start..end]
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect();
    assert_eq!(lits.len() % 4, 0, "a PINS row is not four strings");
    let rows: Vec<_> = lits
        .chunks(4)
        .map(|r| (r[0].clone(), r[1].clone(), r[2].clone()))
        .collect();
    assert!(
        !rows.is_empty(),
        "no PINS row read: the check would compare nothing"
    );
    let mut rows = rows;
    rows.extend(law_output_rows());
    rows
}

/// The rows of `LAW_OUTPUT_PINS` in tests/determinism_law_outputs.rs:
/// (entry, that file, test). Every src file calling the Law max / min / clamp
/// has one (checked there), so each Law output is an entry here.
fn law_output_rows() -> Vec<(String, String, String)> {
    let src = read("tests/determinism_law_outputs.rs");
    let start = src
        .find("const LAW_OUTPUT_PINS: &[(&str, &str, &str)] = &[")
        .expect("LAW_OUTPUT_PINS table not found");
    let end = start
        + src[start..]
            .find("\n];")
            .expect("LAW_OUTPUT_PINS table not closed");
    let lits: Vec<String> = src[start..end]
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect();
    assert_eq!(
        lits.len() % 3,
        0,
        "a LAW_OUTPUT_PINS row is not three strings"
    );
    let rows: Vec<_> = lits
        .chunks(3)
        .map(|r| {
            (
                r[0].clone(),
                "determinism_law_outputs.rs".to_string(),
                r[1].clone(),
            )
        })
        .collect();
    assert!(
        !rows.is_empty(),
        "no LAW_OUTPUT_PINS row read: the check would compare nothing"
    );
    rows
}

/// The combination names of `KNOWN_GAPS`.
fn known_gaps() -> BTreeSet<String> {
    let src = read("tests/determinism_golden_coverage.rs");
    let start = src
        .find("const KNOWN_GAPS: &[(&str, &str)] = &[")
        .expect("KNOWN_GAPS table not found");
    // `];` closes the table whether it is written empty on one line or over
    // several lines
    let end = start + src[start..].find("];").expect("KNOWN_GAPS not closed");
    let lits: Vec<String> = src[start..end]
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect();
    assert_eq!(lits.len() % 2, 0, "a KNOWN_GAPS row is not two strings");
    lits.chunks(2).map(|r| r[0].clone()).collect()
}

fn table() -> BTreeMap<&'static str, [u8; 32]> {
    let map: BTreeMap<_, _> = PHYSICS_SEMANTICS_PINS.iter().copied().collect();
    assert_eq!(
        map.len(),
        PHYSICS_SEMANTICS_PINS.len(),
        "a name appears twice in PHYSICS_SEMANTICS_PINS"
    );
    map
}

// ── (a) every entry is the golden its pin names ─────────────────────────────

#[test]
fn every_entry_is_the_golden_its_pin_names() {
    let table = table();
    let mut errors = Vec::new();
    let mut compared = 0usize;
    for (combo, file, test) in pins_rows() {
        let raw = read(&format!("tests/{file}"));
        let golden = match golden_of(&raw, &test) {
            Ok(g) => g,
            Err(e) => {
                errors.push(format!("{combo:?} ({file}::{test}): {e}"));
                continue;
            }
        };
        match table.get(combo.as_str()) {
            Some(entry) if *entry == golden => compared += 1,
            Some(entry) => errors.push(format!(
                "{combo:?}: table {} != golden {} ({file}::{test})",
                hex(entry),
                hex(&golden)
            )),
            None => errors.push(format!("{combo:?}: no table entry")),
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
    assert_eq!(
        compared,
        table.len() - PHYSICS_PEER_IDS.len(),
        "every entry other than the peers compared"
    );
    println!("{compared} entries equal their golden");
}

// ── (b) the names are the pins and the peers ────────────────────────────────

#[test]
fn entry_names_are_the_pinned_combinations_and_the_peers() {
    let rows = pins_rows();
    let mut expected: BTreeSet<String> = rows.iter().map(|r| r.0.clone()).collect();
    assert_eq!(
        expected.len(),
        rows.len(),
        "a PINS combination is listed twice"
    );
    assert!(!expected.contains(DET_MATH));
    for (peer, _) in PHYSICS_PEER_IDS {
        assert!(
            expected.insert((*peer).to_string()),
            "{peer} is also a pinned combination"
        );
    }
    let names: BTreeSet<String> = table().keys().map(|s| (*s).to_string()).collect();
    assert_eq!(names, expected);
    assert_eq!(
        PHYSICS_SEMANTICS_PINS.len(),
        rows.len() + PHYSICS_PEER_IDS.len()
    );
    // KNOWN_GAPS is empty once every combination is pinned
    // (`golden_coverage_has_no_gaps` keeps it so); a row added later must not
    // be an entry
    let gaps = known_gaps();
    let both: Vec<_> = gaps.intersection(&names).collect();
    assert!(both.is_empty(), "known gaps must not be entries: {both:?}");
    // alice-det-math is folded per function, never as a whole
    assert!(!names.contains(DET_MATH));
    assert!(!names.iter().any(|n| n.starts_with("det-math ")));
}

// ── (c) the identifier is the fold of the table ─────────────────────────────

#[test]
fn the_identifier_is_the_fold_of_the_table() {
    let id = fold_all(&all_entries()).expect("the table folds");
    assert_eq!(
        hex(&id),
        hex(&PHYSICS_SEMANTICS_ID),
        "PHYSICS_SEMANTICS_ID is not the fold of PHYSICS_SEMANTICS_PINS and DET_MATH_PINS"
    );
}

// ── (d) the alice-det-math function pins ────────────────────────────────────

/// One pin per alice-det-math function this crate calls, in the list's order, each the resolved
/// alice-det-math's own identifier of that function
#[test]
fn the_det_math_pins_are_the_resolved_function_identifiers() {
    let names: Vec<&str> = DET_MATH_PINS.iter().map(|(n, _)| *n).collect();
    assert_eq!(names, DET_MATH_FUNCTIONS);
    assert!(!DET_MATH_PINS.is_empty(), "compared nothing");
    for (name, pin) in DET_MATH_PINS {
        assert_eq!(*pin, alice_det_math::function_pin(name), "{name}");
    }
}

// ── (d') the peer entries ───────────────────────────────────────────────────

/// Each peer's entry in the fold is its entry in PHYSICS_PEER_IDS, and the
/// table names alice-analytics and alice-ml.
#[test]
fn the_peer_entries_are_the_peer_table() {
    let t = table();
    let names: Vec<&str> = PHYSICS_PEER_IDS.iter().map(|p| p.0).collect();
    assert_eq!(names, ["alice-analytics", "alice-ml"]);
    for (peer, id) in PHYSICS_PEER_IDS {
        assert_eq!(t.get(peer).map(|d| hex(d)), Some(hex(id)), "{peer}");
    }
}

/// Under the peer's feature, its entry is the identifier the resolved peer
/// exports (a peer whose identifier moved reddens here first).
#[cfg(feature = "analytics")]
#[test]
fn the_alice_analytics_entry_is_its_exported_identifier() {
    assert_eq!(
        check_peer(
            "test",
            "alice-analytics",
            &alice_analytics::semantics::ANALYTICS_SEMANTICS_ID
        ),
        Ok(())
    );
}

/// Under `neural`, the alice-ml entry is the identifier the resolved alice-ml
/// exports.
#[cfg(feature = "neural")]
#[test]
fn the_alice_ml_entry_is_its_exported_identifier() {
    assert_eq!(
        check_peer("test", "alice-ml", &alice_ml::semantics::ML_SEMANTICS_ID),
        Ok(())
    );
}

/// A peer identifier other than the expected one is the mismatch naming both.
#[test]
fn another_peer_identifier_is_a_mismatch_naming_both() {
    let found = [0x5a; 32];
    let err = check_peer("analytics_bridge", "alice-analytics", &found).unwrap_err();
    assert_eq!(
        err,
        PeerMismatch {
            bridge: "analytics_bridge",
            peer: "alice-analytics",
            found,
            expected: PHYSICS_PEER_IDS[0].1,
        }
    );
    let text = err.to_string();
    assert!(
        text.contains(&hex(&found)) && text.contains(&hex(&PHYSICS_PEER_IDS[0].1)),
        "{text}"
    );
    for i in 0..32 {
        let mut near = PHYSICS_PEER_IDS[0].1;
        near[i] ^= 0x80;
        assert!(
            check_peer("t", "alice-analytics", &near).is_err(),
            "byte {i}"
        );
    }
}

// ── (e) the pinned value, the same in every feature set ─────────────────────

#[test]
fn the_identifier_is_pinned_and_independent_of_features() {
    let recomputed = fold_all(&all_entries()).expect("the table folds");
    assert_eq!(hex(&recomputed), PINNED_ID_HEX);
    assert_eq!(hex(&PHYSICS_SEMANTICS_ID), PINNED_ID_HEX);
    // the doc states the hex form too
    let src = read("src/semantics.rs");
    assert!(
        src.matches(PINNED_ID_HEX).count() >= 3,
        "the hex form in src/semantics.rs is not the pinned value"
    );
}

#[test]
fn the_table_and_identifier_are_not_behind_a_cfg() {
    let code = blank_literals(&read("src/semantics.rs"));
    assert!(code.contains("pub const PHYSICS_SEMANTICS_ID"));
    assert!(code.contains("pub const PHYSICS_SEMANTICS_PINS"));
    assert!(!code.contains("cfg"), "src/semantics.rs contains a cfg");
    let lib = blank_literals(&read("src/lib.rs"));
    let mut seen = 0;
    let lines: Vec<&str> = lib.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t == "pub mod semantics;" || t.starts_with("pub use semantics::") {
            seen += 1;
            let attr = lines[..i]
                .iter()
                .rev()
                .map(|l| l.trim())
                .take_while(|l| l.starts_with("#[") || l.is_empty())
                .any(|l| l.contains("cfg"));
            assert!(!attr, "src/lib.rs line {}: `{t}` is behind a cfg", i + 1);
        }
    }
    assert_eq!(
        seen, 2,
        "expected `pub mod semantics;` and its re-export in src/lib.rs"
    );
}

// ── (f) what the fold separates and what it ignores ─────────────────────────

/// SHA-256 over u32 BE length ‖ name ‖ digest, computed outside this crate
/// for `[("a", [0; 32]), ("b", [0xff; 32])]`.
#[test]
fn the_fold_matches_a_known_answer() {
    let id = fold(&[("a", [0u8; 32]), ("b", [0xffu8; 32])]).unwrap();
    assert_eq!(
        hex(&id),
        "824ff1276f3b99b079e47a648bb1b22fc67d1164f3f72ca399874f10ece7515b"
    );
}

#[test]
fn one_changed_bit_in_any_entry_changes_the_identifier() {
    let base = fold(PHYSICS_SEMANTICS_PINS).unwrap();
    let mut ids = BTreeSet::from([base]);
    let mut flips = 0usize;
    for i in 0..PHYSICS_SEMANTICS_PINS.len() {
        let spots: BTreeSet<(usize, u8)> = [(0, 0), (31, 7), (i % 32, (i % 8) as u8)].into();
        for (byte, bit) in spots {
            let mut t = PHYSICS_SEMANTICS_PINS.to_vec();
            t[i].1[byte] ^= 1 << bit;
            ids.insert(fold(&t).unwrap());
            flips += 1;
        }
    }
    // every flip gives its own identifier, different from the base, also for
    // the combinations that share one digest
    assert_eq!(ids.len(), flips + 1);
}

#[test]
fn the_order_of_the_entries_does_not_matter() {
    let base = fold(PHYSICS_SEMANTICS_PINS).unwrap();
    let mut rev = PHYSICS_SEMANTICS_PINS.to_vec();
    rev.reverse();
    assert_eq!(fold(&rev).unwrap(), base);
    for k in 1..PHYSICS_SEMANTICS_PINS.len() {
        let mut rot = PHYSICS_SEMANTICS_PINS.to_vec();
        rot.rotate_left(k);
        assert_eq!(fold(&rot).unwrap(), base, "rotation {k}");
    }
}

#[test]
fn a_repeated_or_malformed_name_is_rejected() {
    let mut dup = PHYSICS_SEMANTICS_PINS.to_vec();
    dup.push(PHYSICS_SEMANTICS_PINS[0]);
    assert!(fold(&dup).unwrap_err().contains("twice"));
    // the same name with another digest is a repeat too
    let mut dup2 = PHYSICS_SEMANTICS_PINS.to_vec();
    dup2.push((PHYSICS_SEMANTICS_PINS[3].0, [7u8; 32]));
    assert!(fold(&dup2).is_err());
    assert!(fold(&[("", [0u8; 32])]).is_err());
    assert!(fold(&[("caf\u{e9}", [0u8; 32])]).is_err());
    assert!(fold(&[]).is_err());
}

/// `"a" ‖ P ‖ "bb" ‖ Q` and `"aa" ‖ R ‖ "b" ‖ Q` are the same bytes for
/// `P = 'a' ‖ R[..31]` and `R[31] = 'b'`: two different sorted tables that
/// collide without the length prefix.
#[test]
fn the_length_prefix_separates_tables_that_would_otherwise_collide() {
    let mut r = [0u8; 32];
    for (i, x) in r.iter_mut().enumerate() {
        *x = 0x40 + i as u8;
    }
    r[31] = b'b';
    let mut p = [0u8; 32];
    p[0] = b'a';
    p[1..].copy_from_slice(&r[..31]);
    let q = [0x5au8; 32];
    let t1: [(&str, [u8; 32]); 2] = [("a", p), ("bb", q)];
    let t2: [(&str, [u8; 32]); 2] = [("aa", r), ("b", q)];
    let concat = |t: &[(&str, [u8; 32])]| -> Vec<u8> {
        t.iter()
            .flat_map(|(n, d)| n.bytes().chain(d.iter().copied()))
            .collect()
    };
    assert_eq!(
        concat(&t1),
        concat(&t2),
        "the pair does not collide unprefixed"
    );
    assert_ne!(t1, t2);
    assert_ne!(fold(&t1).unwrap(), fold(&t2).unwrap());
}

// ── the locator itself ──────────────────────────────────────────────────────

#[test]
fn the_locator_follows_helpers_and_ignores_comments_and_unasserted_constants() {
    // `@[` stands for an attribute, so the status generators that scan this
    // file do not count the fixture's functions as tests of their own
    let fixture = r##"
const A: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const B: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const W: u64 = 0x0123_4567_89ab_cdef;
fn check(h: &str) { assert_eq!(h, A); }
@[test]
fn via_helper() { let b = B; check("x"); println!("{}", b); }
@[test]
fn word_only() { assert_eq!(1, W); }
@[test]
fn word_and_sha() { assert_eq!(1, W); assert_eq!("", B); }
@[test]
@[ignore = "off"]
fn ignored() { assert_eq!("", A); }
// fn commented() { assert_eq!("", B); }
"##;
    let raw = &fixture.replace("@[", "#[");
    assert_eq!(golden_of(raw, "via_helper").unwrap(), [0x11; 32]);
    assert_eq!(golden_of(raw, "word_only").unwrap(), [0x22; 32]);
    assert!(golden_of(raw, "ignored").is_err());
    assert!(golden_of(raw, "commented").is_err());
}

// ── (f) one identifier per alice-det-math generation ───────────────────────

/// alice-det-math 0.5.0, the oldest generation with a row in `PHYSICS_SEMANTICS_BY_DET_MATH`
const DET_MATH_0_5_0: &str = "135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000";

/// The first generation an entry of `PHYSICS_SEMANTICS_PINS` belongs to
#[derive(Clone, Copy, Debug)]
enum Since {
    /// The generation whose row of `PHYSICS_SEMANTICS_BY_DET_MATH` has this det-math identifier
    /// (hex), and every later one
    DetMath(&'static str),
    /// Only builds that fold the det-math functions one by one (this build): no recorded row of an
    /// earlier generation holds it
    FunctionPins,
}

/// The first generation of every entry, so that an entry added later never changes the identifier
/// recorded for an earlier generation: `pins_under` keeps an entry only under the generations from
/// its own on. A new entry is one more row here (a missing row fails
/// `every_entry_names_the_generation_it_was_added_in`).
const SINCE: &[(&str, Since)] = &[
    ("alice-analytics", Since::DetMath(DET_MATH_0_5_0)),
    ("alice-ml", Since::DetMath(DET_MATH_0_5_0)),
    ("Xpbd step", Since::DetMath(DET_MATH_0_5_0)),
    ("joint break", Since::DetMath(DET_MATH_0_5_0)),
    ("Xpbd step_n", Since::DetMath(DET_MATH_0_5_0)),
    ("Xpbd step_parallel", Since::DetMath(DET_MATH_0_5_0)),
    ("Xpbd step_with_bridge", Since::DetMath(DET_MATH_0_5_0)),
    ("Xpbd substep_with_bridge", Since::DetMath(DET_MATH_0_5_0)),
    ("Tgs step", Since::DetMath(DET_MATH_0_5_0)),
    ("Tgs step_n", Since::DetMath(DET_MATH_0_5_0)),
    ("contacts", Since::DetMath(DET_MATH_0_5_0)),
    ("distance constraint", Since::DetMath(DET_MATH_0_5_0)),
    ("joint", Since::DetMath(DET_MATH_0_5_0)),
    ("continuous collision", Since::DetMath(DET_MATH_0_5_0)),
    ("sleeping", Since::DetMath(DET_MATH_0_5_0)),
    ("broadphase Bvh", Since::DetMath(DET_MATH_0_5_0)),
    ("broadphase DynamicTree", Since::DetMath(DET_MATH_0_5_0)),
    ("broadphase Hybrid", Since::DetMath(DET_MATH_0_5_0)),
    ("participant", Since::DetMath(DET_MATH_0_5_0)),
    ("cloth", Since::DetMath(DET_MATH_0_5_0)),
    ("cloth fold", Since::FunctionPins),
    ("fluid pbf", Since::FunctionPins),
    ("fluid friction", Since::FunctionPins),
    ("fluid pair balance", Since::FunctionPins),
    ("fluid ground resistance", Since::FunctionPins),
    ("held drops", Since::FunctionPins),
    ("cloth damping rate", Since::FunctionPins),
    ("cloth resident", Since::FunctionPins),
    ("cloth body contact", Since::FunctionPins),
    ("cloth self contact", Since::FunctionPins),
    ("mpm2d walls", Since::FunctionPins),
    ("dynamic vehicle", Since::FunctionPins),
    ("dynamic vehicle without aerodynamics", Since::FunctionPins),
    ("physics2d", Since::DetMath(DET_MATH_0_5_0)),
    ("secondary chain", Since::DetMath(DET_MATH_0_5_0)),
    (
        "step_parallel shared-body order",
        Since::DetMath(DET_MATH_0_5_0),
    ),
    ("installed bridge", Since::DetMath(DET_MATH_0_5_0)),
    ("sleep by time", Since::DetMath(DET_MATH_0_5_0)),
    ("overflow flag", Since::DetMath(DET_MATH_0_5_0)),
    ("static plane", Since::FunctionPins),
    ("sdf collider contacts", Since::FunctionPins),
    ("law output: anomaly", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: binding_api", Since::FunctionPins),
    (
        "law output: convex_decompose",
        Since::DetMath(DET_MATH_0_5_0),
    ),
    ("law output: erosion", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: fracture", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: heatmap", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: particle landing", Since::FunctionPins),
    ("law output: phase_change", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: pressure", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: privacy", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: sdf_character", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: sdf_ccd", Since::FunctionPins),
    ("law output: sdf_collider", Since::DetMath(DET_MATH_0_5_0)),
    (
        "law output: sdf_destruction",
        Since::DetMath(DET_MATH_0_5_0),
    ),
    ("law output: sdf_fem_mesh", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: sdf_sph", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: sdf_wind_field", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: shape", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: sim_field", Since::DetMath(DET_MATH_0_5_0)),
    (
        "law output: sim_modifier observe",
        Since::DetMath(DET_MATH_0_5_0),
    ),
    ("law output: sketch", Since::DetMath(DET_MATH_0_5_0)),
    (
        "law output: tgs oriented 6dof hooks",
        Since::DetMath(DET_MATH_0_5_0),
    ),
    ("law output: thermal", Since::DetMath(DET_MATH_0_5_0)),
    ("law output: thin_wall", Since::DetMath(DET_MATH_0_5_0)),
    (
        "law output: transient_thermal",
        Since::DetMath(DET_MATH_0_5_0),
    ),
];

/// Position of a generation in time: the row index in `PHYSICS_SEMANTICS_BY_DET_MATH`, or after
/// every row for the per-function builds
fn order(since: Since) -> usize {
    match since {
        Since::DetMath(h) => PHYSICS_SEMANTICS_BY_DET_MATH
            .iter()
            .position(|(d, _)| *d == unhex32(h))
            .unwrap_or_else(|| panic!("det-math {h} has no row")),
        Since::FunctionPins => PHYSICS_SEMANTICS_BY_DET_MATH.len(),
    }
}

fn since_of(name: &str) -> Since {
    SINCE
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, s)| *s)
        .or_else(|| {
            RETIRED
                .iter()
                .find(|(n, _, _)| *n == name)
                .map(|(_, _, s)| *s)
        })
        .unwrap_or_else(|| panic!("{name} has no row in SINCE or RETIRED"))
}

/// Entries a later version removed from `PHYSICS_SEMANTICS_PINS`: (name, the digest it held, the
/// first generation it belongs to). Each is held until 6.0.0, the version that removed it: the
/// identifiers recorded for the generations before fold it, so `pins_under` keeps it for them.
/// 6.0.0 merged `try_step` into `step` and `try_step_parallel` into `step_parallel`; the merged
/// entries give the same bits, which `the_retired_try_step_pins_hold_their_step_rows` checks.
const RETIRED: &[(&str, &str, Since)] = &[
    (
        "Xpbd try_step",
        "591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f",
        Since::DetMath(DET_MATH_0_5_0),
    ),
    (
        "Xpbd try_step_parallel",
        "591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f",
        Since::DetMath(DET_MATH_0_5_0),
    ),
    (
        "Tgs try_step",
        "852bbcfa66f1919f88cef05666273d6111999d9e78bb59e6b84615ba2a1f9369",
        Since::DetMath(DET_MATH_0_5_0),
    ),
];

/// The step row each retired `try_step` pin held the bits of, at 6.0.0. The pins table runs
/// `Xpbd step` on its own one-frame scene (`a96d8e7e…`); `Xpbd try_step` was pinned on the
/// path scene, the one `Xpbd step_n` runs, whose `step` digest is `GOLDEN_XPBD_STEP` in
/// `tests/determinism_golden_paths.rs` (`591fe674…`), so its row is `Xpbd step_n`.
const RETIRED_AS: &[(&str, &str)] = &[
    ("Xpbd try_step", "Xpbd step_n"),
    ("Xpbd try_step_parallel", "Xpbd step_parallel"),
    ("Tgs try_step", "Tgs step"),
];

/// Each retired `try_step` digest equals the digest its merged step row holds now: the merged
/// `step` / `step_parallel` produce what `try_step` / `try_step_parallel` produced (the golden
/// paths of `tests/determinism_golden_paths.rs` pin the step rows). A retired name is no current
/// entry, and every retired pin has its step row.
#[test]
fn the_retired_try_step_pins_hold_their_step_rows() {
    assert!(!RETIRED.is_empty(), "no retired pin (compared nothing)");
    let mut compared = 0;
    for (name, digest, _) in RETIRED {
        assert!(
            PHYSICS_SEMANTICS_PINS.iter().all(|(n, _)| n != name),
            "{name} is retired and still a current entry"
        );
        let (_, row) = RETIRED_AS
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} names no step row"));
        let (_, current) = PHYSICS_SEMANTICS_PINS
            .iter()
            .find(|(n, _)| n == row)
            .unwrap_or_else(|| panic!("{row} is not a current entry"));
        assert_eq!(hex(current), *digest, "{name} against {row}");
        compared += 1;
    }
    assert_eq!(
        compared,
        RETIRED_AS.len(),
        "a step row names no retired pin"
    );
}

/// Every entry names the generation it was added in, the names are exactly the entries, each
/// generation is a known row, and an entry of this build only is left out of every earlier row
#[test]
fn every_entry_names_the_generation_it_was_added_in() {
    let entries: BTreeSet<&str> = PHYSICS_SEMANTICS_PINS.iter().map(|(n, _)| *n).collect();
    let named: BTreeSet<&str> = SINCE.iter().map(|(n, _)| *n).collect();
    assert_eq!(named.len(), SINCE.len(), "an entry is in SINCE twice");
    assert_eq!(
        named, entries,
        "SINCE names the entries of PHYSICS_SEMANTICS_PINS"
    );
    let mut compared = 0;
    let retired = RETIRED.iter().map(|(n, _, s)| (*n, *s));
    for (name, since) in SINCE.iter().copied().chain(retired) {
        let at = order(since);
        for (i, (det, _)) in PHYSICS_SEMANTICS_BY_DET_MATH.iter().enumerate() {
            let held = pins_under(*det).iter().any(|(n, _)| *n == name);
            assert_eq!(held, i >= at, "{name} under row {i}");
            compared += 1;
        }
    }
    assert!(compared > 0, "no (entry, generation) compared");
    assert_eq!(
        order(since_of("cloth fold")),
        PHYSICS_SEMANTICS_BY_DET_MATH.len()
    );
}

/// The pins of an earlier generation: its whole det-math identifier as the `alice-det-math`
/// entry (those generations folded alice-det-math as a whole), the values recorded under it, and
/// only the entries that generation had (`SINCE`).
fn pins_under(det_math: [u8; 32]) -> Vec<(&'static str, [u8; 32])> {
    let at = PHYSICS_SEMANTICS_BY_DET_MATH
        .iter()
        .position(|(d, _)| *d == det_math)
        .expect("an earlier generation with a row");
    PHYSICS_SEMANTICS_PINS
        .iter()
        .copied()
        .chain(RETIRED.iter().map(|(n, d, _)| (*n, unhex32(d))))
        .filter(|(n, _)| order(since_of(n)) <= at)
        .chain([(DET_MATH, det_math)])
        .map(|(n, d)| {
            if n == DET_MATH {
                return (n, det_math);
            }
            let recorded = PHYSICS_PINS_BY_DET_MATH
                .iter()
                .find(|(det, name, _)| *det == det_math && *name == n)
                .map(|(_, _, digest)| *digest);
            (n, recorded.unwrap_or(d))
        })
        .collect()
}

/// The per-generation pins are well formed: there is at least one, each names a row of an
/// earlier generation (not this build's) and an existing pin other than the det-math entry, no
/// (generation, pin) appears twice, and each differs from the pin's current value (an entry equal
/// to it would be no entry)
#[test]
fn the_pins_recorded_under_earlier_generations_are_well_formed() {
    assert!(
        !PHYSICS_PINS_BY_DET_MATH.is_empty(),
        "no pin recorded under an earlier generation (compared nothing)"
    );
    let mut seen = BTreeSet::new();
    for (det, name, digest) in PHYSICS_PINS_BY_DET_MATH {
        assert!(
            PHYSICS_SEMANTICS_BY_DET_MATH.iter().any(|(d, _)| d == det),
            "{name}: det-math {} has no row",
            hex(det)
        );
        assert_ne!(
            *det,
            alice_det_math::SEMANTICS_ID,
            "{name}: recorded under this build's own generation"
        );
        assert_ne!(
            *name, DET_MATH,
            "the det-math entry is the generation itself"
        );
        let current = PHYSICS_SEMANTICS_PINS
            .iter()
            .copied()
            .chain(RETIRED.iter().map(|(n, d, _)| (*n, unhex32(d))))
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} is not a pin, current or retired"));
        assert_ne!(
            current.1,
            *digest,
            "{name}: the value recorded under det-math {} is the current one",
            hex(det)
        );
        assert!(
            seen.insert((*det, *name)),
            "{name} twice under det-math {}",
            hex(det)
        );
    }
}

/// Every row is the fold of the pins under its det-math generation, checked
/// in one build (the other generations are not resolved here).
#[test]
fn every_row_is_the_fold_under_its_det_math_generation() {
    assert!(!PHYSICS_SEMANTICS_BY_DET_MATH.is_empty());
    for (det_math, id) in PHYSICS_SEMANTICS_BY_DET_MATH {
        assert_eq!(
            hex(&fold(&pins_under(*det_math)).expect("folds")),
            hex(id),
            "row for det-math {}",
            hex(det_math)
        );
    }
}

/// The rows are earlier generations only (this build folds the functions it calls, so the
/// resolved det-math has no row and the identifier is no row), each generation has one row, and
/// the rows of earlier generations stay (0.5.0 and 0.5.1).
#[test]
fn the_rows_are_earlier_generations_and_stay() {
    assert!(!PHYSICS_SEMANTICS_BY_DET_MATH
        .iter()
        .any(|(det, _)| *det == alice_det_math::SEMANTICS_ID));
    assert!(!PHYSICS_SEMANTICS_BY_DET_MATH
        .iter()
        .any(|(_, id)| *id == PHYSICS_SEMANTICS_ID));
    let keys: BTreeSet<[u8; 32]> = PHYSICS_SEMANTICS_BY_DET_MATH.iter().map(|r| r.0).collect();
    assert_eq!(
        keys.len(),
        PHYSICS_SEMANTICS_BY_DET_MATH.len(),
        "a generation has two rows"
    );
    for det in [
        "135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000",
        "85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315",
    ] {
        assert!(keys.contains(&unhex32(det)), "no row for det-math {det}");
    }
}

/// The earlier identifiers a cross-version oracle covers: `(identifier, the test that restores a
/// snapshot written by that release and steps it to the release's own bits)`, one row for each
/// entry of `PREVIOUS_PHYSICS_SEMANTICS_IDS` and none for an identifier that left it.
const COVERED_BY_A_CROSS_VERSION_ORACLE: &[(&str, &str)] = &[(
    "2529705ab014d820216d99c7b1b4335b2a0f29ec11daa1c6144a33cd1f252658",
    "tests/world_snapshot_xv_2529705a.rs::a_state_of_9_0_0_steps_here_to_the_bits_9_0_0_stepped_to",
)];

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
        "40110118b5361f4f7a49fb9c8b1b46df78282ee1a0bbd0b2ad059db0d1123cf5",
        "tests/world_snapshot_xv_b79b260a.rs::a_state_under_the_identifier_of_8_2_0_is_refused",
    ),
];

/// Why `test` (`<file>::<fn>`) is not a test that runs: `source` gives the text of a file, `None`
/// when there is none
fn not_a_running_test(test: &str, source: impl Fn(&str) -> Option<String>) -> Option<String> {
    let Some((file, name)) = test.split_once("::") else {
        return Some(format!("{test:?} is not <file>::<fn>"));
    };
    let Some(text) = source(file) else {
        return Some(format!("{file} does not exist"));
    };
    let code = blank_literals(&text);
    let Some(at) = code.find(&format!("\nfn {name}(")) else {
        return Some(format!("{file} has no fn {name}"));
    };
    // the lines above the function, up to the end of the item before it
    let above = code[..at].rsplit(['}', ';']).next().unwrap_or("");
    if !above.contains("#[test]") {
        return Some(format!("{test} is not a #[test]"));
    }
    (above.contains("ignore") || above.contains("cfg"))
        .then(|| format!("{test} is ignored or behind a cfg"))
}

/// What is wrong between the listed earlier identifiers and the rows that name their oracles
fn oracle_problems(
    listed: &[[u8; 32]],
    rows: &[(&str, &str)],
    source: impl Fn(&str) -> Option<String>,
) -> Vec<String> {
    let mut out = Vec::new();
    for id in listed {
        let n = rows.iter().filter(|(h, _)| unhex32(h) == *id).count();
        if n != 1 {
            out.push(format!("{} is listed and has {n} rows", hex(id)));
        }
    }
    for (h, test) in rows {
        if !listed.contains(&unhex32(h)) {
            out.push(format!("{h} has a row and is not listed"));
        }
        out.extend(not_a_running_test(test, &source));
    }
    out
}

/// Every earlier identifier this build accepts has a row, and the row names a test that exists.
/// The list may hold none, so the identifiers that left it are looked at too
#[test]
fn every_accepted_earlier_identifier_names_a_test_that_exists() {
    let on_disk = |file: &str| std::fs::read_to_string(root().join(file)).ok();
    assert_eq!(
        oracle_problems(
            PREVIOUS_PHYSICS_SEMANTICS_IDS,
            COVERED_BY_A_CROSS_VERSION_ORACLE,
            on_disk
        ),
        Vec::<String>::new()
    );
    let left: Vec<[u8; 32]> = LEFT_THE_LIST.iter().map(|(h, _)| unhex32(h)).collect();
    assert_eq!(left.len(), 4);
    assert_eq!(
        oracle_problems(&left, LEFT_THE_LIST, on_disk),
        Vec::<String>::new()
    );
    for id in left {
        assert!(
            !PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&id),
            "{}",
            hex(&id)
        );
    }

    // the check itself: an invented name, a row missing, a row left over and a test that does not
    // run are each reported
    let (id, other) = ([7u8; 32], [8u8; 32]);
    let (h, o) = (hex(&id), hex(&other));
    let text = "\n#[test]\nfn runs() {}\n\n#[test]\n#[ignore = \"x\"]\nfn ignored() {}\n\nfn plain() {}\n\n// fn said() {}\n";
    let file = |f: &str| (f == "tests/t.rs").then(|| text.to_string());
    let count =
        |listed: &[[u8; 32]], rows: &[(&str, &str)]| oracle_problems(listed, rows, file).len();
    assert_eq!(count(&[id], &[(&h, "tests/t.rs::runs")]), 0);
    for bad in [
        "tests/t.rs::invented",
        "tests/none.rs::runs",
        "tests/t.rs::ignored",
        "tests/t.rs::plain",
        "tests/t.rs::said",
        "runs",
    ] {
        assert_eq!(count(&[id], &[(&h, bad)]), 1, "{bad}");
    }
    assert_eq!(count(&[id], &[]), 1, "a row is missing");
    assert_eq!(
        count(&[id, other], &[(&h, "tests/t.rs::runs")]),
        1,
        "a row is missing for one of two"
    );
    assert_eq!(
        count(&[id], &[(&h, "tests/t.rs::runs"), (&o, "tests/t.rs::runs")]),
        1,
        "a row is left over"
    );
    assert_eq!(count(&[], &[]), 0, "a list without entries needs no row");
}

/// The pin that 9.0.0 moved, with its value in 8.0.0, 8.1.0 and 8.2.0: a solid in a block of
/// water, where those builds missed pairs of particles
const MOVED_IN_9_0_0: (&str, &str) = (
    "law output: binding_api",
    "f4fa6abc48f8652652a0d940c35c3d9580713d8fbe55d79a65d67aae97e25ae4",
);

/// The entries without the pins added since, and with the moved pins put back, fold to the
/// identifiers 8.0.0, 8.1.0, 8.2.0 and 9.0.0 stamped: every other pinned path steps to the bits it
/// had there
fn fold_without(left_out: &[&str], put_back: &[(&str, &str)]) -> String {
    let all = all_entries();
    let mut before: Vec<_> = all
        .iter()
        .filter(|(n, _)| !left_out.contains(&n.as_str()))
        .cloned()
        .collect();
    for (name, was) in put_back {
        let moved: Vec<_> = before.iter_mut().filter(|(n, _)| n == name).collect();
        assert_eq!(moved.len(), 1, "one entry is {name}");
        for entry in moved {
            assert_ne!(entry.1, unhex32(was), "{name} did not move");
            entry.1 = unhex32(was);
        }
    }
    assert_eq!(before.len() + left_out.len(), all.len());
    hex(&fold_all(&before).expect("folds"))
}

#[test]
fn the_pins_without_the_fluid_friction_fold_to_the_identifier_of_8_0_0() {
    assert_eq!(
        fold_without(
            &[
                "fluid friction",
                "held drops",
                "fluid pair balance",
                "fluid ground resistance"
            ],
            &[MOVED_IN_9_0_0]
        ),
        "b79b260a0c9a76918559f1c127659ac09c7d2f3d9624823b90ebfd45226dadb1"
    );
}

#[test]
fn the_pins_without_the_held_drops_fold_to_the_identifier_of_8_1_0() {
    assert_eq!(
        fold_without(
            &[
                "held drops",
                "fluid pair balance",
                "fluid ground resistance"
            ],
            &[MOVED_IN_9_0_0]
        ),
        "bdb72ddc774273be6501aed90203551c878972b8f558e7db7caf2a88ff948089"
    );
}

#[test]
fn the_pins_without_the_fluid_pair_balance_fold_to_the_identifier_of_8_2_0() {
    assert_eq!(
        fold_without(
            &["fluid pair balance", "fluid ground resistance"],
            &[MOVED_IN_9_0_0]
        ),
        "40110118b5361f4f7a49fb9c8b1b46df78282ee1a0bbd0b2ad059db0d1123cf5"
    );
}

#[test]
fn the_pins_without_the_ground_resistance_fold_to_the_identifier_of_9_0_0() {
    assert_eq!(
        fold_without(&["fluid ground resistance"], &[]),
        "2529705ab014d820216d99c7b1b4335b2a0f29ec11daa1c6144a33cd1f252658"
    );
}

/// Stepping paths pinned after the 3.x releases (their folds did not hold them), left out of the
/// fold that reproduces the identifiers 3.x stamped, as the peer and Law output entries are
const PINNED_AFTER_3X: &[&str] = &[
    "secondary chain",
    "sleep by time",
    "overflow flag",
    "joint break",
    "static plane",
    "sdf collider contacts",
];

/// An identifier of an earlier `alice-det-math` generation (a row of another generation, or the
/// fold of its pins before the peer and Law output entries were folded, as 3.x stamped) is in
/// `PREVIOUS_PHYSICS_SEMANTICS_IDS` only if a cross-version oracle covers it, and this build's own
/// identifier never is
#[test]
fn an_earlier_generation_id_is_previous_only_with_a_cross_version_oracle() {
    assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&PHYSICS_SEMANTICS_ID));
    let mut earlier: Vec<[u8; 32]> = Vec::new();
    for (det_math, row) in PHYSICS_SEMANTICS_BY_DET_MATH {
        if *det_math == alice_det_math::SEMANTICS_ID {
            continue;
        }
        earlier.push(*row);
        let before_peers: Vec<_> = pins_under(*det_math)
            .into_iter()
            .filter(|(n, _)| {
                !PHYSICS_PEER_IDS.iter().any(|p| p.0 == *n)
                    && !n.starts_with(LAW_OUTPUT)
                    && !PINNED_AFTER_3X.contains(n)
            })
            .collect();
        earlier.push(fold(&before_peers).expect("folds"));
    }
    // the identifiers the 3.x releases stamped are among them (3.1.0 and 3.0.x)
    for released in [
        "79ca52976f404dfb453908970ebe45f584970ff9344a56a06aae3fc9c3c38108",
        "cd9aa3b89257fc8b3e5d6714362ce4e52d4ff142baf30de2f80324e44bdd3469",
    ] {
        assert!(
            earlier.contains(&unhex32(released)),
            "{released} is not an earlier generation's id"
        );
    }
    let mut compared = 0;
    for id in &earlier {
        let covered = COVERED_BY_A_CROSS_VERSION_ORACLE
            .iter()
            .any(|(h, _)| unhex32(h) == *id);
        assert!(
            covered || !PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(id),
            "{} is an earlier generation's identifier in PREVIOUS_PHYSICS_SEMANTICS_IDS with no cross-version oracle",
            hex(id)
        );
        compared += 1;
    }
    assert!(compared > 0, "no earlier identifier compared");
    for id in PREVIOUS_PHYSICS_SEMANTICS_IDS {
        assert!(
            COVERED_BY_A_CROSS_VERSION_ORACLE
                .iter()
                .any(|(h, _)| unhex32(h) == *id),
            "{} is in PREVIOUS_PHYSICS_SEMANTICS_IDS with no cross-version oracle",
            hex(id)
        );
    }
}
