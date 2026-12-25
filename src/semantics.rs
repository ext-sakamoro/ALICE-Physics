//! Content hash of the stepping semantics: [`PHYSICS_SEMANTICS_ID`].
//!
//! The determinism goldens under `tests/determinism_*.rs` pin the bits a world
//! has after it is stepped, one digest per stepping path. This module folds
//! those digests, plus the identifier of each `alice-det-math` function the
//! crate calls ([`DET_MATH_PINS`]), into one 32-byte value.
//! Two builds with the same identifier step every pinned path to the same
//! bits; a build that steps any of them differently has a different value.
//!
//! # Hex form (earlier `alice-det-math` generations in [`PHYSICS_SEMANTICS_BY_DET_MATH`])
//!
//! ```text
//! e91ee3f181616ab9dea506189c1b6972ffc89b150b38e0a6cf3a65c10ca52cb4
//! ```
//!
//! # Entries
//!
//! [`PHYSICS_SEMANTICS_PINS`] has one entry per row of the `PINS` table of
//! `tests/determinism_golden_coverage.rs`, named by the
//! combination that row pins, with the SHA-256 golden of the test it names,
//! plus one entry per Law output: the golden of
//! `tests/determinism_law_outputs.rs` for each src file that calls the Law
//! max / min / clamp (named `"law output: <file>"`, listed in its
//! `LAW_OUTPUT_PINS` table; a file with such a call and no row fails there),
//! plus one entry per optional Law-bearing peer this crate exchanges values
//! with ([`PHYSICS_PEER_IDS`]: `"alice-analytics"`, `"alice-ml"`). The fold
//! also takes one entry per `alice-det-math` function the crate calls
//! ([`DET_MATH_FUNCTIONS`]), named `det-math <function>`, holding that
//! function's identifier ([`DET_MATH_PINS`], compared with
//! `alice_det_math::function_pin` at compile time): a function of
//! `alice-det-math` the crate does not call moves nothing.
//! **A peer's identifier moving moves this identifier, by design**: a world
//! stepped by this build and handed to a peer of another arithmetic is a
//! different exchange.
//! Several combinations share one digest (for example `step` and `step_n`
//! give the same bits); each is still its own entry, so the set of pinned
//! paths is part of the value. 6.0.0 merged `try_step` into `step` and
//! `try_step_parallel` into `step_parallel` and removed their entries
//! (`tests/physics_semantics_id.rs` keeps their digests as retired pins, so
//! the identifiers of earlier generations still refold).
//!
//! `physics2d` is pinned by a `u64` digest; its entry is the SHA-256 of the
//! same final state (`EXPECTED_SHA256` in
//! `tests/determinism_physics2d_step_digest.rs`).
//!
//! The rows the coverage table lists as known gaps (stepping combinations
//! that no golden pins yet) are not entries. **The identifier therefore
//! changes when a gap is filled (a row moves from the gaps to the pins) or
//! when a pin is moved (a golden is re-recorded)**, and it does not notice a
//! change on a path that has no golden.
//!
//! # Fold
//!
//! The same procedure as the `SEMANTICS_ID` fold of `alice-det-math`: sort
//! the entries by name (ascending byte order), reject an empty table, a
//! repeated name, an empty name or a name that is not ASCII, then SHA-256
//! over, for each entry in that order, the name length as 4 bytes
//! big-endian (`u32`), the name bytes, and the 32 digest bytes. The length
//! prefix keeps two different tables from producing the same byte stream;
//! sorting makes the value independent of the order the table is written in.
//!
//! # Independent of cargo features
//!
//! The table and the identifier are constants that no `cfg` gates. The
//! entries of the paths that need a feature to run (`step_parallel` with
//! `parallel`, `step_with_bridge` and
//! `substep_with_bridge` with `gpu-solver-bridge`) are always present, so a
//! build with any feature set reports the same identifier.
//!
//! # Checked by
//!
//! `tests/physics_semantics_id.rs` reads every digest from the golden test
//! the coverage table names (the source, not a copy), checks that the entry
//! names are exactly the pinned combinations and the peers, that each
//! [`DET_MATH_PINS`] entry is the resolved `alice-det-math`'s, and recomputes
//! the fold. Re-recording order after an intended change of a stepping
//! path: update the golden first, then the entry here, then the identifier.

/// Decodes 64 hex digits into 32 bytes at compile time; anything else is a
/// compile error.
pub(crate) const fn hex32(s: &str) -> [u8; 32] {
    const fn nibble(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("not a lower-case hex digit"),
        }
    }
    let b = s.as_bytes();
    assert!(b.len() == 64, "a digest is 64 hex digits");
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = nibble(b[2 * i]) * 16 + nibble(b[2 * i + 1]);
        i += 1;
    }
    out
}

/// The `(name, digest)` entries [`PHYSICS_SEMANTICS_ID`] folds besides
/// [`DET_MATH_PINS`]: one per pinned stepping combination, Law output and
/// peer. See the module documentation for where each digest comes from.
pub const PHYSICS_SEMANTICS_PINS: &[(&str, [u8; 32])] = &[
    (
        "Xpbd step",
        hex32("a96d8e7e2c25bef0fe6775a6189346c3fee5d54f4b235d1858b9d70efe0a6a44"),
    ),
    (
        "joint break",
        hex32("0c4bc8ab05d7b646dec0a0c30b151872353081b650191d075554e67dec3cb015"),
    ),
    (
        "Xpbd step_n",
        hex32("591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f"),
    ),
    (
        "Xpbd step_parallel",
        hex32("591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f"),
    ),
    (
        "Xpbd step_with_bridge",
        hex32("ba1f98c44be71f65865464cb24907e12d8fc9e53322e3a298a8ab2cf652e63bc"),
    ),
    (
        "Xpbd substep_with_bridge",
        hex32("ba1f98c44be71f65865464cb24907e12d8fc9e53322e3a298a8ab2cf652e63bc"),
    ),
    (
        "Tgs step",
        hex32("852bbcfa66f1919f88cef05666273d6111999d9e78bb59e6b84615ba2a1f9369"),
    ),
    (
        "Tgs step_n",
        hex32("852bbcfa66f1919f88cef05666273d6111999d9e78bb59e6b84615ba2a1f9369"),
    ),
    (
        "contacts",
        hex32("9bbfa01ac96aab3ce7f720d7e15f273f2f2e8e8b3c8c606abafcc38b27a09df7"),
    ),
    // re-recorded (from 8fe963f2…) when a sleeping body a step moves began to wake its
    // island and keep the move (tests/determinism_golden.rs::determinism_joint_pendulum)
    (
        "distance constraint",
        hex32("d40529f2439e9c76c8195c78d240855cc2125bfebc6a3270b81ea5a7b851442c"),
    ),
    (
        "joint",
        hex32("591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f"),
    ),
    (
        "continuous collision",
        hex32("afb100a521cc3d308a842b963c1e97112ac2cd824040bb2a65fdb81c846b4d7a"),
    ),
    (
        "sleeping",
        hex32("b30dc433eba41db85b48f3b717da4bc70dbb6bb03737f4ca623812737ff7cc7e"),
    ),
    (
        "broadphase Bvh",
        hex32("591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f"),
    ),
    (
        "broadphase DynamicTree",
        hex32("591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f"),
    ),
    (
        "broadphase Hybrid",
        hex32("591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f"),
    ),
    (
        "participant",
        hex32("9c7570924c57b15bd5a3d71cde6a0d9b67ef0b2b8f9ef4da09b827f9e2b8c30f"),
    ),
    (
        "cloth",
        hex32("26c00c5f3a17e6c9fd4d8af51a31c0940513491693621f2b660d89bc6e931a1d"),
    ),
    // a dragged letter that folds: the bend term's fold branch (a drape never folds)
    (
        "cloth fold",
        hex32("72fe7b855bebb192137f695141b4e8e836bf6058cf6d7a761433968e7e900ed0"),
    ),
    // the particle fluid's own bits: boundary particles, a free block pulled in, and SDF
    // solids as density maps with the force on each solid (the normal split at a foot)
    (
        "fluid pbf",
        hex32("79b95b04ef0310aba333b42305fd16932cdf805283b2ed14e3c6f219367ce61c"),
    ),
    // friction between the particle fluid and an SDF solid: the bound from the whole normal
    // push, the shift of the positions and the contact after it
    (
        "fluid friction",
        hex32("e8248d7f1ffd0362c6f50b020eeb61a389bb3793df3c7f6b40dd3ce53828f61f"),
    ),
    // steps in which a neighbour grid built too early, or a search from outside a periodic
    // range, misses a pair of the particle fluid: the viscosity, the cohesion, the vorticity
    (
        "fluid pair balance",
        hex32("617b6cead7a5265f5a13136f5bd7f7c2789d5ad12fb4ba017d804b8c92a7d100"),
    ),
    // the resistance of an SDF solid to a piece of the particle fluid sliding on it: the pieces,
    // the load and the share each piece loses as one body
    (
        "fluid ground resistance",
        hex32("7b76120f3b1436426f878d37e494c437b8e169ccf6ea0ee1bdf855d78d37ec8f"),
    ),
    // drops that hang under an edge: running round it, joining, the limit and what falls
    (
        "held drops",
        hex32("3b1340ea20a4c776c4f241cb0022a36692ef30001cd7493bbb6f62aa542155e9"),
    ),
    // the cloth's damping as a rate (a 120 Hz step keeps the square root of the 60 Hz retention)
    (
        "cloth damping rate",
        hex32("3796a69f92c4593d253ec2067b07cdac365069b45c28b256ced75cc84dea5b21"),
    ),
    // a cloth as a world resident: its steps placed per frame on the world's substeps
    (
        "cloth resident",
        hex32("c52a6059c737e3878a9838f91c5fb97db889fe52ae01574d178ffd56db349b02"),
    ),
    // a ball on a resident cloth: contact inside the cloth's iterations, the front-pulse
    // reaction, the free-body prediction, friction and the shared-edge ownership
    (
        "cloth body contact",
        hex32("7166928d2b54ee33f11e52946eb29d8176f03f80b2f0e7b11b633133be9a4522"),
    ),
    // a sheet folding onto itself: the substep self-contact, the frame-end separation with its
    // clipped corrections and cluster stage, the rest-shape filter and the halving-budget skip
    (
        "cloth self contact",
        hex32("368ee3a4fced97de90a7105dd0e9015d6154fb014c6078cff4ff6450a8811e2a"),
    ),
    // the tyre vehicle (`vehicle_dynamics::DynamicVehicle`) braking hard without ABS on a flat
    // road while it turns: suspension, the friction solve with held wheels and the aerodynamics
    // on the frame's entry velocity
    (
        "dynamic vehicle",
        hex32("c3874e8b1e1c5b68ce62e3a50f154ae2704b5bf2c98a8cd8846c31233e6a1f3c"),
    ),
    // the same scene with drag and lift areas 0: the update without the aerodynamics
    (
        "dynamic vehicle without aerodynamics",
        hex32("fc3789646f27d7a1d93482b7efd0cf85b1d48cab8ac0aae41e93e3347789c499"),
    ),
    (
        "physics2d",
        hex32("3bacaf4b5e98a62da162e1dbc9e3905fecb2f5d5fb23c34290e8bc315c9ee8b3"),
    ),
    (
        "secondary chain",
        hex32("f6ed382cab0f82aefd33d99fc3c2b6f8550a8d8b201fc14e0f04aace80feebc1"),
    ),
    (
        "step_parallel shared-body order",
        hex32("9fde7bda6853494332e8c600aa9ed41841558419df0201968e4c84d9b3d3f1a2"),
    ),
    (
        "installed bridge",
        hex32("ba1f98c44be71f65865464cb24907e12d8fc9e53322e3a298a8ab2cf652e63bc"),
    ),
    // sleep by elapsed time (`idle + dt/2 >= time_to_sleep`), pinned by four spheres
    // dropped on a plane at dt = 1/30 s (`tests/analytic_sleep_by_time.rs`)
    (
        "sleep by time",
        hex32("8dc7cac6e1349f31c707b9444ae2750ac1bd2766cb28e215e8d64c2be203f8e3"),
    ),
    // the overflow flag on a pair whose radius sum leaves the range: one predicate
    // on every path (`tests/overflow_flag_previous_bits.rs`); covers the flag and the
    // sleep record, the scenes rest so it is not a motion pin
    (
        "overflow flag",
        hex32("3c95da7db690095851a549449f838aa85a094a28be00c5a06e0c832f20de4dcd"),
    ),
    // bodies on a static plane: a sphere and a box resting at dt = 1/60 x 8, a thin box
    // resting at dt = 1/10 and a thin box crossing it in one substep
    // (`tests/determinism_static_plane.rs`, the bodies' states only)
    (
        "static plane",
        hex32("1ad9be5bbf60db9782dbcc0a4e8af70112b71934d6d1bdb13905798ebeeafd61"),
    ),
    // spheres with a collision radius on a static SDF collider: a flat field with two
    // columns landing on each other and an inclined field, dt = 1/60 x 2
    // (`tests/determinism_sdf_collider.rs`, the bodies' states only)
    (
        "sdf collider contacts",
        hex32("75f67544bb7996d1c9b1a6c0b1fcd0d9c27b16c423443fe647931b64bde3bb90"),
    ),
    // the Law outputs: one golden per src file that calls the Law max / min /
    // clamp (`LAW_OUTPUT_PINS` in tests/determinism_law_outputs.rs)
    (
        "law output: anomaly",
        hex32("ba0f9ef3fde0df57aa55af0ecd88608875d326ad8b9ae88dd98ca257954375e1"),
    ),
    (
        "law output: binding_api",
        hex32("42152cf98be62c591fc923ec2d29ea5f9fa3fc9a7ab193c962a068f28c423b0a"),
    ),
    (
        "law output: convex_decompose",
        hex32("504fba138f56a4bc99a3141402bea5d794fd1e3b69f0224c415e50d95817350d"),
    ),
    (
        "law output: erosion",
        hex32("3d4bbcb2c3107120bb33a7b91821dbeda2c564a13dd3c640e25c30bd38042746"),
    ),
    (
        "law output: fracture",
        hex32("6547e36692326d189c321022b065b2567490da1fc3994bcd11ccc1d4bf684f5f"),
    ),
    (
        "law output: heatmap",
        hex32("32d50d9108e2fce2cc0d4b55f82987e70625d97f15173cd37142b765ab4f8be7"),
    ),
    (
        "law output: particle landing",
        hex32("9fe1ed0a20871e1df410c0c47dbe3d6827d394c051de82e2d1f8466c4e4beff2"),
    ),
    (
        "law output: phase_change",
        hex32("298c35d5de20f49859c56389809987bcfbf3c66a8ef9ec9e3efd8e5bb623c677"),
    ),
    (
        "law output: pressure",
        hex32("fa7e74bdbfd31d4fa3af532bdf570eea87a3c9fab7c5543ce6b85bd132bd6910"),
    ),
    (
        "law output: privacy",
        hex32("9c8f5949b5346420ca73e4ac029ddd07da9c4e74d0c08ddd4a0e1d4c8c46bff8"),
    ),
    (
        "law output: sdf_character",
        hex32("b17e24f1544ea96ab55ed1b6949cb4fc2f3beabd8966f9a4981c8993c2174fa0"),
    ),
    (
        "law output: sdf_ccd",
        hex32("fcdaa0291b7df82dd7e29a437852a37c1050cf674cbc4fec149ec5e8684229ff"),
    ),
    (
        "law output: sdf_collider",
        hex32("b6feffa57022484b7a84e13fec2faa7290e264f273d895c01dac963986e4db1e"),
    ),
    (
        "law output: sdf_destruction",
        hex32("7fe6d5a96e1db4d542f40e6cedf8c188346b158db324406df32cf8fcf93fc488"),
    ),
    (
        "law output: sdf_fem_mesh",
        hex32("641feebc7a04d2f8a0c5367d2f687db315f1bb2c37a0b24d4d01bc7b800354f3"),
    ),
    (
        "law output: sdf_sph",
        hex32("d20c7444cc5a18c5548881c46015bca1768e13e15857ce94ab791a32c473c051"),
    ),
    (
        "law output: sdf_wind_field",
        hex32("41b4e95ba70ff419c2f1c2083df0999e6e34b110e2fb430431dd578900f483a8"),
    ),
    (
        "law output: shape",
        hex32("e8f0559daab75098ae38f1256532451ae90be5f76a65e5cf7d3d56177ce17ecc"),
    ),
    (
        "law output: sim_field",
        hex32("d82a5defaf6faf93d983e47a3b5610cab839d6a31c081be11ec2c45c0dc80cce"),
    ),
    (
        "law output: sim_modifier observe",
        hex32("28068d73ca7e51dc188a25c39562709bf56620c522ae317b7c42b013cc5022e4"),
    ),
    (
        "law output: sketch",
        hex32("83275eec34cb7e18cf3c5db2582b25047ba6cbc254fd08036db12fb4b9291b31"),
    ),
    (
        "law output: tgs oriented 6dof hooks",
        hex32("42dcf2be8f235e7b0d3f257f026ef2dbd47b52355adc58ffc072aba2d192062a"),
    ),
    (
        "law output: thermal",
        hex32("9c50b43dc262b5c078215b91c01c4914a18f13fbc05092a987ac2cd28a492040"),
    ),
    (
        "law output: thin_wall",
        hex32("5fd41dcdab079b2632a3e36f1f093949d451504b043eedd11230b27e1bad68f8"),
    ),
    (
        "law output: transient_thermal",
        hex32("5c8159bac8ee768397456149e0ed151cf7b5975a3f3a0f13981b32bb975175b3"),
    ),
    ("alice-analytics", PHYSICS_PEER_IDS[0].1),
    ("alice-ml", PHYSICS_PEER_IDS[1].1),
    (
        "mpm2d walls",
        hex32("f881b995b424b32eeaaea1fa936d3ff5e0ee8e015a380c0d47188625355e8542"),
    ),
];

/// The `alice-det-math` functions this crate calls.
///
/// `ALICE-Law`'s `scripts/fold_set_check.py` compares the list with the calls
/// in `src/` (the `det_math` module delegates each one by name).
pub const DET_MATH_FUNCTIONS: &[&str] = &[
    "acos", "acos64", "asin64", "cbrt", "clamp", "cos", "exp", "exp64", "hypot", "ln64", "max",
    "max64", "min", "min64", "powf", "powf64", "powi", "round", "round64", "sin", "sin_cos",
    "sqrt", "sqrt64",
];

/// The identifier of each function of [`DET_MATH_FUNCTIONS`], in that order.
///
/// As recorded when [`PHYSICS_SEMANTICS_ID`] was folded. The `const _` below
/// compares each with `alice_det_math::function_pin` at compile time, so a
/// resolved `alice-det-math` whose function computes other bits stops the
/// compile instead of reporting this identifier.
pub const DET_MATH_PINS: &[(&str, [u8; 32])] = &[
    (
        "acos",
        hex32("98f2aab18db196ed4a9de02005318ccf98f929c52895ada6218e99219114ccbf"),
    ),
    (
        "acos64",
        hex32("e5cb87d86fd810b6e92b6898e7a70ae9c76e53273ff042ea4e4ca039306d8d60"),
    ),
    (
        "asin64",
        hex32("079f00255f7b55d9566c409b6c7d03a9145e1927a2ae8b221e3124e411c98ef6"),
    ),
    (
        "cbrt",
        hex32("511090d6109210070d5d4d7bdd4628c90c6aec61d30c6df616ccafcc244df6ae"),
    ),
    (
        "clamp",
        hex32("8a35afd329a733bcd0c771a8921fbf21a82491954fc8293881220944dc820455"),
    ),
    (
        "cos",
        hex32("f7627941400acabe93c8dca4090eee12f8910fe4c14a8735ad456cef3c48ed7b"),
    ),
    (
        "exp",
        hex32("606918f2d637f46f9a792a29b3ee31a991ef3196064456caa7b3a7ca81700a63"),
    ),
    (
        "exp64",
        hex32("f87502b37c757ae5ea59a3cc991d02c3fe19ff3c75c9edd294216055372bf2a8"),
    ),
    (
        "hypot",
        hex32("c97aba4deb475308ea0c63c46ad778172c0cbd8fe0844fb23546d5df854f99b6"),
    ),
    (
        "ln64",
        hex32("51c11488d360bb972761d2cecf192c173249f846f8127ef950e580b99a590cdc"),
    ),
    (
        "max",
        hex32("8bd32fcb313f7fb3d7a699fc3075273de7e5a4e083912d8dc7f4cc4016fc2286"),
    ),
    (
        "max64",
        hex32("aac586eacc9acd69cf5988ffe736283c71fad8146027e86034d3e9b881db28b6"),
    ),
    (
        "min",
        hex32("2939e83813b26c868ec3113fb1c25102f16f28d8f24c343a727d4b1bec5904fe"),
    ),
    (
        "min64",
        hex32("1bef418073152f5e1e76f41718aa29b2517de8966a8c8ea8c1c2b5ba92fab3cb"),
    ),
    (
        "powf",
        hex32("0f1f85adcfa801b4afbbf858cf4c30f4ed0abdd3b7163d71aa9aa2b6031d9117"),
    ),
    (
        "powf64",
        hex32("b3b442523e6ddfcc344c5923864caa7d342d0fe0757f0ab1371149cd41a6ad2e"),
    ),
    (
        "powi",
        hex32("d3d76ba59208f7b0151ccde9b63043f538bc6b7737d1f16ff02d918f5806be45"),
    ),
    (
        "round",
        hex32("664695a5ceabc94e9fd1f6fb956055e1e3c1e2eab35c6af53ab97881e495bb0a"),
    ),
    (
        "round64",
        hex32("404a18a94c2afdb620c4d08b2431bbf7dfe4e8d40e9e161bbdda47ed895ab309"),
    ),
    (
        "sin",
        hex32("ee1b80d12df18ec0de5bce5a6bf05432484dabfc1cee1bb9b3f3291dd862cfec"),
    ),
    (
        "sin_cos",
        hex32("025acd2cdc900eff683e39ef1e71de115dafe8da8a1a4b02847b41d75cbd130f"),
    ),
    (
        "sqrt",
        hex32("7312a1b9e6b3af0b13b84a71c447c05e013d3012db4aefd859808ef0453ec96d"),
    ),
    (
        "sqrt64",
        hex32("051b24b99798891af42895e889ecb5add515496fc771ba5637a830f8f645988d"),
    ),
];

const _: () = alice_det_math::assert_function_pins(DET_MATH_PINS);

/// The identifier each optional Law-bearing peer exports, as this build
/// expects it: `alice-analytics` (feature `analytics`, read by
/// `crate::analytics_bridge`) and `alice-ml` (feature `neural`, read by
/// `crate::neural`).
///
/// The values are written out, not read from the peers, so the table (and
/// [`PHYSICS_SEMANTICS_ID`], which folds it) is the same in every feature set.
/// `tests/physics_semantics_id.rs` checks under each peer's feature that its
/// entry equals the identifier the resolved peer exports; at run time the
/// bridges compare the linked peer's identifier with its entry
/// ([`check_peer`]) and refuse a peer whose identifier moved.
pub const PHYSICS_PEER_IDS: &[(&str, [u8; 32])] = &[
    // alice-analytics on main: `ANALYTICS_SEMANTICS_ID` (`alice_analytics::semantics`), which
    // folds the alice-det-math functions it calls
    (
        "alice-analytics",
        hex32("67650b7f63ebe71670b7fd9b5781fe276f515dbcee4497169cdd74f1c19a08d4"),
    ),
    // alice-ml on main: `ML_SEMANTICS_ID` (`alice_ml::semantics`), the weights `crate::neural`
    // takes, which folds the alice-det-math functions it calls
    (
        "alice-ml",
        hex32("2c7e07c50c30b70d48c2540189e2431c7754c13c01b92056b7ca18075644dc27"),
    ),
];

/// A Law-bearing peer whose identifier is not the one this build expects
/// ([`PHYSICS_PEER_IDS`]): the bridge refuses to exchange values with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerMismatch {
    /// The bridge that refused the peer (`"analytics_bridge"`, ...).
    pub bridge: &'static str,
    /// The peer crate (`"alice-analytics"`, ...).
    pub peer: &'static str,
    /// The identifier the linked peer exports.
    pub found: [u8; 32],
    /// The identifier this build expects of it.
    pub expected: [u8; 32],
}

impl core::fmt::Display for PeerMismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {} identifier ", self.bridge, self.peer)?;
        for b in self.found {
            write!(f, "{b:02x}")?;
        }
        f.write_str(" is not the expected ")?;
        for b in self.expected {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl core::error::Error for PeerMismatch {}

/// The entry of [`PHYSICS_PEER_IDS`] for `peer`, or `None` when the table has
/// no such peer.
#[must_use]
pub fn expected_peer_id(peer: &str) -> Option<[u8; 32]> {
    PHYSICS_PEER_IDS
        .iter()
        .find(|(name, _)| *name == peer)
        .map(|(_, id)| *id)
}

/// Compare the identifier `found` that the linked `peer` exports with the one
/// this build expects of it.
///
/// # Errors
///
/// [`PeerMismatch`] naming both identifiers when they differ.
///
/// # Panics
///
/// When `peer` has no entry in [`PHYSICS_PEER_IDS`] (a bridge to a peer the
/// table does not list is a programming error, caught by the bridge's tests).
pub fn check_peer(
    bridge: &'static str,
    peer: &'static str,
    found: &[u8; 32],
) -> Result<(), PeerMismatch> {
    let expected =
        expected_peer_id(peer).unwrap_or_else(|| panic!("{peer} has no entry in PHYSICS_PEER_IDS"));
    if *found == expected {
        Ok(())
    } else {
        Err(PeerMismatch {
            bridge,
            peer,
            found: *found,
            expected,
        })
    }
}

/// [`PHYSICS_SEMANTICS_ID`] for each `alice-det-math` generation this crate
/// knows: `(alice_det_math::SEMANTICS_ID, fold of PHYSICS_SEMANTICS_PINS with
/// that det-math entry)`.
///
/// The record of the builds that folded the whole `alice-det-math` identifier
/// (until 4.0.0): such a build looked its identifier up here by the
/// generation it resolved, and a generation with no row stopped its compile.
/// 0.5.1 added `max` / `min` and left the existing functions bit-identical,
/// 0.5.2 at 39507d1b changed the clamp (the pins it moved are in
/// [`PHYSICS_PINS_BY_DET_MATH`]). This build folds the functions it calls
/// instead ([`DET_MATH_PINS`]), so it has no row here; a recorded identifier
/// found here names the generation it was computed with.
/// `tests/physics_semantics_id.rs` recomputes every row from the pins in one
/// build.
pub const PHYSICS_SEMANTICS_BY_DET_MATH: &[([u8; 32], [u8; 32])] = &[
    // alice-det-math 0.5.0
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        hex32("ef2d5bb5e5866d5374036151532226f70a008d075e186a4ba646952ff9291e88"),
    ),
    // alice-det-math 0.5.1 (adds `max` / `min` / `max64` / `min64`)
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        hex32("2eeacca7a913d312a9a27fed07ba5850a6f94a99a982e88529c243a364063432"),
    ),
    // alice-det-math 0.5.2 at 39507d1b (its clamp follows the G2 order: three Law outputs
    // moved, see PHYSICS_PINS_BY_DET_MATH)
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        hex32("00f9c03f7a93d0df567334a140ed3fa2cb0611145e99172cdb7aeb19a49058b3"),
    ),
    // alice-det-math 0.5.2 at 2d01c63f (sin / cos at |x| >= 2^13, powf of a negative base,
    // powf64 as fdlibm e_pow, hypot of two subnormals; erf added): no pin moved, the det-math
    // entry and the peers' identifiers did (31eb4ab8… once the secondary chain was pinned);
    // then the stepping change (damping a rate per second, shaped bodies against static
    // colliders, static overlap pushed out without velocity) moved three pins
    // (PHYSICS_PINS_BY_DET_MATH keeps their earlier digests for the earlier generations);
    // then sleep by elapsed time was pinned (the rule `idle + dt/2 >= time_to_sleep`) and the
    // pendulum's distance constraint pin moved with the island sleep, moving every row from its
    // value before (this one from e90000da…); then the joint-break path was pinned (a breaking
    // joint carries nothing in the substep it breaks in), moving every row again (this one
    // from 5b98f3db…)
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        hex32("acee68582e654ad8403ab9a11855e9019a78b9caff3829af8b2a1cdad27d660c"),
    ),
];

/// The pins of [`PHYSICS_SEMANTICS_PINS`] whose recorded value differs under an earlier
/// `alice-det-math` generation: `(det-math identifier, pin name, the digest recorded under it)`.
///
/// A row of [`PHYSICS_SEMANTICS_BY_DET_MATH`] is the fold of the pins with that generation's
/// det-math identifier and, for the pins listed here for it, the value recorded under it (every
/// other pin is the same in every generation). alice-det-math 0.5.2 at 39507d1b changed its
/// clamp to `min(max(x, low), high)` with the G2 max and min, so `-0` against a `+0` bound
/// gives `+0`: the Law outputs of `pressure`, `sdf_destruction` and `sim_field` moved (each one
/// gives its earlier digest with only the clamp put back). The peers (`alice-analytics`,
/// `alice-ml`) export identifiers that follow the det-math generation. Three pins moved after
/// every earlier generation, when the stepping changed (shaped bodies against static colliders,
/// static overlap pushed out without velocity, damping a rate per second with default 0):
/// `distance constraint`, `sleeping` and `law output: tgs oriented 6dof hooks`; each earlier
/// generation keeps the digests those pins had before that change, so its row stays as it was
/// recorded. `tests/physics_semantics_id.rs`
/// refolds every row with these and checks each entry names a row other than this build's and an
/// existing pin, and differs from the current value.
pub const PHYSICS_PINS_BY_DET_MATH: &[([u8; 32], &str, [u8; 32])] = &[
    // alice-det-math 0.5.0: the three Law outputs before the clamp followed the G2 order, and the peer
    // identifiers the peers exported over that generation
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "law output: pressure",
        hex32("ced6e512e72ddfdda18be4db0eee969765011b3b38d9e54c268b053c1177635f"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "law output: sdf_destruction",
        hex32("684e6d18da512f696f3620a1540adce95165550a37a97dbde8de60b30557a717"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "law output: sim_field",
        hex32("98ea603b87edf5f774011a75b426b7545561e06d0870e72bc2275f0cfe41768d"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "alice-analytics",
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "alice-ml",
        hex32("a547237044e8fdba9ab152f7af13c431f675e5382e4e8cb40aa8c83c46bb606b"),
    ),
    // and the three pins from before the stepping change (damping as a rate)
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "distance constraint",
        hex32("4c28a6fb32ae076f393c762e590466e9d2e9786a5efacc2c1a114cdc66be5978"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "sleeping",
        hex32("2d2fbb89f587cd27872e85f4ed2d856c72bb3f0d62a3d0d5d2f5360260ac7a86"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "law output: tgs oriented 6dof hooks",
        hex32("79144576c7e17440faaaa14e5e1496c501bd5e929e83ebbdaece82ad87f115ff"),
    ),
    // alice-det-math 0.5.1: the three Law outputs before the clamp followed the G2 order, and the peer
    // identifiers the peers exported over that generation
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "law output: pressure",
        hex32("ced6e512e72ddfdda18be4db0eee969765011b3b38d9e54c268b053c1177635f"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "law output: sdf_destruction",
        hex32("684e6d18da512f696f3620a1540adce95165550a37a97dbde8de60b30557a717"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "law output: sim_field",
        hex32("98ea603b87edf5f774011a75b426b7545561e06d0870e72bc2275f0cfe41768d"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "alice-analytics",
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "alice-ml",
        hex32("a547237044e8fdba9ab152f7af13c431f675e5382e4e8cb40aa8c83c46bb606b"),
    ),
    // and the three pins from before the stepping change (damping as a rate)
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "distance constraint",
        hex32("4c28a6fb32ae076f393c762e590466e9d2e9786a5efacc2c1a114cdc66be5978"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "sleeping",
        hex32("2d2fbb89f587cd27872e85f4ed2d856c72bb3f0d62a3d0d5d2f5360260ac7a86"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "law output: tgs oriented 6dof hooks",
        hex32("79144576c7e17440faaaa14e5e1496c501bd5e929e83ebbdaece82ad87f115ff"),
    ),
    // alice-det-math 0.5.2 at 39507d1b: the peer identifiers the peers exported over that
    // generation (alice-analytics re-exports det-math's, alice-ml 0.4 at 5309bc61)
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "alice-analytics",
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "alice-ml",
        hex32("8464fe594013020b37c94d790f15167244074f3892a99d3c9030bd66ba4ed982"),
    ),
    // and the three pins from before the stepping change (damping as a rate)
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "distance constraint",
        hex32("4c28a6fb32ae076f393c762e590466e9d2e9786a5efacc2c1a114cdc66be5978"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "sleeping",
        hex32("2d2fbb89f587cd27872e85f4ed2d856c72bb3f0d62a3d0d5d2f5360260ac7a86"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "law output: tgs oriented 6dof hooks",
        hex32("79144576c7e17440faaaa14e5e1496c501bd5e929e83ebbdaece82ad87f115ff"),
    ),
    // alice-det-math 0.5.2 at 2d01c63f: the peer identifiers the peers exported over that
    // generation (alice-analytics re-exported det-math's, alice-ml 0.4 at 6e0dd060)
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "alice-analytics",
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "alice-ml",
        hex32("14e0f0435562e1fa77ab0ce071c85c422fd3f64122aaaf2e73d110264b5356b6"),
    ),
    // 4.0's contact rework (contacts as XPBD point constraints at the contact point,
    // speculative contacts, the temporal Gauss–Seidel step meeting kinematic motion once) and
    // the product rounded to nearest moved these pins after every earlier generation: each
    // earlier generation keeps the digest it had before, so its row stays as it was recorded
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Xpbd step",
        hex32("cf46cd7596ad87225bc7f1e17e1296622b8ed25659d7df968f063f06885a056b"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Xpbd step_n",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Xpbd try_step",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Xpbd step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Xpbd try_step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Tgs step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Tgs step_n",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Tgs try_step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "contacts",
        hex32("532dc2852b71eb9da1ca3a62a4f4063f2e1151561744d15852f9fd9dee6b28ad"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "joint",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "broadphase Bvh",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "broadphase DynamicTree",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "broadphase Hybrid",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "participant",
        hex32("3de49332adc74a203ca1c416e3bc162bc432aa692ff5b61a58f5aa13c14bd684"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "joint break",
        hex32("f56c2a6504061d1afb406e77ba60332fc608d3a614ccbd6c7d3005be510fa0e9"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "cloth",
        hex32("ba4fd85c6e390518ef3326802fb3a29498e1994245901e8636cdad9c0ae1d556"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "secondary chain",
        hex32("8049913c69064a7cb87e5ed60469def3de0bb442c14031f44656a1e1075da54f"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "sleep by time",
        hex32("3db0e0d0a44288c3cd4a5335d78555ef2e608a805dbee20cc1df8970596c1b24"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "physics2d",
        hex32("9bf77c1406346913dd64841bddcb1e53c458259dd9314250ba33cc75a4216536"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "law output: shape",
        hex32("d3a0cb188c4331c280ac3bf3678570c850c7ac03563c8c44830569560596f36a"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Xpbd step",
        hex32("cf46cd7596ad87225bc7f1e17e1296622b8ed25659d7df968f063f06885a056b"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Xpbd step_n",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Xpbd try_step",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Xpbd step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Xpbd try_step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Tgs step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Tgs step_n",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Tgs try_step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "contacts",
        hex32("532dc2852b71eb9da1ca3a62a4f4063f2e1151561744d15852f9fd9dee6b28ad"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "joint",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "broadphase Bvh",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "broadphase DynamicTree",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "broadphase Hybrid",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "participant",
        hex32("3de49332adc74a203ca1c416e3bc162bc432aa692ff5b61a58f5aa13c14bd684"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "joint break",
        hex32("f56c2a6504061d1afb406e77ba60332fc608d3a614ccbd6c7d3005be510fa0e9"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "cloth",
        hex32("ba4fd85c6e390518ef3326802fb3a29498e1994245901e8636cdad9c0ae1d556"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "secondary chain",
        hex32("8049913c69064a7cb87e5ed60469def3de0bb442c14031f44656a1e1075da54f"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "sleep by time",
        hex32("3db0e0d0a44288c3cd4a5335d78555ef2e608a805dbee20cc1df8970596c1b24"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "physics2d",
        hex32("9bf77c1406346913dd64841bddcb1e53c458259dd9314250ba33cc75a4216536"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "law output: shape",
        hex32("d3a0cb188c4331c280ac3bf3678570c850c7ac03563c8c44830569560596f36a"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Xpbd step",
        hex32("cf46cd7596ad87225bc7f1e17e1296622b8ed25659d7df968f063f06885a056b"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Xpbd step_n",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Xpbd try_step",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Xpbd step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Xpbd try_step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Tgs step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Tgs step_n",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Tgs try_step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "contacts",
        hex32("532dc2852b71eb9da1ca3a62a4f4063f2e1151561744d15852f9fd9dee6b28ad"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "joint",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "broadphase Bvh",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "broadphase DynamicTree",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "broadphase Hybrid",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "participant",
        hex32("3de49332adc74a203ca1c416e3bc162bc432aa692ff5b61a58f5aa13c14bd684"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "joint break",
        hex32("f56c2a6504061d1afb406e77ba60332fc608d3a614ccbd6c7d3005be510fa0e9"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "cloth",
        hex32("ba4fd85c6e390518ef3326802fb3a29498e1994245901e8636cdad9c0ae1d556"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "secondary chain",
        hex32("8049913c69064a7cb87e5ed60469def3de0bb442c14031f44656a1e1075da54f"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "sleep by time",
        hex32("3db0e0d0a44288c3cd4a5335d78555ef2e608a805dbee20cc1df8970596c1b24"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "physics2d",
        hex32("9bf77c1406346913dd64841bddcb1e53c458259dd9314250ba33cc75a4216536"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "law output: shape",
        hex32("d3a0cb188c4331c280ac3bf3678570c850c7ac03563c8c44830569560596f36a"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Xpbd step",
        hex32("cf46cd7596ad87225bc7f1e17e1296622b8ed25659d7df968f063f06885a056b"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Xpbd step_n",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Xpbd try_step",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Xpbd step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Xpbd try_step_parallel",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Tgs step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Tgs step_n",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Tgs try_step",
        hex32("cfb9f3e814a4b0a55c96019f1df345eb4aaba233fa5321e021dbcb916ff730fe"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "contacts",
        hex32("532dc2852b71eb9da1ca3a62a4f4063f2e1151561744d15852f9fd9dee6b28ad"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "distance constraint",
        hex32("6dcae0f3989e3ba3afd8e4056a98e774e093175ff2307d7fca8a7e8b3c204c37"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "joint",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "sleeping",
        hex32("3a957dad9eb5a24328f0b82dcc831b2eb95fa8c8abda46e85920a9363805d229"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "broadphase Bvh",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "broadphase DynamicTree",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "broadphase Hybrid",
        hex32("7b962ba6d3dcd404946bcc8c6c423e75d0bdd4dfc8597026eb443c6974016d39"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "participant",
        hex32("3de49332adc74a203ca1c416e3bc162bc432aa692ff5b61a58f5aa13c14bd684"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "joint break",
        hex32("f56c2a6504061d1afb406e77ba60332fc608d3a614ccbd6c7d3005be510fa0e9"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "cloth",
        hex32("ba4fd85c6e390518ef3326802fb3a29498e1994245901e8636cdad9c0ae1d556"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "secondary chain",
        hex32("8049913c69064a7cb87e5ed60469def3de0bb442c14031f44656a1e1075da54f"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "sleep by time",
        hex32("3db0e0d0a44288c3cd4a5335d78555ef2e608a805dbee20cc1df8970596c1b24"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "physics2d",
        hex32("9bf77c1406346913dd64841bddcb1e53c458259dd9314250ba33cc75a4216536"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "law output: shape",
        hex32("d3a0cb188c4331c280ac3bf3678570c850c7ac03563c8c44830569560596f36a"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "law output: tgs oriented 6dof hooks",
        hex32("cbe9a2a9302e78743540b94adfb4331febf1fa49067db1178ebc617b02b83509"),
    ),
    // 4.0's colouring in the serial order (`step_parallel` gives the bits of `step` where
    // constraints share a body) moved the shared-body pin after every earlier generation: each
    // keeps the digest of the first-free colouring's order
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "step_parallel shared-body order",
        hex32("412bed1309a8709f63637bbe6b1a796a249594c880f024f2b814834089ef16ca"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "step_parallel shared-body order",
        hex32("412bed1309a8709f63637bbe6b1a796a249594c880f024f2b814834089ef16ca"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "step_parallel shared-body order",
        hex32("412bed1309a8709f63637bbe6b1a796a249594c880f024f2b814834089ef16ca"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "step_parallel shared-body order",
        hex32("412bed1309a8709f63637bbe6b1a796a249594c880f024f2b814834089ef16ca"),
    ),
    // 4.0's contact model moved the bridge pins after every earlier generation (a new
    // overlap is pushed out on the CPU before the routed compliant solve): each keeps the
    // digest of the earlier contact solve
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Xpbd step_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "Xpbd substep_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000"),
        "installed bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Xpbd step_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "Xpbd substep_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315"),
        "installed bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Xpbd step_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "Xpbd substep_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf"),
        "installed bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Xpbd step_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "Xpbd substep_with_bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
    (
        hex32("a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9"),
        "installed bridge",
        hex32("d73751a75b8b95b567fc4c212638e7fd994e1506e0abbb5af49a662032c0d9fd"),
    ),
];

/// Content hash of the stepping semantics: the fold of
/// [`PHYSICS_SEMANTICS_PINS`] and, under `det-math <function>`,
/// [`DET_MATH_PINS`], described in the [module documentation](self).
///
/// Hex: `e91ee3f181616ab9dea506189c1b6972ffc89b150b38e0a6cf3a65c10ca52cb4`.
/// The same value in every build, whatever cargo features are enabled.
pub const PHYSICS_SEMANTICS_ID: [u8; 32] =
    hex32("e91ee3f181616ab9dea506189c1b6972ffc89b150b38e0a6cf3a65c10ca52cb4");

/// Earlier values of [`PHYSICS_SEMANTICS_ID`] under which every pinned path
/// steps to the same bits as this build, newest first.
///
/// A world snapshot whose header carries one of them restores
/// ([`crate::LawCheck::VerifiedUnderPrevious`] /
/// [`crate::LawCheck::SemanticsPrevious`]); any other identifier is still
/// [`crate::WorldSnapshotError::SemanticsMismatch`].
///
/// An earlier identifier is listed only when a cross-version oracle covers it
/// (a snapshot written by that release, restored and stepped here, bit-equal
/// to that release's own steps). It lists one:
///
/// * `2529705a…`, the identifier of 9.0.0, before the ground resistance of the particle fluid was
///   pinned: it is off unless it is set and moved no other pin, and
///   `tests/world_snapshot_xv_2529705a.rs` restores a world that build wrote and steps it here to
///   that build's own bits.
///
/// Why each older identifier is not listed:
///
/// * `40110118…`, `bdb72ddc…` and `b79b260a…`, the identifiers of 8.2.0, 8.1.0 and 8.0.0: the
///   viscosity, the cohesion and the vorticity of the particle fluid read a neighbour grid built
///   after the last thing that moves a particle now, and a particle outside a periodic range
///   looks for its neighbours from its place inside it. A step in which those builds missed a
///   pair (`tests/analytic_fluid_pair_balance.rs`) gives other bits here, so a stored world of
///   theirs is refused (`tests/world_snapshot_xv_b79b260a.rs`). Until then the two older ones
///   were listed: friction and hanging drops had moved no other pin.
/// * `88cf6f85…` (main `b672ff2e`, before the secondary chain was pinned) was
///   listed while pinning the chain had moved no other pin and
///   `tests/world_snapshot_xv_88cf6f85.rs` stepped a snapshot of that build
///   here to that build's own steps. It was taken out when the stepping
///   changed (shaped bodies collide with static colliders by their shape, an
///   overlap with a static surface at the start of a substep is pushed out
///   without becoming velocity, damping is a rate per second with default 0):
///   several pins moved, so this build no longer steps such a snapshot to that
///   build's bits, and that file now checks its snapshots are refused.
/// * `31eb4ab8…`, the identifier just before that change, is not listed for
///   the same reason.
/// * every identifier of an `alice-det-math` generation whose clamp differs
///   from this build's (0.5.2 at 39507d1b), since the clamp moved Law output
///   bits; so the 3.x snapshots (`79ca5297…`, `cd9aa3b8…`) are refused.
/// * `e90000da…` was listed while the per-function fold of `alice-det-math` (`c82742de…`) moved
///   only the identifier, not a step; it and `c82742de…` are taken out with sleep by elapsed
///   time and the island sleep: a world stepped at a step other than `1/60 s` falls asleep at
///   another step under the time rule, and a sleeper a step moves now wakes its island, so this
///   build no longer steps their snapshots to their bits (`tests/analytic_magnet_world.rs`
///   checks such a snapshot is refused).
///   `aa8c72e9…` (before the joint-break path was pinned) is not listed: a joint that breaks
///   carried its correction in the substep it broke in under it and carries none now, so a
///   snapshot of that build holding a breakable joint does not step to that build's bits here.
///   The same bump takes the alice-analytics entry of [`PHYSICS_PEER_IDS`] to `67650b7f…`.
/// * `0d49c4c1…`, the identifier before the contact rework, is not listed: contacts are point
///   constraints at the contact point now (start overlap pushed out rigidly, speculative
///   contacts, the kinematic bodies of the temporal Gauss–Seidel step moved by velocity inside
///   the substeps) and the `Fix128` product rounds to nearest, ties to even, so the goldens
///   moved and a snapshot of that build does not step to that build's bits here
///   (`tests/world_snapshot_previous_semantics.rs` checks it is refused on every restore path).
///   `d81fe378…`, the identifier before the `dynamic vehicle` pins, is not listed: the tyre
///   vehicle's aerodynamics reads the frame's entry velocity now (not the velocity after the
///   frame's contact and friction impulses), so a world under that identifier holding a
///   `DynamicVehicle` with drag or lift does not step to that build's bits here.
/// * `0cbaea9d…`, the identifier before the mpm2d walls pin and the particle fluid's damping as a
///   rate per second, is not listed: a world holding a fluid at the default settings is not damped
///   now, and an mpm2d body near a wall steps by the node's distance to it.
pub const PREVIOUS_PHYSICS_SEMANTICS_IDS: &[[u8; 32]] = &[hex32(
    "2529705ab014d820216d99c7b1b4335b2a0f29ec11daa1c6144a33cd1f252658",
)];
