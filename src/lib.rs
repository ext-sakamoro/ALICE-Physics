//! ALICE-Physics: Deterministic 128-bit Fixed-Point Physics Engine
//!
//! A high-precision physics engine designed for deterministic simulation
//! across different platforms and hardware. Uses 128-bit fixed-point arithmetic
//! to ensure bit-exact results regardless of CPU or compiler.
//!
//! # Features
//!
//! - **Deterministic**: the Fix128 core (rigid bodies, constraints, joints,
//!   BVH, CCD) is bit-exact across all platforms — pure integer arithmetic.
//!   <!-- claim-test: test_multi_step_bit_exact -->
//!   Grid / engineering modules on `f32` / `f64` are bit-exact via `det_math`
//!   (correctly-rounded software transcendental functions); see README
//!   "Determinism" for the per-module table.
//!   <!-- claim-test: determinism_freefall -->
//! - **128-bit Fixed-Point**: I64F64 format with CORDIC trigonometry
//! - **XPBD Solver**: Extended Position Based Dynamics for stable constraints
//! - **GJK/EPA**: Robust collision detection for convex shapes
//! - **Linear BVH**: Morton code-based spatial acceleration (used for broad-phase and raycast)
//! - **Rollback Support**: State serialization for netcode
//!
//! # Feature Flags
//!
//! <!-- readme-sync: features -->
//! | Feature | Description |
//! |---------|-------------|
//! | `std` (default) | Standard library support. Disable for `no_std` (requires `alloc`). |
//! | `simd` | SSE2 acceleration for `Vec3Fix` math ops (`dot`, `add`, `sub`). Results remain bit-exact. Solver hot paths use scalar arithmetic to guarantee cross-platform determinism. |
//! | `parallel` | Parallel constraint solving via Rayon with graph-colored batches. |
//! | `neural` | Deterministic neural controller integration (ALICE-ML). |
//! | `python` | `PyO3` + `NumPy` zero-copy Python bindings. |
//! | `ffi` | C FFI for Unity/UE5/game engine integration. |
//! | `wasm` | WebAssembly bindings via wasm-bindgen. |
//! | `analytics` | ALICE-Analytics simulation profiling (`DDSketch`, `HyperLogLog`). |
//! | `gpu-solver-bridge` | `GpuSolverBridge` trait for external GPU solver backends. No cost when off. |
//! | `privacy-crypto` | `privacy` re-exports `alice-crypto`'s differential-privacy primitives and adds `KeyedRappor`. Off by default; `alice-crypto` becomes a public dependency. |
//! | `mpm2d` | `mpm2d`: 2D material point method for soft solids (MLS-MPM, APIC, plane strain). Off by default; no_std-capable. |
//!
//! # Example
//!
//! ```rust
//! use alice_physics_core::{PhysicsWorld, PhysicsConfig, RigidBody, Fix128, Vec3Fix};
//!
//! // Create physics world
//! let config = PhysicsConfig::default();
//! let mut world = PhysicsWorld::new(config);
//!
//! // Add a dynamic body
//! let body = RigidBody::new_dynamic(
//!     Vec3Fix::from_int(0, 10, 0),  // position
//!     Fix128::ONE,                   // mass = 1
//! );
//! let body_id = world.add_body(body);
//!
//! // Step simulation (60 frames at 1/60 second)
//! let dt = Fix128::from_ratio(1, 60);
//! for _ in 0..60 {
//!     world.step(dt).expect("nothing in this world is refused");
//! }
//!
//! // Body should have fallen under gravity
//! let pos = world.bodies[body_id].position;
//! assert!(pos.y < Fix128::from_int(10), "Body fell under gravity");
//! ```
//!
//! # Modules
//!
//! ## Core
//! - [`math`]: Fixed-point math primitives (Fix128, `Vec3Fix`, `QuatFix`, `Mat3Fix`, CORDIC)
//! - [`collider`]: Collision shapes (Sphere, Capsule, `ConvexHull`, AABB) and GJK/EPA detection
//! - [`solver`]: XPBD physics solver, rigid body dynamics, constraint batching
//! - [`bvh`]: Linear BVH for broad-phase collision detection (Morton codes, stackless traversal)
//! - [`error`]: Unified physics error type (`PhysicsError`)
//!
//! ## Collision Shapes
//! - [`box_collider`]: Oriented Bounding Box (OBB) with GJK support
//! - [`compound`]: Multi-shape compound collider with local transforms
//! - [`cone`]: Cone collider with GJK support (apex +Y, base -Y)
//! - [`convex_mesh_builder`]: Incremental convex hull builder from point sets
//! - [`cylinder`]: Cylinder collider with GJK support
//! - [`ellipsoid`]: Ellipsoid collider with three independent semi-axes
//! - [`plane_collider`]: Infinite plane collider (sphere/AABB intersection)
//! - [`sdf_collider`]: SDF-based collision shapes (distance field surfaces)
//! - [`spherical_terrain`]: Sphere-world ground as a radial height field, and central gravity
//! - [`torus`]: Torus collider with major/minor radii
//! - [`wedge`]: Wedge (triangular prism) collider with 6 vertices
//!
//! ## Spatial Acceleration
//! - [`dynamic_bvh`]: Incremental AABB tree with O(log n) insert/remove/update
//! - [`spatial`]: Hash grid for neighbor queries (shared across fluid, cloth)
//! - [`contact_cache`]: Persistent contact manifold cache with `HashMap` O(1) lookup
//!
//! ## Constraints & Dynamics
//! - [`joint`]: Joint constraints (Ball, Hinge, Fixed, Slider, Spring, D6, `ConeTwist`)
//! - [`joint_extra`]: Advanced joints (Pulley, Gear, Weld, Rack-and-Pinion, Mouse)
//! - [`motor`]: PD controllers and joint motors
//! - [`articulation`]: Articulated bodies (ragdolls, robotic arms, Featherstone)
//! - [`force`]: Custom force fields (wind, gravity, buoyancy, vortex, explosion, magnetic)
//! - [`sleeping`]: Sleep/wake and island management (Union-Find)
//! - [`filter`]: Collision filtering with layer/mask bitmasks (see [`filter::layers`])
//! - [`material`]: Material pair table (friction, restitution, combine rules)
//!
//! ## Queries
//! - [`raycast`]: Ray casting against spheres, AABBs, capsules, planes
//! - [`shape_raycast`]: World ray queries against the geometry bodies collide as (shapes, compounds, static colliders, SDF)
//! - [`sensors`]: Simulated lidar, contact sensor and IMU with deterministic Gaussian noise
//! - [`query`]: Shape cast (sphere, capsule) and overlap queries (sphere, AABB)
//! - [`ccd`]: Continuous collision detection (TOI, conservative advancement, speculative)
//!
//! ## Soft Body & Simulation
//! - [`rope`]: XPBD distance chain rope and cable simulation
//! - [`thick_chain`]: A chain of links of fixed area in 2D that thins as it stretches, squeezed by walls given as a signed distance field
//! - [`cloth`]: XPBD triangle mesh cloth with self-collision
//! - [`fluid`]: Position-Based Fluids (PBF) with spatial hash grid
//! - [`deformable`]: FEM-XPBD deformable body simulation
//! - [`vehicle`]: Vehicle physics (wheel, suspension, engine, steering)
//! - [`vehicle_dynamics`]: Per-wheel vehicle dynamics (tyre models, wheel spin, brakes / ABS, road surfaces and weather, powertrain, scenario metrics and lossless replay)
//! - [`character`]: Kinematic capsule-based character controller (move-and-slide)
//! - [`world_character`]: `PhysicsWorld::move_character`, move-and-slide of a character against the world's collided geometry
//! - [`trimesh`]: Triangle mesh collision with BVH acceleration (Moller-Trumbore)
//! - [`heightfield`]: Height field terrain collision (bilinear interpolation)
//! - [`cloth_fluid`]: Cloth-fluid coupling (drag, buoyancy, boundary repulsion)
//! - [`rope_attach`]: Rope attachment to rigid bodies with compliance and break force
//! - [`soft_body_cut`]: Plane-based cutting of deformable bodies and cloth
//! - [`particle`]: General-purpose particle system with emitters and force fields
//!
//! ## 2D Physics
//! - [`physics2d`]: Complete 2D engine (SAT collision, XPBD solver, joints)
//!
//! ## Mesh & I/O Utilities
//! - [`mass_properties`]: Mass and inertia tensor computation for standard shapes
//! - [`collision_mesh_gen`]: Marching cubes SDF-to-mesh with simplification
//! - [`scene_io`]: Binary (.aphys) and JSON scene serialization (`std`)
//!
//! ## Visualization
//! - [`heatmap`]: Stress/temperature heatmap with viridis colormap
//! - [`flow_viz`]: Fluid flow arrows and streamline generation
//! - [`contact_viz`]: Contact force arrows and friction cone visualization
//!
//! ## SDF Integration
//! - [`sdf_manifold`]: Multi-point contact manifold from SDF surfaces
//! - [`sdf_ccd`]: Sphere tracing continuous collision detection for SDF
//! - [`sdf_force`]: SDF-driven force fields (attract, repel, contain, flow)
//! - [`sdf_destruction`]: Real-time CSG boolean destruction (`std`)
//! - [`sdf_adaptive`]: Adaptive SDF evaluation with distance-based LOD (`std`)
//! - [`convex_decompose`]: Convex decomposition from SDF voxel grid (`std`)
//! - [`gpu_sdf`]: GPU compute shader interface for batch SDF evaluation (`std`)
//!
//! ## SDF Simulation Modifiers (`std`)
//! - [`sim_field`]: 3D scalar/vector fields with trilinear interpolation and diffusion
//! - [`sim_modifier`]: Physics modifier chain for SDF surfaces
//! - [`thermal`]: Heat diffusion, melt, thermal expansion, freeze
//! - [`pressure`]: Contact-force deformation (crush, bulge, dent)
//! - [`erosion`]: Wind, water, chemical, ablation erosion
//! - [`fracture`]: Stress-driven crack propagation with CSG subtraction
//! - [`phase_change`]: Solid/liquid/gas transitions driven by temperature
//! - [`coupled_field`]: Deterministic `Fix128` channel for sharing one field between physics
//!
//! ## Game Systems
//! - [`animation_blend`]: Ragdoll animation blending with SLERP
//! - [`audio_physics`]: Physics-based audio parameter generation
//! - [`netcode`]: Deterministic simulation with frame input, checksum, rollback
//! - [`fluid_netcode`]: Deterministic fluid netcode with delta compression (`std`)
//! - [`interpolation`]: Substep interpolation with SLERP quaternion blending
//! - [`debug_render`]: Wireframe visualization API (bodies, contacts, joints, BVH)
//! - [`profiling`]: Per-stage timer and per-frame statistics
//!
//! ## Analytics & Privacy (`std`)
//! - [`sketch`]: Probabilistic sketches (`HyperLogLog`, `DDSketch`, Count-Min)
//! - [`anomaly`]: Streaming anomaly detection (MAD, EWMA, Z-score)
//! - [`privacy`]: Local differential privacy (Laplace, RAPPOR)
//! - [`pipeline`]: Lock-free metric aggregation pipeline
//!
//! ## Utility
//! - [`rng`]: Deterministic pseudo-random number generator (PCG-XSH-RR)
//! - [`event`]: Contact and trigger event tracking
//!
//! ## Feature-Gated
//! - `neural`: Deterministic neural controller (ALICE-ML, `--features neural`)
//! - `ffi`: C FFI for Unity/UE5 game engines (`--features ffi`)
//! - `analytics_bridge`: Simulation profiling bridge (`--features analytics`)
//!
//! # Determinism
//!
//! This engine guarantees bit-exact results by:
//!
//! 1. Using 128-bit fixed-point instead of IEEE 754 floating-point
//! 2. CORDIC algorithm for trigonometry (no FPU instructions)
//! 3. Fixed iteration counts in all algorithms
//! 4. Deterministic sorting (stable sort with explicit comparators)
//!
//! This makes it suitable for:
//! - Lockstep multiplayer games
//! - Rollback netcode
//! - Replay systems
//! - Distributed physics simulation

// TGS solver family (`solver_tgs*`) modules opt out of missing_docs
// locally with `#![allow(missing_docs)]` while their per-item `///`
// docs are being backfilled (Turn E follow-up). The rest of the crate
// is now under `deny` — verified 0 warnings via
// `cargo doc --no-deps --all-features` at v0.14.0-preview.3 landing,
// escalated from `warn` on 2026-09-13 (v1.0 roadmap Item D).
#![deny(missing_docs)]
#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(all(feature = "wasm", feature = "ffi"))]
compile_error!("Features `wasm` and `ffi` are mutually exclusive. Enable only one.");

#[cfg(all(feature = "wasm", not(feature = "std")))]
compile_error!("Feature `wasm` requires `std`.");

#[cfg(not(feature = "std"))]
extern crate alloc;

// Test builds only: lets a module compile an integration test file (which
// names the crate `alice_physics_core`) as part of the lib tests, so its lines count
// in the `--lib` coverage.
#[cfg(test)]
extern crate self as alice_physics_core;

pub mod acoustic_wave;
pub mod aeroelasticity;
#[cfg(feature = "analytics")]
pub mod analytics_bridge;
pub mod animation_blend;
pub mod anisotropic;
pub mod anisotropic_friction;
#[cfg(feature = "std")]
pub mod anomaly;
pub mod articulation;
pub mod atmosphere;
pub mod audio_physics;
pub mod axis_lock;
pub mod beam_stress;
pub mod bimaterial;
pub mod box_collider;
#[cfg(feature = "std")]
pub mod bridging;
pub mod buckling;
pub mod buoyancy_zone;
pub mod bvh;
pub mod ccd;
#[cfg(feature = "std")]
pub mod cfd_solver;
pub mod character;
pub mod character_state;
pub mod cloth;
pub mod cloth_fluid;
/// A cloth stepped by the world's substeps through the participant contract
pub mod cloth_participant;
pub mod collider;
pub mod collision_mesh_gen;
pub mod compound;
pub mod compressible;
pub mod cone;
pub mod contact_cache;
pub mod contact_viz;
#[cfg(feature = "std")]
pub mod convex_decompose;
pub mod convex_mesh_builder;
pub mod coupled_field;
pub mod coupled_iteration;
pub mod coupling_medium;
pub mod creep_longterm;
pub mod crowd_force;
pub mod cubic_elastic_fem;
pub mod cylinder;
pub mod damped_spring;
pub mod damping_rayleigh;
pub mod debug_render;
pub mod deformable;
/// Deterministic `f32` / `f64` transcendentals (cross-platform bit-exact).
///
/// Since 1.3.0 the implementation lives in the [`alice_det_math`] crate;
/// every function here is an `#[inline]` delegation to it, so
/// `alice_physics_core::det_math::sin` and `alice_det_math::sin` are the same law
/// — ALICE-SDF's evaluator uses the same crate, which is what makes the
/// `SdfField` boundary bit-exact across the two. Available without `std`
/// (software `sqrt`; same bits).
///
/// The functions are delegations rather than a `pub use` because
/// `cargo-semver-checks` cannot see items re-exported from another crate and
/// would report the 1.2.0 API as removed.
pub mod det_math {
    pub use alice_det_math::{acos64, asin64, round, round64, sin_cos, sqrt, sqrt64};

    // written out one by one (not through a macro), so a reader of the calls (ALICE-Law's
    // scripts/fold_set_check.py) sees each alice-det-math function this crate calls
    /// Delegates to [`alice_det_math::sin`].
    #[inline]
    #[must_use]
    pub fn sin(x: f32) -> f32 {
        alice_det_math::sin(x)
    }

    /// Delegates to [`alice_det_math::cos`].
    #[inline]
    #[must_use]
    pub fn cos(x: f32) -> f32 {
        alice_det_math::cos(x)
    }

    /// Delegates to [`alice_det_math::exp`].
    #[inline]
    #[must_use]
    pub fn exp(x: f32) -> f32 {
        alice_det_math::exp(x)
    }

    /// Delegates to [`alice_det_math::powf`].
    #[inline]
    #[must_use]
    pub fn powf(x: f32, y: f32) -> f32 {
        alice_det_math::powf(x, y)
    }

    /// Delegates to [`alice_det_math::powi`].
    #[inline]
    #[must_use]
    pub fn powi(x: f32, n: i32) -> f32 {
        alice_det_math::powi(x, n)
    }

    /// Delegates to [`alice_det_math::cbrt`].
    #[inline]
    #[must_use]
    pub fn cbrt(x: f32) -> f32 {
        alice_det_math::cbrt(x)
    }

    /// Delegates to [`alice_det_math::hypot`].
    #[inline]
    #[must_use]
    pub fn hypot(x: f32, y: f32) -> f32 {
        alice_det_math::hypot(x, y)
    }

    /// Delegates to [`alice_det_math::acos`].
    #[inline]
    #[must_use]
    pub fn acos(x: f32) -> f32 {
        alice_det_math::acos(x)
    }

    /// Delegates to [`alice_det_math::exp64`].
    #[inline]
    #[must_use]
    pub fn exp64(x: f64) -> f64 {
        alice_det_math::exp64(x)
    }

    /// Delegates to [`alice_det_math::ln64`].
    #[inline]
    #[must_use]
    pub fn ln64(x: f64) -> f64 {
        alice_det_math::ln64(x)
    }

    /// Delegates to [`alice_det_math::powf64`].
    #[inline]
    #[must_use]
    pub fn powf64(x: f64, y: f64) -> f64 {
        alice_det_math::powf64(x, y)
    }

    // max / min with a defined result on every target and profile
    //
    // `f32::max` / `f32::min` (and `f64`) leave the sign of an equal pair of
    // zeros unspecified, and the targets differ: aarch64 returns +0 from max and
    // -0 from min, x86_64 returns the argument (`0.0f32.max(-0.0)` is -0 there),
    // and x86_64's `f64::min(0.0, -0.0)` is -0 unoptimized and +0 optimized
    // alice-det-math's `max` / `min` / `max64` / `min64` fix that case: a NaN
    // operand yields the other operand (as std does), two NaN operands give the
    // canonical NaN, an equal pair of zeros yields +0 from max and -0 from min
    // (IEEE 754-2019 maximumNumber / minimumNumber, which is what aarch64
    // already returns), and every other pair is ordered by value Production
    // code uses them through this module; the lib clippy pass forbids
    // `f32::max` / `f32::min` / `f64::max` / `f64::min`
    // (`.github/clippy-lib/clippy.toml`), and `scripts/no_private_minmax.py`
    // refuses a crate-local copy of the four
    pub(crate) use alice_det_math::{max, max64, min, min64};
    // `f32::clamp` passes a NaN payload through and panics on a NaN or inverted bound;
    // alice-det-math's clamp (ALICE-Law G2, the clamp owner is alice-det-math) is
    // `min(max(x, low), high)` with the G2 max and min since 0.5.2 at 39507d1b: the
    // canonical NaN for a NaN `x`, a NaN bound is no bound, the high bound wins when the
    // bounds are inverted, and clamp(-0, +0, hi) is +0. `f32::clamp` is banned in library
    // code (`.github/clippy-lib/clippy.toml`)
    pub(crate) use alice_det_math::metric::clamp;

    /// The f64 clamp sites call this one function: alice-det-math has no 64-bit
    /// clamp yet, and `f64::clamp` is banned in library code. It does what
    /// `f64::clamp` does, step for step (the bounds asserted ordered, which also
    /// refuses a NaN bound, then the two comparisons, so a NaN `x` passes through
    /// with its payload), unlike alice-det-math's 32-bit clamp. Listed in
    /// `scripts/g2-rewrite-sites.tsv` (ALICE-Law G2 counts it as a pending site);
    /// it moves to the 64-bit clamp of alice-det-math when that exists
    #[inline]
    pub(crate) fn raw_clamp64(x: f64, lo: f64, hi: f64) -> f64 {
        assert!(
            lo <= hi,
            "lo > hi, or a bound is NaN: lo = {lo:?}, hi = {hi:?}"
        );
        let mut y = x;
        if y < lo {
            y = lo;
        }
        if y > hi {
            y = hi;
        }
        y
    }

    #[cfg(test)]
    mod max_min_tests {
        use super::{max, max64, min, min64};

        // the expected value on {-inf, -1, -0, +0, +1, +inf, NaN}^2, written out
        // by rule rather than computed with the std functions under test
        fn expected_max(a: f64, b: f64) -> f64 {
            match (a.is_nan(), b.is_nan()) {
                (true, _) => b,
                (_, true) => a,
                _ if a > b => a,
                _ if b > a => b,
                // equal: only the zero pair can differ in bits
                _ => {
                    if a != 0.0 {
                        a
                    } else if a.is_sign_negative() && b.is_sign_negative() {
                        -0.0
                    } else {
                        0.0
                    }
                }
            }
        }

        fn expected_min(a: f64, b: f64) -> f64 {
            match (a.is_nan(), b.is_nan()) {
                (true, _) => b,
                (_, true) => a,
                _ if a < b => a,
                _ if b < a => b,
                _ => {
                    if a == 0.0 && (a.is_sign_negative() || b.is_sign_negative()) {
                        -0.0
                    } else {
                        a
                    }
                }
            }
        }

        const LATTICE: [f64; 7] = [
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f64::INFINITY,
            f64::NAN,
        ];

        fn same(x: f64, y: f64) -> bool {
            (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits()
        }

        #[test]
        fn max_and_min_follow_the_rule_on_the_signed_zero_lattice() {
            let mut compared = 0;
            for &a in &LATTICE {
                for &b in &LATTICE {
                    // black_box keeps the comparisons at run time, so the
                    // profile under test compiles the branches itself
                    let (x, y) = (core::hint::black_box(a), core::hint::black_box(b));
                    let (xf, yf) = (x as f32, y as f32);
                    assert!(
                        same(max64(x, y), expected_max(a, b)),
                        "max64({a:?}, {b:?}) = {:?}",
                        max64(x, y)
                    );
                    assert!(
                        same(min64(x, y), expected_min(a, b)),
                        "min64({a:?}, {b:?}) = {:?}",
                        min64(x, y)
                    );
                    assert!(
                        same(f64::from(max(xf, yf)), expected_max(a, b)),
                        "max({a:?}, {b:?}) = {:?}",
                        max(xf, yf)
                    );
                    assert!(
                        same(f64::from(min(xf, yf)), expected_min(a, b)),
                        "min({a:?}, {b:?}) = {:?}",
                        min(xf, yf)
                    );
                    compared += 4;
                }
            }
            assert_eq!(compared, 4 * 49);
        }

        #[test]
        fn the_zero_pair_has_the_documented_sign_in_both_orders() {
            let (p, n) = (
                core::hint::black_box(0.0f32),
                core::hint::black_box(-0.0f32),
            );
            assert_eq!(max(p, n).to_bits(), 0x0000_0000);
            assert_eq!(max(n, p).to_bits(), 0x0000_0000);
            assert_eq!(min(p, n).to_bits(), 0x8000_0000);
            assert_eq!(min(n, p).to_bits(), 0x8000_0000);
            let (p, n) = (
                core::hint::black_box(0.0f64),
                core::hint::black_box(-0.0f64),
            );
            assert_eq!(max64(p, n).to_bits(), 0);
            assert_eq!(max64(n, p).to_bits(), 0);
            assert_eq!(min64(p, n).to_bits(), 0x8000_0000_0000_0000);
            assert_eq!(min64(n, p).to_bits(), 0x8000_0000_0000_0000);
        }

        /// oracle (alice-det-math's NaN policy): two NaN operands give the
        /// canonical NaN, whatever their payloads and signs, in both orders
        #[test]
        fn a_pair_of_nans_gives_the_canonical_nan() {
            let nans32 = [
                0x7fc0_0000u32,
                0xffc0_0000,
                0x7fa1_2345,
                0xffc0_0001,
                0x7f80_0001,
            ];
            let mut compared = 0;
            for &x in &nans32 {
                for &y in &nans32 {
                    let (a, b) = (
                        core::hint::black_box(f32::from_bits(x)),
                        core::hint::black_box(f32::from_bits(y)),
                    );
                    assert_eq!(
                        max(a, b).to_bits(),
                        f32::NAN.to_bits(),
                        "max({x:08x}, {y:08x})"
                    );
                    assert_eq!(
                        min(a, b).to_bits(),
                        f32::NAN.to_bits(),
                        "min({x:08x}, {y:08x})"
                    );
                    compared += 2;
                }
            }
            let nans64 = [
                0x7ff8_0000_0000_0000u64,
                0xfff8_0000_0000_0000,
                0x7ff0_0000_0000_0001,
                0xfff8_0000_0000_0001,
            ];
            for &x in &nans64 {
                for &y in &nans64 {
                    let (a, b) = (
                        core::hint::black_box(f64::from_bits(x)),
                        core::hint::black_box(f64::from_bits(y)),
                    );
                    assert_eq!(
                        max64(a, b).to_bits(),
                        f64::NAN.to_bits(),
                        "max64({x:016x}, {y:016x})"
                    );
                    assert_eq!(
                        min64(a, b).to_bits(),
                        f64::NAN.to_bits(),
                        "min64({x:016x}, {y:016x})"
                    );
                    compared += 2;
                }
            }
            assert_eq!(compared, 2 * 25 + 2 * 16);
        }

        /// oracle (rule, bit-exact): on a fixed-seed sweep of bit patterns,
        /// every pair with at most one NaN gives the value of the rule above
        /// to the bit (the NaN operand yields the other one unchanged) Random
        /// bit patterns almost never give a pair of zeros, so every fifth
        /// operand is drawn from ±0, the smallest subnormals and ±inf
        #[test]
        fn pairs_with_at_most_one_nan_follow_the_rule_bit_for_bit() {
            let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
            let mut next = move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            const SPECIAL32: [u32; 6] = [0, 0x8000_0000, 1, 0x8000_0001, 0x7f80_0000, 0xff80_0000];
            const SPECIAL64: [u64; 6] = [
                0,
                1 << 63,
                1,
                (1 << 63) | 1,
                0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000,
            ];
            let mut compared = 0u64;
            let mut zero_pairs = 0u64;
            for k in 0..200_000u64 {
                let r = next();
                let pick32 = |bits: u32, j: u64| {
                    if j % 5 == 0 {
                        SPECIAL32[(bits as usize) % 6]
                    } else {
                        bits
                    }
                };
                let (a, b) = (
                    f32::from_bits(pick32(r as u32, k)),
                    f32::from_bits(pick32((r >> 32) as u32, k / 5 + k)),
                );
                if a == 0.0 && b == 0.0 {
                    zero_pairs += 1;
                }
                if a.is_nan() && b.is_nan() {
                    continue;
                }
                let (x, y) = (core::hint::black_box(a), core::hint::black_box(b));
                // widening a non-NaN f32 is exact, and the rule returns a non-NaN here
                let (ea, eb) = (f64::from(a), f64::from(b));
                assert_eq!(
                    f64::from(max(x, y)).to_bits(),
                    expected_max(ea, eb).to_bits()
                );
                assert_eq!(
                    f64::from(min(x, y)).to_bits(),
                    expected_min(ea, eb).to_bits()
                );
                let pick64 = |bits: u64, j: u64| {
                    if j % 5 == 0 {
                        SPECIAL64[(bits as usize) % 6]
                    } else {
                        bits
                    }
                };
                let (c, d) = (
                    f64::from_bits(pick64(next(), k)),
                    f64::from_bits(pick64(next(), k / 5 + k)),
                );
                if c == 0.0 && d == 0.0 {
                    zero_pairs += 1;
                }
                if !(c.is_nan() && d.is_nan()) {
                    let (x, y) = (core::hint::black_box(c), core::hint::black_box(d));
                    assert_eq!(max64(x, y).to_bits(), expected_max(c, d).to_bits());
                    assert_eq!(min64(x, y).to_bits(), expected_min(c, d).to_bits());
                    compared += 2;
                }
                compared += 2;
            }
            assert!(compared > 700_000, "compared {compared}");
            assert!(zero_pairs > 100, "zero pairs {zero_pairs}");
        }
    }

    #[cfg(test)]
    mod delegation_tests {
        // each delegation returns the bits of the alice-det-math function it names, on
        // inputs that cover the reduction branches (signs, zero, below and above one,
        // large, the non-finite values)
        const F32: [f32; 12] = [
            0.0,
            -0.0,
            0.3,
            -0.7,
            1.0,
            2.5,
            -3.75,
            100.0,
            1.0e-6,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        const F64: [f64; 12] = [
            0.0,
            -0.0,
            0.3,
            -0.7,
            1.0,
            2.5,
            -3.75,
            100.0,
            1.0e-12,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];

        fn check32(name: &str, ours: impl Fn(f32) -> f32, theirs: impl Fn(f32) -> f32) -> usize {
            for &x in &F32 {
                let x = core::hint::black_box(x);
                assert_eq!(ours(x).to_bits(), theirs(x).to_bits(), "{name}({x:?})");
            }
            F32.len()
        }

        fn check64(name: &str, ours: impl Fn(f64) -> f64, theirs: impl Fn(f64) -> f64) -> usize {
            for &x in &F64 {
                let x = core::hint::black_box(x);
                assert_eq!(ours(x).to_bits(), theirs(x).to_bits(), "{name}({x:?})");
            }
            F64.len()
        }

        #[test]
        fn every_delegation_returns_the_bits_of_the_function_it_names() {
            let mut compared = 0;
            compared += check32("sin", super::sin, alice_det_math::sin);
            compared += check32("cos", super::cos, alice_det_math::cos);
            compared += check32("exp", super::exp, alice_det_math::exp);
            compared += check32("cbrt", super::cbrt, alice_det_math::cbrt);
            compared += check32("acos", super::acos, alice_det_math::acos);
            compared += check64("exp64", super::exp64, alice_det_math::exp64);
            compared += check64("ln64", super::ln64, alice_det_math::ln64);
            for &y in &F32 {
                compared += check32(
                    "powf",
                    |x| super::powf(x, y),
                    |x| alice_det_math::powf(x, y),
                );
                compared += check32(
                    "hypot",
                    |x| super::hypot(x, y),
                    |x| alice_det_math::hypot(x, y),
                );
            }
            for &y in &F64 {
                compared += check64(
                    "powf64",
                    |x| super::powf64(x, y),
                    |x| alice_det_math::powf64(x, y),
                );
            }
            for n in [-3, -1, 0, 1, 2, 7] {
                compared += check32(
                    "powi",
                    |x| super::powi(x, n),
                    |x| alice_det_math::powi(x, n),
                );
            }
            assert_eq!(compared, 7 * 12 + 3 * 12 * 12 + 6 * 12);
        }

        #[test]
        fn raw_clamp64_does_what_f64_clamp_does() {
            let mut compared = 0;
            for &x in &F64 {
                for (lo, hi) in [(-1.0, 1.0), (0.0, 0.0), (-0.0, 0.0), (2.0, 200.0)] {
                    let got = super::raw_clamp64(core::hint::black_box(x), lo, hi);
                    #[allow(
                        clippy::disallowed_methods,
                        reason = "independent reference: the standard library's f64::clamp, which raw_clamp64 must match bit for bit"
                    )]
                    let want = x.clamp(lo, hi);
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "raw_clamp64({x:?}, {lo:?}, {hi:?}) = {got:?}, f64::clamp {want:?}"
                    );
                    compared += 1;
                }
            }
            assert_eq!(compared, 48);
        }

        #[test]
        #[should_panic(expected = "lo > hi")]
        fn raw_clamp64_refuses_inverted_bounds() {
            let _ = super::raw_clamp64(0.5, 1.0, -1.0);
        }

        #[test]
        #[should_panic(expected = "a bound is NaN")]
        fn raw_clamp64_refuses_a_nan_bound() {
            let _ = super::raw_clamp64(0.5, f64::NAN, 1.0);
        }
    }
}
// also built for the lib tests in every feature set: its oracles must run wherever the mutation
// tests do (an in-diff run without a binding feature otherwise compiled none of them and reported
// every mutant of a binding change as missed)
#[cfg(any(feature = "ffi", feature = "wasm", feature = "python", test))]
// ALLOW-DEAD: binding helpers are compiled for their lib oracles in a build without a binding feature, where only the bindings call them
#[cfg_attr(
    not(any(feature = "ffi", feature = "wasm", feature = "python")),
    allow(
        dead_code,
        reason = "a lib test build without a binding feature compiles the binding helpers for their oracles; only the bindings call them"
    )
)]
mod binding_api;
pub mod dynamic_bvh;
#[cfg(feature = "std")]
pub mod dynamic_fem;
pub mod electromagnetic;
pub mod ellipsoid;
#[cfg(feature = "std")]
pub mod erosion;
pub mod error;
pub mod euler_fv;
pub mod eulerian_grid;
pub mod event;
pub mod fatigue;
#[cfg(feature = "ffi")]
pub mod ffi;
pub mod filament_db;

pub(crate) mod body_collider;
pub mod fillet_stress;
pub mod filter;
#[cfg(feature = "std")]
pub mod flow_viz;
pub mod fluid;
#[cfg(feature = "std")]
pub mod fluid_boundary_map;
#[cfg(feature = "std")]
pub mod fluid_netcode;
#[cfg(feature = "std")]
pub mod fluid_participant;
pub mod force;
#[cfg(feature = "std")]
pub mod fracture;
#[cfg(feature = "std")]
pub mod fsi_advanced;
#[cfg(feature = "std")]
pub mod gpu_sdf;
pub mod heatmap;
pub mod heightfield;
pub mod hyperelastic;
#[cfg(feature = "std")]
pub mod ik_physics_bridge;
pub mod interface_capture;
pub mod interpolation;
pub mod joint;
pub mod joint_extra;
pub mod kepler;
pub mod kinematic_loop;
#[cfg(feature = "std")]
pub mod laminate;
pub mod laminate_failure;
// Content identifier of the rules a world is configured with.
mod fix128_kernels;
pub mod holds;
// Pairing points with places at the least sum of squared distances (exact, deterministic).
pub mod assign;
pub mod input_log;
pub mod law_id;
pub mod layer_adhesion;
pub mod lift_drag;
/// Small-strain linear elastic FEM on tetrahedra (P1), producing a Cauchy
/// stress tensor per element from an [`sdf_fem_mesh::SdfTetMesh`].
///
/// `std` only, because its input is: [`sdf_fem_mesh`] deduplicates vertices
/// through a `HashMap`, which `alloc` does not provide, so it carries the same
/// gate. Adding `alloc` imports here would not help — the module cannot be
/// built at all without the type it consumes.
#[cfg(feature = "std")]
pub mod linear_elastic_fem;
pub mod linear_solver;
pub mod mass_properties;
pub mod material;
pub mod math;
pub mod math_util;
pub mod maxwell_fdtd;
pub mod metric;
pub mod modal;
pub mod molecular_dynamics;
pub mod motor;
pub mod multiphase;
pub mod nbody;
pub mod netcode;
#[cfg(feature = "std")]
pub mod netcode_prediction;
#[cfg(feature = "neural")]
pub mod neural;
pub mod non_newtonian;
pub mod pair_potential;
pub mod particle;
#[cfg(feature = "std")]
pub mod phase_change;
#[cfg(feature = "std")]
pub mod piezoelectric;
#[cfg(feature = "std")]
pub mod pipeline;
pub mod plane_collider;
pub mod plastic;
#[cfg(feature = "std")]
pub mod pressure;
pub mod prestressed;
pub mod print_orientation;
#[cfg(feature = "std")]
pub mod print_pipeline_solver;
#[cfg(feature = "std")]
pub mod privacy;
pub mod profiling;
#[cfg(feature = "python")]
mod python;
pub mod quadratic_elastic_fem;
pub mod query;
pub mod ragdoll;
pub mod raycast;
pub mod rng;
#[cfg(feature = "std")]
pub mod rolling_contact;
pub mod rope;
/// A visitor's touch on a body (grab, drag, let go) as inputs a log carries
pub mod touch;
/// Layered touch playback on soft bodies: one hand per layer, the override rule, an active-body budget
pub mod touch_layers;
/// Limits on a layered touch playback (reversals per second, distance from rest) and weakening the top layer
pub mod touch_limits;
// 二次運動の鎖 (髪・尻尾・リボン・スカート): pose を慣性・重力・pose への引き戻しで追う粒子、
// 長さ > 角度の制限 > capsule の衝突 の順に拘束 (Fix128、CORDIC の三角関数)
pub mod rope_attach;
pub mod rope_participant;
pub mod rotor;
#[cfg(feature = "std")]
pub mod scene_io;
#[cfg(feature = "std")]
pub mod sdf_adaptive;
pub mod sdf_ccd;
pub mod sdf_character;
pub mod sdf_collider;
#[cfg(feature = "std")]
pub mod sdf_destruction;
#[cfg(feature = "std")]
pub mod sdf_fem_mesh;
pub mod sdf_force;
pub mod sdf_manifold;
#[cfg(feature = "std")]
pub mod sdf_sph;
pub mod sdf_wind_field;
pub mod secondary_chain;
// Content hash of the stepping semantics; no `cfg`: the same value in every build.
pub mod semantics;
pub mod sensors;
pub mod shape;
pub mod shape_raycast;
#[cfg(feature = "std")]
pub mod sim_field;
#[cfg(feature = "std")]
pub mod sim_modifier;
pub mod static_collider;
pub mod structural_solver;
#[cfg(feature = "std")]
pub mod support_volume;
pub mod surface_tension_csf;
pub mod thick_chain;
#[cfg(feature = "std")]
pub mod thin_wall;
pub mod vibration_wall;
pub mod warp_risk;
// 閉じた箱の中の浮力で上がる煙 (熱と煤は整数で厳密、速度は cfd_solver)
#[cfg(feature = "std")]
pub mod smoke_plume;
// 地面に落ち、滑り、止まる柔らかい塊 (四面体の弾性体) を world の住民として走らせる
pub mod soft_block;
// 窪みに溜まる・縁で溢れる・勾配を流れる・蒸発する薄い水の層 (体積は整数で厳密)
pub mod water_film;
pub mod water_spray;
// 気体の管 (衝撃波・膨張波・熱の脈) を world の住民として走らせる
pub mod gas_tube;
// 原子の箱 (溶ける・沸く・飛ぶ、Lennard-Jones の分子動力学) を world の住民として走らせる
pub mod atom_box;
// 溶けて固まる箱 (固体と液体で違う熱の伝わり方、潜熱、残った固体の表面) を world の住民として走らせる
pub mod melting_box;
// 熱で曲がる二枚重ねの金属の帯 (釣り合いから出る曲がり、帯に沿う熱、空気への逃げ) を world の住民として走らせる
pub mod bimetal_strip;
// 隆起する土地を川が削り、斜面が這い、湖が出口から抜ける地形を world の住民として走らせる
pub mod river_land;
// 落ちた球が跡を残して跳ね、跡の中に収まる塊 (押す間は一定の圧、1 回の当たりに 1 つのエネルギーの釣り合い) を world の住民として走らせる
pub mod dent_block;
// 平らな波の場 (ガラスと金属の中を進む Ez・Hx・Hy) を world の住民として走らせる
pub mod wave_field;
pub mod wave_ship;
pub mod wind_zone;
pub mod world_character;
pub mod world_participant;
pub mod world_shape_query;

pub mod physics2d;

/// 2D material point method for soft solids (MLS-MPM, APIC, plane strain, `Q64.64`), behind
/// the `mpm2d` feature (off by default)
#[cfg(feature = "mpm2d")]
pub mod mpm2d;

#[cfg(feature = "gpu-solver-bridge")]
pub mod gpu_bridge;
#[cfg(feature = "std")]
pub mod sketch;
pub mod sleeping;
pub mod smoke_fire;
pub mod soft_body_cut;
pub mod solver;
// Gyroscopic term `ω × Iω` by symplectic splitting, shared by XPBD and TGS.
pub(crate) mod gyroscopic;
// solver_tgs* family: pub(crate) since v0.14.0-preview.8 (v1.0 Item B
// Option C — TGS extension mechanism with zero downstream adoption is
// hidden from the public surface; re-expose via semver-minor bump if
// concrete demand emerges).
pub(crate) mod det_hash;
// fixed-slab data parallelism whose bits do not depend on the thread count
pub(crate) mod par_slabs;
#[cfg(feature = "std")]
pub(crate) mod solver_tgs;
#[cfg(feature = "std")]
pub(crate) mod solver_tgs_hooks_6dof_oriented;
#[cfg(feature = "std")]
pub(crate) mod solver_tgs_hooks_6dof_oriented_scoped;
// Adapter from `solver::RigidBody` / `ContactConstraint` to the solver_tgs*
// family's oriented body/contact types — the production entry point for
// `SolverBackend::Tgs` (`PhysicsWorld::step_tgs`). std-gated for the same
// reason as the rest of `solver_tgs*` (the family uses `std::collections::HashMap`).
#[cfg(feature = "std")]
pub(crate) mod solver_tgs_backend;
pub mod spatial;
pub mod spherical_terrain;
#[cfg(feature = "std")]
pub mod thermal;
pub mod thermal_stress;
pub mod torus;
#[cfg(feature = "std")]
pub mod transient_thermal;
pub mod trimesh;
pub mod turbulence;
pub mod vehicle;
pub mod vehicle_dynamics;
#[cfg(feature = "wasm")]
mod wasm;
pub mod wedge;
/// The position-based contact as a point constraint (Müller et al. 2020).
pub(crate) mod xpbd_contact;

// Re-export commonly used types
pub use animation_blend::{AnimationBlender, AnimationClip, BlendMode, SkeletonPose};
#[cfg(feature = "std")]
pub use anomaly::{
    AnomalyCallback, AnomalyEvent, CompositeDetector, EwmaDetector, MadDetector, StreamingMedian,
    ZScoreDetector,
};
pub use articulation::{ArticulatedBody, FeatherstoneSolver};
pub use audio_physics::{AudioConfig, AudioEvent, AudioGenerator, AudioMaterial};
pub use axis_lock::AxisLock;
pub use box_collider::OrientedBox;
pub use bvh::{BvhNode, BvhPrimitive, LinearBvh};
pub use ccd::{
    aabb_plane_toi, capsule_plane_toi, speculative_contact, sphere_capsule_toi, CcdConfig,
};
pub use character::{CharacterConfig, CharacterController, MoveResult, PushImpulse};
pub use cloth::{Cloth, ClothConfig, Grab, GrabId, OutlineDesc, OutlineError, SelfContactStats};
pub use cloth_fluid::{
    apply_cloth_boundary_to_fluid, apply_fluid_forces_to_cloth, ClothFluidCoupling,
};
pub use collider::{Capsule, CollisionResult, ConvexHull, ScaledShape, Sphere, Support, AABB};
pub use collision_mesh_gen::{
    compute_mesh_aabb, generate_collision_mesh, simplify_collision_mesh, CollisionMesh,
    CollisionMeshConfig,
};
#[cfg(feature = "std")]
pub use compound::{CompoundShape, ShapeRef};
pub use cone::Cone;
pub use contact_cache::{BodyPairKey, ContactCache, ContactManifold};
pub use contact_viz::{
    generate_contact_arrows, generate_friction_cones, ContactArrow, FrictionCone,
};
#[cfg(feature = "std")]
pub use convex_decompose::{DecomposeConfig, DecompositionResult};
pub use convex_mesh_builder::{build_convex_hull, compute_centroid};
pub use cylinder::Cylinder;
pub use debug_render::{debug_draw_world, DebugColor, DebugDrawData, DebugDrawFlags};
pub use deformable::{DeformableBody, DeformableConfig};
pub use dynamic_bvh::DynamicAabbTree;
pub use ellipsoid::Ellipsoid;
#[cfg(feature = "std")]
pub use erosion::{ErosionConfig, ErosionModifier, ErosionType};
pub use error::PhysicsError;
pub use event::{ContactEvent, ContactEventType, EventCollector, JointBreakEvent, TriggerEvent};
/// Re-export predefined collision layer constants for convenience.
pub use filter::layers;
pub use filter::CollisionFilter;
#[cfg(feature = "std")]
pub use flow_viz::{
    generate_flow_arrows, generate_streamlines, FlowArrow, FlowVizConfig, Streamlines,
};
pub use fluid::{DampingRate, Fluid, FluidConfig, NegativeDampingRate, PeriodicAxis};
#[cfg(feature = "std")]
pub use fluid_netcode::{FluidDelta, FluidSnapshot};
pub use force::{apply_force_fields, ForceField, ForceFieldInstance};
#[cfg(feature = "std")]
pub use fracture::{Crack, FractureConfig, FractureModifier};
#[cfg(feature = "std")]
pub use gpu_sdf::{
    batch_size, GpuDispatchConfig, GpuSdfBatch, GpuSdfInstancedBatch, GpuSdfMultiDispatch,
    GpuSdfQuery, GpuSdfResult,
};
pub use heatmap::{
    generate_stress_heatmap, generate_temperature_heatmap, heatmap_to_rgba, Heatmap, HeatmapConfig,
    SliceAxis,
};
pub use heightfield::HeightField;
pub use interpolation::{BodySnapshot, InterpolationState, WorldSnapshot};
#[allow(
    deprecated,
    reason = "re-exports the deprecated solve_joints_breakable for existing callers; removing it is a semver-major change"
)]
pub use joint::{
    solve_joints, solve_joints_breakable, solve_joints_breaking_on_force,
    solve_joints_with_reaction_forces,
};
pub use joint::{
    BallJoint, ConeTwistJoint, D6Joint, D6Motion, FixedJoint, HingeJoint, Joint, JointType,
    SliderJoint, SpringJoint,
};
pub use joint_extra::{
    solve_extra_joints, ExtraJoint, GearJoint, MouseJoint, PulleyJoint, RackAndPinionJoint,
    WeldJoint,
};
pub use mass_properties::{
    box_mass_properties, capsule_mass_properties, convex_hull_mass_properties,
    cylinder_mass_properties, sphere_mass_properties, translate_inertia, MassProperties,
};
pub use material::{CombineRule, CombinedMaterial, MaterialId, MaterialTable, PhysicsMaterial};
pub use math::{simd_width, Fix128, Mat3Fix, QuatFix, Vec3Fix, SIMD_WIDTH};
pub use motor::{JointMotor, MotorMode, PdController};
pub use netcode::{
    DeterministicSimulation, FrameInput, InputApplicator, NetcodeConfig, SimulationChecksum,
    SimulationSnapshot, WireError,
};
pub use particle::{
    LandingEvent, LandingTarget, Particle, ParticleEmitter, ParticleSystem, RunOff, RunOffEvents,
};
#[cfg(feature = "std")]
pub use phase_change::{Phase, PhaseChangeConfig, PhaseChangeModifier};
pub use physics2d::{
    BodyType2D, Contact2D, Joint2D, PhysicsConfig2D, PhysicsWorld2D, RigidBody2D, Shape2D, Vec2Fix,
};
#[cfg(feature = "std")]
pub use pipeline::{
    MetricEvent, MetricPipeline, MetricRegistry, MetricSnapshot, MetricType, RingBuffer,
};
pub use plane_collider::PlaneCollider;
#[cfg(feature = "std")]
pub use pressure::{PressureConfig, PressureModifier};
#[cfg(feature = "privacy-crypto")]
pub use privacy::KeyedRappor;
#[cfg(feature = "std")]
#[allow(
    deprecated,
    reason = "re-exports deprecated non-private privacy types for existing callers, who see the deprecation at their use site"
)]
pub use privacy::{
    LaplaceNoise, PrivacyBudget, PrivateAggregator, RandomizedResponse, Rappor, XorShift64,
};
pub use profiling::{PhysicsProfiler, ProfileEntry, StepStats};
pub use query::{
    batch_raycast, batch_sphere_cast, capsule_cast, overlap_aabb, overlap_aabb_bvh, overlap_sphere,
    overlap_sphere_bvh, sphere_cast, BatchRayQuery, OverlapResult, ShapeCastHit,
};
pub use raycast::{
    raycast_all_aabbs, raycast_all_spheres, raycast_any_aabbs, raycast_any_spheres, Ray, RayHit,
};
pub use rng::DeterministicRng;
pub use rope::{Rope, RopeConfig};
pub use rope_attach::{solve_rope_attachments, RopeAttachment};
#[cfg(feature = "std")]
pub use scene_io::{
    load_scene, load_scene_json, save_scene, save_scene_json, PhysicsScene, SerializedBody,
    SerializedJoint,
};
#[cfg(feature = "std")]
pub use sdf_adaptive::{AdaptiveConfig, AdaptiveSdfEvaluator};
pub use sdf_ccd::SdfCcdConfig;
pub use sdf_collider::{ClosureSdf, SdfCollider, SdfContact, SdfField};
#[cfg(feature = "std")]
pub use sdf_destruction::{DestructibleSdf, DestructionShape};
pub use sdf_force::{SdfForceField, SdfForceType};
pub use sdf_manifold::ManifoldConfig;
#[cfg(feature = "std")]
pub use sdf_manifold::SdfManifold;
pub use semantics::{
    check_peer, expected_peer_id, PeerMismatch, DET_MATH_FUNCTIONS, DET_MATH_PINS,
    PHYSICS_PEER_IDS, PHYSICS_PINS_BY_DET_MATH, PHYSICS_SEMANTICS_BY_DET_MATH,
    PHYSICS_SEMANTICS_ID, PHYSICS_SEMANTICS_PINS, PREVIOUS_PHYSICS_SEMANTICS_IDS,
};
pub use shape::{Shape, ShapeError};
#[cfg(feature = "std")]
pub use sim_field::{ScalarField3D, VectorField3D};
#[cfg(feature = "std")]
pub use sim_modifier::{ModifiedSdf, PhysicsModifier, SingleModifiedSdf};
#[cfg(feature = "std")]
pub use sketch::{CountMinSketch, DDSketch, FnvHasher, HeavyHitters, HyperLogLog, Mergeable};
pub use sleeping::{Island, IslandManager, SleepConfig, SleepData, SleepState};
pub use soft_body_cut::{cut_cloth, cut_deformable, CutPlane, CutResult};
#[cfg(feature = "std")]
pub use solver::ContactModifier;
#[cfg(feature = "std")]
pub use solver::TgsCacheStats;
pub use solver::{
    BodyAttachments, BodyType, ContactConstraint, DistanceConstraint, LawCheck, LegacyPolicy,
    PhysicsConfig, PhysicsWorld, RigidBody, SnapshotIds, SolverBackend, StageWork, WorldCcdConfig,
    WorldSnapshotError,
};
pub use spatial::SpatialGrid;
#[cfg(feature = "std")]
pub use thermal::{HeatSource, ThermalConfig, ThermalModifier};
pub use torus::Torus;
pub use trimesh::{TriMesh, Triangle};
pub use vehicle::{Vehicle, VehicleConfig};
/// The world of the JavaScript binding, nameable from Rust so that native tests
/// drive the same entries the binding exports. It exists for the JS binding and
/// its native tests: off wasm32 every path that returns an error builds a
/// `JsValue` and panics (a step that does not run normally included).
#[cfg(feature = "wasm")]
pub use wasm::WasmPhysicsWorld;
pub use wedge::Wedge;

/// Prelude module for convenient imports
pub mod prelude {
    pub use crate::animation_blend::{AnimationBlender, AnimationClip, BlendMode, SkeletonPose};
    #[cfg(feature = "std")]
    pub use crate::anomaly::{
        AnomalyCallback, AnomalyEvent, CompositeDetector, EwmaDetector, MadDetector,
        StreamingMedian, ZScoreDetector,
    };
    pub use crate::articulation::{ArticulatedBody, FeatherstoneSolver};
    pub use crate::audio_physics::{AudioConfig, AudioEvent, AudioGenerator, AudioMaterial};
    pub use crate::box_collider::OrientedBox;
    pub use crate::bvh::{BvhNode, BvhPrimitive, LinearBvh};
    pub use crate::ccd::{speculative_contact, CcdConfig};
    pub use crate::character::{CharacterConfig, CharacterController, MoveResult, PushImpulse};
    pub use crate::cloth::{Cloth, ClothConfig};
    pub use crate::cloth_fluid::{
        apply_cloth_boundary_to_fluid, apply_fluid_forces_to_cloth, ClothFluidCoupling,
    };
    pub use crate::collider::{
        Capsule, CollisionResult, ConvexHull, ScaledShape, Sphere, Support, AABB,
    };
    pub use crate::collision_mesh_gen::{
        compute_mesh_aabb, generate_collision_mesh, simplify_collision_mesh, CollisionMesh,
        CollisionMeshConfig,
    };
    #[cfg(feature = "std")]
    pub use crate::compound::{CompoundShape, ShapeRef};
    pub use crate::cone::Cone;
    pub use crate::contact_cache::{BodyPairKey, ContactCache, ContactManifold};
    pub use crate::contact_viz::{
        generate_contact_arrows, generate_friction_cones, ContactArrow, FrictionCone,
    };
    #[cfg(feature = "std")]
    pub use crate::convex_decompose::{DecomposeConfig, DecompositionResult};
    pub use crate::convex_mesh_builder::{build_convex_hull, compute_centroid};
    pub use crate::cylinder::Cylinder;
    pub use crate::debug_render::{debug_draw_world, DebugColor, DebugDrawData, DebugDrawFlags};
    pub use crate::deformable::{DeformableBody, DeformableConfig};
    pub use crate::dynamic_bvh::DynamicAabbTree;
    pub use crate::ellipsoid::Ellipsoid;
    #[cfg(feature = "std")]
    pub use crate::erosion::{ErosionConfig, ErosionModifier, ErosionType};
    pub use crate::error::PhysicsError;
    pub use crate::event::{
        ContactEvent, ContactEventType, EventCollector, JointBreakEvent, TriggerEvent,
    };
    pub use crate::filter::layers;
    pub use crate::filter::CollisionFilter;
    #[cfg(feature = "std")]
    pub use crate::flow_viz::{
        generate_flow_arrows, generate_streamlines, FlowArrow, FlowVizConfig, Streamlines,
    };
    pub use crate::fluid::{DampingRate, Fluid, FluidConfig, NegativeDampingRate, PeriodicAxis};
    #[cfg(feature = "std")]
    pub use crate::fluid_netcode::{FluidDelta, FluidSnapshot};
    pub use crate::force::{apply_force_fields, ForceField, ForceFieldInstance};
    #[cfg(feature = "std")]
    pub use crate::fracture::{Crack, FractureConfig, FractureModifier};
    #[cfg(feature = "std")]
    pub use crate::gpu_sdf::{
        batch_size, GpuDispatchConfig, GpuSdfBatch, GpuSdfInstancedBatch, GpuSdfMultiDispatch,
        GpuSdfQuery, GpuSdfResult,
    };
    pub use crate::heatmap::{
        generate_stress_heatmap, generate_temperature_heatmap, heatmap_to_rgba, Heatmap,
        HeatmapConfig, SliceAxis,
    };
    pub use crate::heightfield::HeightField;
    pub use crate::interpolation::{BodySnapshot, InterpolationState, WorldSnapshot};
    #[allow(
        deprecated,
        reason = "prelude re-exports the deprecated solve_joints_breakable for existing callers; removal is a semver-major change"
    )]
    pub use crate::joint::{
        solve_joints, solve_joints_breakable, solve_joints_breaking_on_force,
        solve_joints_with_reaction_forces,
    };
    pub use crate::joint::{
        BallJoint, ConeTwistJoint, D6Joint, D6Motion, FixedJoint, HingeJoint, Joint, JointType,
        SliderJoint, SpringJoint,
    };
    pub use crate::joint_extra::{
        solve_extra_joints, ExtraJoint, GearJoint, MouseJoint, PulleyJoint, RackAndPinionJoint,
        WeldJoint,
    };
    pub use crate::mass_properties::{
        box_mass_properties, capsule_mass_properties, convex_hull_mass_properties,
        cylinder_mass_properties, sphere_mass_properties, translate_inertia, MassProperties,
    };
    pub use crate::material::{
        CombineRule, CombinedMaterial, MaterialId, MaterialTable, PhysicsMaterial,
    };
    pub use crate::math::{simd_width, Fix128, Mat3Fix, QuatFix, Vec3Fix, SIMD_WIDTH};
    pub use crate::motor::{JointMotor, MotorMode, PdController};
    pub use crate::netcode::{
        DeterministicSimulation, FrameInput, InputApplicator, NetcodeConfig, SimulationChecksum,
        SimulationSnapshot,
    };
    pub use crate::particle::{
        LandingEvent, LandingTarget, Particle, ParticleEmitter, ParticleSystem, RunOff,
        RunOffEvents,
    };
    #[cfg(feature = "std")]
    pub use crate::phase_change::{Phase, PhaseChangeConfig, PhaseChangeModifier};
    #[cfg(feature = "std")]
    pub use crate::pipeline::{
        MetricEvent, MetricPipeline, MetricRegistry, MetricSnapshot, MetricType, RingBuffer,
    };
    pub use crate::plane_collider::PlaneCollider;
    #[cfg(feature = "std")]
    pub use crate::pressure::{PressureConfig, PressureModifier};
    #[cfg(feature = "privacy-crypto")]
    pub use crate::privacy::KeyedRappor;
    #[cfg(feature = "std")]
    #[allow(
        deprecated,
        reason = "prelude re-exports deprecated privacy types for existing callers, who see the deprecation at their use site"
    )]
    pub use crate::privacy::{
        LaplaceNoise, PrivacyBudget, PrivateAggregator, RandomizedResponse, Rappor, XorShift64,
    };
    pub use crate::profiling::{PhysicsProfiler, ProfileEntry, StepStats};
    pub use crate::query::{
        batch_raycast, batch_sphere_cast, capsule_cast, overlap_aabb, overlap_aabb_bvh,
        overlap_sphere, overlap_sphere_bvh, sphere_cast, BatchRayQuery, OverlapResult,
        ShapeCastHit,
    };
    pub use crate::raycast::{
        raycast_all_aabbs, raycast_all_spheres, raycast_any_aabbs, raycast_any_spheres, Ray, RayHit,
    };
    pub use crate::rng::DeterministicRng;
    pub use crate::rope::{Rope, RopeConfig};
    pub use crate::rope_attach::{solve_rope_attachments, RopeAttachment};
    #[cfg(feature = "std")]
    pub use crate::scene_io::{
        load_scene, load_scene_json, save_scene, save_scene_json, PhysicsScene, SerializedBody,
        SerializedJoint,
    };
    #[cfg(feature = "std")]
    pub use crate::sdf_adaptive::{AdaptiveConfig, AdaptiveSdfEvaluator};
    pub use crate::sdf_ccd::SdfCcdConfig;
    pub use crate::sdf_collider::{ClosureSdf, SdfCollider, SdfContact, SdfField};
    #[cfg(feature = "std")]
    pub use crate::sdf_destruction::{DestructibleSdf, DestructionShape};
    pub use crate::sdf_force::{SdfForceField, SdfForceType};
    pub use crate::sdf_manifold::ManifoldConfig;
    #[cfg(feature = "std")]
    pub use crate::sdf_manifold::SdfManifold;
    #[cfg(feature = "std")]
    pub use crate::sim_field::{ScalarField3D, VectorField3D};
    #[cfg(feature = "std")]
    pub use crate::sim_modifier::{ModifiedSdf, PhysicsModifier, SingleModifiedSdf};
    #[cfg(feature = "std")]
    pub use crate::sketch::{
        CountMinSketch, DDSketch, FnvHasher, HeavyHitters, HyperLogLog, Mergeable,
    };
    pub use crate::sleeping::{Island, IslandManager, SleepConfig, SleepData, SleepState};
    pub use crate::soft_body_cut::{cut_cloth, cut_deformable, CutPlane, CutResult};
    #[cfg(feature = "std")]
    pub use crate::solver::ContactModifier;
    #[cfg(feature = "std")]
    pub use crate::solver::TgsCacheStats;
    pub use crate::solver::{
        BodyType, ContactConstraint, DistanceConstraint, LawCheck, LegacyPolicy, PhysicsConfig,
        PhysicsWorld, RigidBody, SolverBackend, StageWork, WorldCcdConfig, WorldSnapshotError,
    };
    pub use crate::spatial::SpatialGrid;
    #[cfg(feature = "std")]
    pub use crate::thermal::{HeatSource, ThermalConfig, ThermalModifier};
    pub use crate::torus::Torus;
    pub use crate::trimesh::{TriMesh, Triangle};
    pub use crate::vehicle::{Vehicle, VehicleConfig};
    pub use crate::wedge::Wedge;
}

#[cfg(all(test, feature = "std"))]
mod compile_smoke_tests {
    //! Verify that core types from the prelude and key modules are accessible.
    //! These tests catch accidental breakage of public re-exports.

    use super::*;

    #[test]
    fn test_prelude_types_accessible() {
        let _ = Fix128::ZERO;
        let _ = Vec3Fix::ZERO;
        let _ = QuatFix::IDENTITY;
        let _ = Mat3Fix::IDENTITY;
        let _ = PhysicsConfig::default();
        let _ = CollisionFilter::default();
        let _ = SleepConfig::default();
    }

    #[test]
    fn test_error_type_accessible() {
        let e = PhysicsError::InvalidBodyIndex { index: 0, count: 0 };
        let _ = format!("{e}");
    }

    #[test]
    fn test_spatial_grid_accessible() {
        let mut grid = SpatialGrid::new(Fix128::ONE, 16);
        grid.insert(0, Vec3Fix::ZERO);
        grid.build();
        let mut neighbors = Vec::new();
        grid.query_neighbors_into(Vec3Fix::ZERO, &mut neighbors);
        assert!(neighbors.contains(&0));
    }

    #[test]
    fn test_wasm_ffi_mutual_exclusion() {
        // The compile_error! macros in lib.rs guarantee that `wasm` + `ffi`
        // cannot be enabled together. This test documents the invariant.
        // If this crate compiles at all, the exclusion is enforced.
        // The compile_error! macros above enforce this at compile time.
        // If this test runs, the invariant holds.
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn test_basic_simulation() {
        // Create world with default config
        let config = PhysicsConfig::default();
        let mut world = PhysicsWorld::new(config);

        // Add a falling body
        let mut body = RigidBody::new_dynamic(Vec3Fix::from_int(0, 100, 0), Fix128::ONE);
        body.restitution = Fix128::from_ratio(5, 10); // 0.5 bounce

        let body_id = world.add_body(body);

        // Add ground (static body)
        let ground = RigidBody::new_static(Vec3Fix::ZERO);
        world.add_body(ground);

        // Step simulation
        let dt = Fix128::from_ratio(1, 60);
        for _ in 0..60 {
            world.step(dt).expect("nothing in this scene is refused");
        }

        // Body should have fallen
        let pos = world.bodies[body_id].position;
        assert!(pos.y < Fix128::from_int(100), "Body should have fallen");
    }

    #[test]
    fn test_determinism() {
        // Run simulation twice with same initial conditions
        fn run_simulation() -> Vec3Fix {
            let config = PhysicsConfig::default();
            let mut world = PhysicsWorld::new(config);

            let body = RigidBody::new_dynamic(
                Vec3Fix::from_int(5, 50, 3),
                Fix128::from_ratio(3, 2), // mass = 1.5
            );
            world.add_body(body);

            let dt = Fix128::from_ratio(1, 60);
            for _ in 0..120 {
                world.step(dt).expect("nothing in this scene is refused");
            }

            world.bodies[0].position
        }

        let result1 = run_simulation();
        let result2 = run_simulation();

        // Results must be bit-exact
        assert_eq!(result1.x.hi, result2.x.hi);
        assert_eq!(result1.x.lo, result2.x.lo);
        assert_eq!(result1.y.hi, result2.y.hi);
        assert_eq!(result1.y.lo, result2.y.lo);
        assert_eq!(result1.z.hi, result2.z.hi);
        assert_eq!(result1.z.lo, result2.z.lo);
    }

    #[test]
    fn test_state_serialization() {
        let config = PhysicsConfig::default();
        let mut world = PhysicsWorld::new(config);

        // Add body and simulate
        let body = RigidBody::new_dynamic(Vec3Fix::from_int(10, 20, 30), Fix128::ONE);
        world.add_body(body);

        let dt = Fix128::from_ratio(1, 60);
        for _ in 0..30 {
            world.step(dt).expect("nothing in this scene is refused");
        }

        // Serialize state
        let state = world.serialize_state();

        // Continue simulation
        for _ in 0..30 {
            world.step(dt).expect("nothing in this scene is refused");
        }
        let pos_after = world.bodies[0].position;

        // Restore state
        world.deserialize_state(&state);

        // Continue simulation from restored state
        for _ in 0..30 {
            world.step(dt).expect("nothing in this scene is refused");
        }
        let pos_restored = world.bodies[0].position;

        // Results must be identical
        assert_eq!(pos_after.x.hi, pos_restored.x.hi);
        assert_eq!(pos_after.y.hi, pos_restored.y.hi);
        assert_eq!(pos_after.z.hi, pos_restored.z.hi);
    }

    #[test]
    fn test_distance_constraint() {
        let config = PhysicsConfig::default();
        let mut world = PhysicsWorld::new(config);

        // Two bodies connected by distance constraint
        let body_a = RigidBody::new_dynamic(Vec3Fix::from_int(0, 10, 0), Fix128::ONE);
        let body_b = RigidBody::new_dynamic(Vec3Fix::from_int(5, 10, 0), Fix128::ONE);
        let id_a = world.add_body(body_a);
        let id_b = world.add_body(body_b);

        // Target distance = 5 units
        let constraint = DistanceConstraint {
            body_a: id_a,
            body_b: id_b,
            local_anchor_a: Vec3Fix::ZERO,
            local_anchor_b: Vec3Fix::ZERO,
            target_distance: Fix128::from_int(5),
            compliance: Fix128::ZERO,
            cached_lambda: Fix128::ZERO,
        };
        world.add_distance_constraint(constraint);

        // Simulate at 120 Hz for stricter convergence
        let dt = Fix128::from_ratio(1, 120);
        for _ in 0..120 {
            world.step(dt).expect("nothing in this scene is refused");
        }

        // Distance should remain approximately 5
        let pos_a = world.bodies[id_a].position;
        let pos_b = world.bodies[id_b].position;
        let dist = (pos_b - pos_a).length();

        let target = Fix128::from_int(5);
        let error = if dist > target {
            dist - target
        } else {
            target - dist
        };

        // Allow at most 2% error (target=5, tolerance=0.1) under gravity
        let tolerance = Fix128::from_ratio(1, 10);
        assert!(
            error < tolerance,
            "Distance constraint violated: error = {error:?}, tolerance = {tolerance:?}"
        );
    }
}
