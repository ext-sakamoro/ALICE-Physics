//! WebAssembly Bindings for ALICE-Physics
//!
//! Browser-side deterministic physics via wasm-bindgen.
//!
//! # Ecosystem Position
//!
//! | Layer    | Technology        | Module      |
//! |----------|-------------------|-------------|
//! | Edge     | no_std + C FFI    | `ffi.rs`    |
//! | Desktop  | Unity/UE5 C FFI   | `ffi.rs`    |
//! | Server   | Native Rust       | `solver.rs` |
//! | Python   | PyO3 + NumPy      | `python.rs` |
//! | **Browser** | **wasm-bindgen** | **`wasm.rs`** |
//!
//! # Features
//!
//! - Full PhysicsWorld API (create, step, add/remove bodies)
//! - Batch position/velocity getters (Float64Array zero-copy)
//! - State serialization for rollback netcode
//! - Raycast queries (closest-hit, all-hits, any-hit)
//!
//! Author: Moroya Sakamoto

use wasm_bindgen::prelude::*;

use crate::binding_api;
use crate::collider::Sphere;
use crate::joint::{BallJoint, FixedJoint, HingeJoint, Joint, SliderJoint, SpringJoint};
use crate::math::{Fix128, QuatFix, Vec3Fix};
use crate::raycast::{ray_sphere, Ray};
use crate::solver::{PhysicsConfig, PhysicsWorld, RigidBody};

#[cfg(test)]
use crate::solver::BodyType;

// ============================================================================
// WasmPhysicsWorld
// ============================================================================

/// Deterministic 128-bit fixed-point physics world for browsers.
///
/// All operations are bit-exact across platforms.
/// Use Float64Array batch APIs for best performance.
#[wasm_bindgen]
pub struct WasmPhysicsWorld {
    inner: PhysicsWorld,
    /// The hands on it, from the first hold
    hands: Option<crate::holds::Holds>,
}

#[wasm_bindgen]
impl WasmPhysicsWorld {
    /// Create a new physics world with default configuration.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: PhysicsWorld::new(PhysicsConfig::default()),
            hands: None,
        }
    }

    /// Create with custom gravity and substeps.
    #[wasm_bindgen(js_name = "withConfig")]
    pub fn with_config(
        gravity_x: f64,
        gravity_y: f64,
        gravity_z: f64,
        substeps: u32,
        iterations: u32,
    ) -> Self {
        let config = PhysicsConfig {
            substeps: substeps as usize,
            iterations: iterations as usize,
            gravity: Vec3Fix::new(
                Fix128::from_f64(gravity_x),
                Fix128::from_f64(gravity_y),
                Fix128::from_f64(gravity_z),
            ),
            // the per-second rate equal to the retention 0.99 per step this
            // binding used before the rate, at its 60 steps per second
            damping_rate: -Fix128::from_ratio(99, 100).ln() * Fix128::from_int(60),
            ..Default::default()
        };
        Self {
            inner: PhysicsWorld::new(config),
            hands: None,
        }
    }

    // ========================================================================
    // Body Management
    // ========================================================================

    /// Add a dynamic body at (x, y, z) with given mass. Returns body index.
    #[wasm_bindgen(js_name = "addDynamicBody")]
    pub fn add_dynamic_body(&mut self, x: f64, y: f64, z: f64, mass: f64) -> usize {
        let body = RigidBody::new_dynamic(
            Vec3Fix::new(
                Fix128::from_f64(x),
                Fix128::from_f64(y),
                Fix128::from_f64(z),
            ),
            Fix128::from_f64(mass),
        );
        self.inner.add_body(body)
    }

    /// Add a static (immovable) body at (x, y, z). Returns body index.
    #[wasm_bindgen(js_name = "addStaticBody")]
    pub fn add_static_body(&mut self, x: f64, y: f64, z: f64) -> usize {
        let body = RigidBody::new_static(Vec3Fix::new(
            Fix128::from_f64(x),
            Fix128::from_f64(y),
            Fix128::from_f64(z),
        ));
        self.inner.add_body(body)
    }

    /// Add a kinematic body at (x, y, z). Returns body index.
    #[wasm_bindgen(js_name = "addKinematicBody")]
    pub fn add_kinematic_body(&mut self, x: f64, y: f64, z: f64) -> usize {
        let body = RigidBody::new_kinematic(Vec3Fix::new(
            Fix128::from_f64(x),
            Fix128::from_f64(y),
            Fix128::from_f64(z),
        ));
        self.inner.add_body(body)
    }

    /// Number of bodies in the world.
    #[wasm_bindgen(js_name = "bodyCount")]
    pub fn body_count(&self) -> usize {
        self.inner.bodies.len()
    }

    // ========================================================================
    // Simulation
    // ========================================================================

    /// Step the simulation by dt seconds. A step that does not run normally
    /// throws an `Error` named `"StepError"`, whose message says what was
    /// refused and whether the world was written. In a world with a water film,
    /// a smoke box, a car, a soft block or a drag medium it never is: the step is taken back,
    /// `snapshotWorld` gives the bytes it gave before, and the next `step` starts from there. A
    /// step too long for a wave field, a soft block or the drag of a medium is refused before it
    /// begins.
    pub fn step(&mut self, dt: f64) -> Result<(), JsValue> {
        binding_api::step_world(&mut self.inner, Fix128::from_f64(dt)).map_err(|e| step_error(&e))
    }

    /// Step the simulation N times with fixed dt (batch stepping). Throws as
    /// `step`, for the first step that did not run normally; the steps after
    /// it do not run.
    #[wasm_bindgen(js_name = "stepN")]
    pub fn step_n(&mut self, dt: f64, steps: u32) -> Result<(), JsValue> {
        let dt = Fix128::from_f64(dt);
        for _ in 0..steps {
            binding_api::step_world(&mut self.inner, dt).map_err(|e| step_error(&e))?;
        }
        Ok(())
    }

    // ========================================================================
    // Batch Getters (Float64Array for JS interop)
    // ========================================================================

    /// Get all body positions as flat Float64Array [x,y,z, x,y,z, ...].
    ///
    /// Returns a `Float64Array` of length `bodyCount * 3`.
    #[wasm_bindgen(js_name = "getPositions")]
    pub fn get_positions(&self) -> Vec<f64> {
        let n = self.inner.bodies.len();
        let mut data = Vec::with_capacity(n * 3);
        for body in &self.inner.bodies {
            data.push(body.position.x.to_f64());
            data.push(body.position.y.to_f64());
            data.push(body.position.z.to_f64());
        }
        data
    }

    /// Get all body velocities as flat Float64Array [vx,vy,vz, ...].
    #[wasm_bindgen(js_name = "getVelocities")]
    pub fn get_velocities(&self) -> Vec<f64> {
        let n = self.inner.bodies.len();
        let mut data = Vec::with_capacity(n * 3);
        for body in &self.inner.bodies {
            data.push(body.velocity.x.to_f64());
            data.push(body.velocity.y.to_f64());
            data.push(body.velocity.z.to_f64());
        }
        data
    }

    /// Get all body rotations as flat Float64Array [qx,qy,qz,qw, ...].
    #[wasm_bindgen(js_name = "getRotations")]
    pub fn get_rotations(&self) -> Vec<f64> {
        let n = self.inner.bodies.len();
        let mut data = Vec::with_capacity(n * 4);
        for body in &self.inner.bodies {
            data.push(body.rotation.x.to_f64());
            data.push(body.rotation.y.to_f64());
            data.push(body.rotation.z.to_f64());
            data.push(body.rotation.w.to_f64());
        }
        data
    }

    /// Get full state as flat Float64Array [px,py,pz, vx,vy,vz, qx,qy,qz,qw, ...].
    ///
    /// 10 values per body.
    #[wasm_bindgen(js_name = "getStates")]
    pub fn get_states(&self) -> Vec<f64> {
        let n = self.inner.bodies.len();
        let mut data = Vec::with_capacity(n * 10);
        for body in &self.inner.bodies {
            data.push(body.position.x.to_f64());
            data.push(body.position.y.to_f64());
            data.push(body.position.z.to_f64());
            data.push(body.velocity.x.to_f64());
            data.push(body.velocity.y.to_f64());
            data.push(body.velocity.z.to_f64());
            data.push(body.rotation.x.to_f64());
            data.push(body.rotation.y.to_f64());
            data.push(body.rotation.z.to_f64());
            data.push(body.rotation.w.to_f64());
        }
        data
    }

    /// Get body type for a body (0=Dynamic, 1=Static, 2=Kinematic).
    #[wasm_bindgen(js_name = "getBodyType")]
    pub fn get_body_type(&self, body_id: usize) -> u8 {
        self.inner
            .bodies
            .get(body_id)
            .map_or(255, |b| b.body_type as u8)
    }

    // ========================================================================
    // Per-Body Setters
    // ========================================================================

    /// Set a body's position.
    #[wasm_bindgen(js_name = "setPosition")]
    pub fn set_position(&mut self, body_id: usize, x: f64, y: f64, z: f64) {
        if let Some(body) = self.inner.bodies.get_mut(body_id) {
            body.position = Vec3Fix::new(
                Fix128::from_f64(x),
                Fix128::from_f64(y),
                Fix128::from_f64(z),
            );
        }
    }

    /// Set a body's velocity.
    #[wasm_bindgen(js_name = "setVelocity")]
    pub fn set_velocity(&mut self, body_id: usize, vx: f64, vy: f64, vz: f64) {
        if let Some(body) = self.inner.bodies.get_mut(body_id) {
            body.velocity = Vec3Fix::new(
                Fix128::from_f64(vx),
                Fix128::from_f64(vy),
                Fix128::from_f64(vz),
            );
        }
    }

    /// Set a body's orientation to the quaternion `(qx, qy, qz, qw)`
    /// (normalised in `Fix128`). `false` for an unknown body, a non-finite
    /// component or the zero quaternion.
    #[wasm_bindgen(js_name = "setRotation")]
    pub fn set_rotation(&mut self, body_id: usize, qx: f64, qy: f64, qz: f64, qw: f64) -> bool {
        binding_api::set_rotation(&mut self.inner, body_id, qx, qy, qz, qw)
    }

    /// Set a body's angular velocity (world frame, radians per second).
    /// `false` for an unknown body or a non-finite component.
    #[wasm_bindgen(js_name = "setAngularVelocity")]
    pub fn set_angular_velocity(&mut self, body_id: usize, wx: f64, wy: f64, wz: f64) -> bool {
        binding_api::set_angular_velocity(&mut self.inner, body_id, wx, wy, wz)
    }

    /// Apply impulse at center of mass.
    #[wasm_bindgen(js_name = "applyImpulse")]
    pub fn apply_impulse(&mut self, body_id: usize, ix: f64, iy: f64, iz: f64) {
        if let Some(body) = self.inner.bodies.get_mut(body_id) {
            body.apply_impulse(Vec3Fix::new(
                Fix128::from_f64(ix),
                Fix128::from_f64(iy),
                Fix128::from_f64(iz),
            ));
        }
    }

    /// Set a body's restitution (bounciness, 0.0-1.0).
    #[wasm_bindgen(js_name = "setRestitution")]
    pub fn set_restitution(&mut self, body_id: usize, restitution: f64) {
        if let Some(body) = self.inner.bodies.get_mut(body_id) {
            body.restitution = Fix128::from_f64(restitution);
        }
    }

    /// Set a body's friction coefficient.
    #[wasm_bindgen(js_name = "setFriction")]
    pub fn set_friction(&mut self, body_id: usize, friction: f64) {
        if let Some(body) = self.inner.bodies.get_mut(body_id) {
            body.friction = Fix128::from_f64(friction);
        }
    }

    /// Set a body's gravity scale.
    #[wasm_bindgen(js_name = "setGravityScale")]
    pub fn set_gravity_scale(&mut self, body_id: usize, scale: f64) {
        if let Some(body) = self.inner.bodies.get_mut(body_id) {
            body.gravity_scale = Fix128::from_f64(scale);
        }
    }

    /// Set kinematic target position and rotation.
    #[wasm_bindgen(js_name = "setKinematicTarget")]
    pub fn set_kinematic_target(
        &mut self,
        body_id: usize,
        x: f64,
        y: f64,
        z: f64,
        qx: f64,
        qy: f64,
        qz: f64,
        qw: f64,
    ) {
        if let Some(body) = self.inner.bodies.get_mut(body_id) {
            body.set_kinematic_target(
                Vec3Fix::new(
                    Fix128::from_f64(x),
                    Fix128::from_f64(y),
                    Fix128::from_f64(z),
                ),
                QuatFix {
                    x: Fix128::from_f64(qx),
                    y: Fix128::from_f64(qy),
                    z: Fix128::from_f64(qz),
                    w: Fix128::from_f64(qw),
                },
            );
        }
    }

    // ========================================================================
    // Batch Setters
    // ========================================================================

    /// Set velocities for all bodies from flat array [vx,vy,vz, ...].
    #[wasm_bindgen(js_name = "setVelocitiesBatch")]
    pub fn set_velocities_batch(&mut self, data: &[f64]) {
        let n = self.inner.bodies.len();
        if data.len() < n * 3 {
            return;
        }
        for (i, body) in self.inner.bodies.iter_mut().enumerate() {
            body.velocity = Vec3Fix::new(
                Fix128::from_f64(data[i * 3]),
                Fix128::from_f64(data[i * 3 + 1]),
                Fix128::from_f64(data[i * 3 + 2]),
            );
        }
    }

    /// Apply impulses in batch. Data is flat [body_id, ix, iy, iz, ...].
    #[wasm_bindgen(js_name = "applyImpulsesBatch")]
    pub fn apply_impulses_batch(&mut self, data: &[f64]) {
        let n_bodies = self.inner.bodies.len();
        for chunk in data.chunks_exact(4) {
            let body_id = chunk[0] as usize;
            if body_id >= n_bodies {
                continue;
            }
            let impulse = Vec3Fix::new(
                Fix128::from_f64(chunk[1]),
                Fix128::from_f64(chunk[2]),
                Fix128::from_f64(chunk[3]),
            );
            self.inner.bodies[body_id].apply_impulse(impulse);
        }
    }

    // ========================================================================
    // World Config
    // ========================================================================

    /// Set world gravity.
    #[wasm_bindgen(js_name = "setGravity")]
    pub fn set_gravity(&mut self, x: f64, y: f64, z: f64) {
        self.inner.config.gravity = Vec3Fix::new(
            Fix128::from_f64(x),
            Fix128::from_f64(y),
            Fix128::from_f64(z),
        );
    }

    /// Set number of substeps per frame. Throws an `Error` named `WorkRefusal`, and changes
    /// nothing, when the attractions, the water films, the sprays, the cars, the wave fields, the
    /// soft blocks, the drag media, the gas tubes, the boxes of atoms, the melting boxes, the
    /// strips of two metals, the lands with rivers and the split blocks of the world (`addNBody`,
    /// `addWaterFilm`, `addWaterSpray`, `addVehicle`, `addWaveField`, `addSoftBlock`,
    /// `addDragMedium`, `addGasTube`, `addAtomBox`, `addMeltingBox`, `addBimetalStrip`,
    /// `addRiverLand`, `addSplitBlock`) would then take more work in a step than one world may
    /// have, or when there are any and the world has a fault recorded; a world without one takes
    /// any number. Throws an `Error` named `drag`, and
    /// changes nothing, when so few substeps would let the drag of a medium overshoot in a frame of
    /// 1/60 s. With a split block more than 8 substeps throw an `Error` named `substeps`, and change
    /// nothing: the block's work is measured up to 8.
    #[wasm_bindgen(js_name = "setSubsteps")]
    pub fn try_set_substeps(&mut self, substeps: u32) -> Result<(), JsValue> {
        if binding_api::set_substeps(&mut self.inner, substeps as usize) {
            return Ok(());
        }
        let most = binding_api::RESIDENT_MAX_WORK;
        let mut name = "WorkRefusal";
        let message = match binding_api::residents_work(&mut self.inner, substeps as usize) {
            _ if binding_api::split_past_measured(&self.inner, substeps as usize) => {
                name = "substeps";
                binding_api::SplitAddError::Substeps.to_string()
            }
            Some(work) if work <= most => {
                name = "drag";
                let why = binding_api::frame_overshoot(&self.inner, substeps as usize);
                let why = why.map_or_else(String::new, |why| why.to_string());
                format!("{substeps} substeps are too few for the drag media of this world: {why}")
            }
            Some(work) => format!(
                "{substeps} substeps take {work} units of work for the residents of this world, at most {most} are allowed"
            ),
            None => format!(
                "the work of {substeps} substeps can't be counted: the world has a fault recorded, or it is far over {most}"
            ),
        };
        let err = js_sys::Error::new(&message);
        err.set_name(name);
        Err(err.into())
    }

    // ========================================================================
    // State Serialization (Rollback Netcode)
    // ========================================================================

    /// Serialize world state to bytes (for rollback/save).
    #[wasm_bindgen(js_name = "serializeState")]
    pub fn serialize_state(&self) -> Vec<u8> {
        self.inner.serialize_state()
    }

    /// Restore world state from bytes.
    #[wasm_bindgen(js_name = "deserializeState")]
    pub fn deserialize_state(&mut self, data: &[u8]) -> bool {
        self.inner.deserialize_state(data)
    }

    /// The whole world as bytes ([`PhysicsWorld::snapshot_world`]): bodies,
    /// joints, constraints, static colliders, materials and the rest, under the
    /// header's semantics and law identifiers. `serializeState` keeps body
    /// motion only; this is the one to rewind a scene with joints.
    #[wasm_bindgen(js_name = "snapshotWorld")]
    pub fn snapshot_world(&self) -> Vec<u8> {
        self.inner.snapshot_world()
    }

    /// Restore the whole world from [`Self::snapshot_world`]'s bytes. A refused
    /// blob throws an `Error` whose `name` is the [`WorldSnapshotError`] variant
    /// (`"SemanticsMismatch"` for a blob another build wrote, `"ChecksumMismatch"`,
    /// `"Truncated"`, ...) and leaves the world unchanged.
    ///
    /// [`WorldSnapshotError`]: crate::solver::WorldSnapshotError
    #[wasm_bindgen(js_name = "restoreWorld")]
    pub fn restore_world(&mut self, data: &[u8]) -> Result<(), JsValue> {
        self.inner.restore_world(data).map_err(|e| {
            let err = js_sys::Error::new(&e.to_string());
            err.set_name(e.kind());
            err.into()
        })
    }

    /// A blow from a point ([`PhysicsWorld::apply_radial_impulse`]), a negative strength pulling in. How many bodies
    /// it reached, `undefined` for a value that cannot be used.
    #[wasm_bindgen(js_name = "applyRadialImpulse")]
    pub fn apply_radial_impulse(
        &mut self,
        x: f64,
        y: f64,
        z: f64,
        radius: f64,
        strength: f64,
    ) -> Option<u32> {
        let center = binding_api::vec3(x, y, z)?;
        binding_api::radial_impulse(&mut self.inner, center, radius, strength).map(|n| n as u32)
    }

    fn hands(&mut self) -> crate::holds::Holds {
        if let Some(h) = self.hands {
            return h;
        }
        let h = crate::holds::Holds::new(&mut self.inner);
        self.hands = Some(h);
        h
    }

    /// Hold a body at a place, reaching it at `omega` radians per second ([`crate::holds::Holds::hold`]). The first
    /// hold adds one static body to the world. `false` when it cannot be held.
    #[wasm_bindgen(js_name = "holdBody")]
    pub fn hold_body(&mut self, body: u32, x: f64, y: f64, z: f64, omega: f64) -> bool {
        let (Some(target), Some(omega)) =
            (binding_api::vec3(x, y, z), binding_api::positive(omega))
        else {
            return false;
        };
        let hands = self.hands();
        hands
            .hold(&mut self.inner, body as usize, target, omega)
            .is_ok()
    }

    /// Move the place a held body is going to. `false` when it is not held.
    #[wasm_bindgen(js_name = "moveHold")]
    pub fn move_hold(&mut self, body: u32, x: f64, y: f64, z: f64) -> bool {
        let Some(target) = binding_api::vec3(x, y, z) else {
            return false;
        };
        let hands = self.hands();
        hands
            .move_to(&mut self.inner, body as usize, target)
            .is_ok()
    }

    /// Let go of a body: it keeps its velocity and its weight. `false` when it is not held.
    #[wasm_bindgen(js_name = "releaseHold")]
    pub fn release_hold(&mut self, body: u32) -> bool {
        let hands = self.hands();
        hands.release(&mut self.inner, body as usize).is_ok()
    }

    /// Hold each body at the place at its position in `places` (x, y, z each): all, or `false` and none.
    #[wasm_bindgen(js_name = "formBodies")]
    pub fn form_bodies(&mut self, bodies: &[u32], places: &[f64], omega: f64) -> bool {
        let Some(omega) = binding_api::positive(omega) else {
            return false;
        };
        if places.len() != bodies.len() * 3 {
            return false;
        }
        let mut targets = Vec::with_capacity(bodies.len());
        for p in places.chunks_exact(3) {
            let Some(t) = binding_api::vec3(p[0], p[1], p[2]) else {
                return false;
            };
            targets.push(t);
        }
        let list: Vec<usize> = bodies.iter().map(|b| *b as usize).collect();
        let hands = self.hands();
        hands.form(&mut self.inner, &list, &targets, omega).is_ok()
    }

    /// Let go of everything held. How many.
    #[wasm_bindgen(js_name = "releaseHolds")]
    pub fn release_holds(&mut self) -> u32 {
        let hands = self.hands();
        hands.release_all(&mut self.inner) as u32
    }

    /// SHA-256 of the world snapshot ([`PhysicsWorld::state_digest`], 32 bytes):
    /// equal for two worlds exactly when their state and rules are equal.
    #[wasm_bindgen(js_name = "stateDigest")]
    pub fn state_digest(&self) -> Vec<u8> {
        self.inner.state_digest().to_vec()
    }

    /// The world's law identifier under this build's semantics
    /// ([`PhysicsWorld::law_id`] with [`crate::PHYSICS_SEMANTICS_ID`], 32 bytes).
    #[wasm_bindgen(js_name = "lawId")]
    pub fn law_id(&self) -> Vec<u8> {
        self.inner.law_id(&crate::PHYSICS_SEMANTICS_ID).to_vec()
    }

    // ========================================================================
    // Raycast
    // ========================================================================

    /// Cast a ray from (ox,oy,oz) in direction (dx,dy,dz).
    ///
    // LIMITATION(COV-ENGINE-070): Tests against all bodies as spheres of `body_radius`.
    /// Tests against all bodies as spheres of `body_radius`.
    /// Returns `[t, hit_x, hit_y, hit_z, normal_x, normal_y, normal_z, body_index]`
    /// or empty array if no hit.
    #[wasm_bindgen(js_name = "raycast")]
    pub fn raycast(
        &self,
        ox: f64,
        oy: f64,
        oz: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        max_distance: f64,
        body_radius: f64,
    ) -> Vec<f64> {
        let origin = Vec3Fix::new(
            Fix128::from_f64(ox),
            Fix128::from_f64(oy),
            Fix128::from_f64(oz),
        );
        let direction = Vec3Fix::new(
            Fix128::from_f64(dx),
            Fix128::from_f64(dy),
            Fix128::from_f64(dz),
        );
        let dir_len = direction.length();
        if dir_len.is_zero() {
            return Vec::new();
        }
        let dir_norm = direction / dir_len;
        let ray = Ray::new(origin, dir_norm);
        let max_t = Fix128::from_f64(max_distance);
        let br = Fix128::from_f64(body_radius);

        let mut best_t = max_t;
        let mut result = Vec::new();

        for (i, body) in self.inner.bodies.iter().enumerate() {
            let expanded = Sphere::new(body.position, br);
            if let Some(hit) = ray_sphere(&ray, &expanded, best_t) {
                best_t = hit.t;
                result = vec![
                    hit.t.to_f64(),
                    hit.point.x.to_f64(),
                    hit.point.y.to_f64(),
                    hit.point.z.to_f64(),
                    hit.normal.x.to_f64(),
                    hit.normal.y.to_f64(),
                    hit.normal.z.to_f64(),
                    i as f64,
                ];
            }
        }

        result
    }

    // ------------------------------------------------------------------
    // World queries against the collided geometry (bodies, their shapes,
    // static colliders, SDF colliders) and body observation. Vectors are
    // `[x, y, z]`; `excludeBody` (or `undefined`) is a body the query
    // ignores. A hit is `[t, px, py, pz, nx, ny, nz, kind, index, body]`
    // (kind 0 body, 1 static collider, 2 SDF collider; body -1 for none),
    // every value the Rust result through `Fix128::to_f64`. No hit (also a
    // zero direction, `maxT <= 0` or a negative radius, as the Rust API) and
    // a refused argument (non-finite, not 3 values, `excludeBody` not a body)
    // give an empty array. A query the world refuses for a walled SDF
    // collider (`WalledQueryRefusal`) throws an `Error` with its text.
    // ------------------------------------------------------------------

    /// The nearest hit of a ray with the world's geometry
    /// (`PhysicsWorld::cast_ray`).
    #[wasm_bindgen(js_name = "castRay")]
    pub fn cast_ray(
        &self,
        origin: &[f64],
        direction: &[f64],
        max_t: f64,
        exclude_body: Option<u32>,
    ) -> Result<Vec<f64>, JsValue> {
        let w = &self.inner;
        let (Some(o), Some(d), Some(m), Some(f)) = (
            binding_api::vec3_slice(origin),
            binding_api::vec3_slice(direction),
            binding_api::finite(max_t),
            binding_api::query_filter(w, exclude_body.map(|b| b as usize)),
        ) else {
            return Ok(Vec::new());
        };
        Ok(hit_array(
            binding_api::cast_ray(w, o, d, m, &f).map_err(walled_error)?,
        ))
    }

    /// The nearest collider a sphere of `radius` touches when its centre
    /// moves along `direction` for at most `max_t`
    /// (`PhysicsWorld::cast_sphere`).
    #[wasm_bindgen(js_name = "castSphere")]
    pub fn cast_sphere(
        &self,
        center: &[f64],
        radius: f64,
        direction: &[f64],
        max_t: f64,
        exclude_body: Option<u32>,
    ) -> Result<Vec<f64>, JsValue> {
        let w = &self.inner;
        let (Some(c), Some(r), Some(d), Some(m), Some(f)) = (
            binding_api::vec3_slice(center),
            binding_api::finite(radius),
            binding_api::vec3_slice(direction),
            binding_api::finite(max_t),
            binding_api::query_filter(w, exclude_body.map(|b| b as usize)),
        ) else {
            return Ok(Vec::new());
        };
        Ok(hit_array(
            binding_api::cast_sphere(w, c, r, d, m, &f).map_err(walled_error)?,
        ))
    }

    /// The nearest collider a capsule (segment `a`-`b` grown by `radius`)
    /// touches when it moves along `direction` for at most `max_t`
    /// (`PhysicsWorld::cast_capsule`).
    #[wasm_bindgen(js_name = "castCapsule")]
    pub fn cast_capsule(
        &self,
        a: &[f64],
        b: &[f64],
        radius: f64,
        direction: &[f64],
        max_t: f64,
        exclude_body: Option<u32>,
    ) -> Result<Vec<f64>, JsValue> {
        let w = &self.inner;
        let (Some(a), Some(b), Some(r), Some(d), Some(m), Some(f)) = (
            binding_api::vec3_slice(a),
            binding_api::vec3_slice(b),
            binding_api::finite(radius),
            binding_api::vec3_slice(direction),
            binding_api::finite(max_t),
            binding_api::query_filter(w, exclude_body.map(|b| b as usize)),
        ) else {
            return Ok(Vec::new());
        };
        Ok(hit_array(
            binding_api::cast_capsule(w, a, b, r, d, m, &f).map_err(walled_error)?,
        ))
    }

    /// Every collider a sphere of `radius` about `center` overlaps
    /// (`PhysicsWorld::overlap_sphere`), as flat `[kind, index, ...]` sorted
    /// by kind then index.
    #[wasm_bindgen(js_name = "overlapSphere")]
    pub fn overlap_sphere(
        &self,
        center: &[f64],
        radius: f64,
        exclude_body: Option<u32>,
    ) -> Result<Vec<f64>, JsValue> {
        let w = &self.inner;
        let (Some(c), Some(r), Some(f)) = (
            binding_api::vec3_slice(center),
            binding_api::finite(radius),
            binding_api::query_filter(w, exclude_body.map(|b| b as usize)),
        ) else {
            return Ok(Vec::new());
        };
        Ok(binding_api::overlap_sphere(w, c, r, &f)
            .map_err(walled_error)?
            .into_iter()
            .flat_map(|(kind, index)| [f64::from(kind), index as f64])
            .collect())
    }

    /// Observe one body (`PhysicsWorld::observe_body`):
    /// `[px, py, pz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz, sleeping,
    /// inContact]` (flags 0 / 1), or an empty array for an unknown body.
    #[wasm_bindgen(js_name = "observeBody")]
    pub fn observe_body(&self, body_id: usize) -> Vec<f64> {
        let Some(o) = binding_api::observe_body(&self.inner, body_id) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(15);
        out.extend_from_slice(&o.position);
        out.extend_from_slice(&o.velocity);
        out.extend_from_slice(&o.rotation);
        out.extend_from_slice(&o.angular_velocity);
        out.push(f64::from(u8::from(o.sleeping)));
        out.push(f64::from(u8::from(o.in_contact)));
        out
    }

    /// The contacts of the last step, 10 numbers each: `[bodyA, bodyB, kind, speed, px,
    /// py, pz, nx, ny, nz]`. `kind` is 0 begin, 1 persist, 2 end, 3 a static collider, for
    /// which `bodyB` is `-(collider index) - 1`. `speed` is the speed of approach in m/s.
    #[wasm_bindgen(js_name = "getContactEvents")]
    pub fn get_contact_events(&self) -> Vec<f64> {
        binding_api::contact_events(&self.inner)
    }

    // ------------------------------------------------------------------
    // Collision radius, shapes, static colliders, joints. Indices come back
    // as `number`, or `undefined` when an argument is refused (see
    // `binding_api` for the checks); setters return `false` instead.
    // ------------------------------------------------------------------

    /// Set a body's collision sphere radius (finite and positive).
    #[wasm_bindgen(js_name = "setCollisionRadius")]
    pub fn set_collision_radius(&mut self, body_id: usize, radius: f64) -> bool {
        binding_api::set_collision_radius(&mut self.inner, body_id, radius)
    }

    /// Lock world axes of a body: `bits` 1, 2, 4 lock the x, y, z position and 8, 16, 32 the
    /// x, y, z rotation (0 unlocks). A planar game locks z and the x and y rotations (52).
    /// `false` for an unknown body or a bit above 32.
    #[wasm_bindgen(js_name = "setBodyAxisLock")]
    pub fn set_body_axis_lock(&mut self, body_id: usize, bits: u32) -> bool {
        binding_api::set_body_axis_lock(&mut self.inner, body_id, bits)
    }

    /// The axis-lock bits of a body (see `setBodyAxisLock`), `undefined` for an unknown body.
    #[wasm_bindgen(js_name = "bodyAxisLock")]
    pub fn body_axis_lock(&self, body_id: usize) -> Option<u32> {
        binding_api::body_axis_lock(&self.inner, body_id)
    }

    /// Register a contact material with `friction` and `restitution` (finite, not negative) and
    /// return its id (`undefined` for a bad value). A body given the id with `setBodyMaterial`
    /// meets others with these values instead of its own.
    #[wasm_bindgen(js_name = "registerMaterial")]
    pub fn register_material(&mut self, friction: f64, restitution: f64) -> Option<u32> {
        binding_api::register_material(&mut self.inner, friction, restitution)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Set a body's material id (0 to 65535); `false` for an unknown body or an id out of range.
    /// Magnets (`addMagnet`) pull only the bodies of the material they name.
    #[wasm_bindgen(js_name = "setBodyMaterial")]
    pub fn set_body_material(&mut self, body_id: usize, material: u32) -> bool {
        binding_api::set_body_material(&mut self.inner, body_id, material)
    }

    /// Add a permanent magnet: an ideal dipole at (x, y, z) with moment (mx, my, mz) in A·m² and
    /// its own `radius`, pulling the bodies of `material`, a soft ferromagnet of effective
    /// susceptibility `chi_eff`, saturation magnetisation `saturation` (A/m) and `density`
    /// (kg/m³). Returns the field index, or `undefined` for a bad value or a material another
    /// magnet names with different properties.
    #[wasm_bindgen(js_name = "addMagnet")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; position, moment, radius and the material's properties are flat numbers"
    )]
    pub fn add_magnet(
        &mut self,
        x: f64,
        y: f64,
        z: f64,
        mx: f64,
        my: f64,
        mz: f64,
        radius: f64,
        material: u32,
        chi_eff: f64,
        saturation: f64,
        density: f64,
    ) -> Option<u32> {
        let m = binding_api::MagnetMaterial {
            material,
            chi_eff,
            saturation,
            density,
        };
        binding_api::add_magnet(
            &mut self.inner,
            binding_api::vec3(x, y, z)?,
            binding_api::vec3(mx, my, mz)?,
            radius,
            &m,
        )
        .and_then(|i| u32::try_from(i).ok())
    }

    /// The pull (N) the magnets naming `material` would exert on a body of that material with
    /// collision radius `body_radius` (m) and mass `mass` (kg) centred at (x, y, z), as
    /// `[fx, fy, fz]`: the same law a step applies, for drawing a magnet's reach. `undefined` for
    /// a bad value or a material no magnet names.
    #[wasm_bindgen(js_name = "magnetForceAt")]
    pub fn magnet_force_at(
        &self,
        material: u32,
        x: f64,
        y: f64,
        z: f64,
        body_radius: f64,
        mass: f64,
    ) -> Option<Vec<f64>> {
        let f = binding_api::magnet_force_at(
            &self.inner,
            material,
            binding_api::vec3(x, y, z)?,
            body_radius,
            mass,
        )?;
        Some(vec![f.x.to_f64(), f.y.to_f64(), f.z.to_f64()])
    }

    /// Add a wind zone: inside the box (`min_*` to `max_*`) a body feels the drag of a wind along
    /// `dir_*` (normalised) of `base_speed` plus `gust_amplitude`·sin(2π·`gust_hz`·t) m/s, with
    /// `air_density` (kg/m³), `drag_coefficient` and reference `area` (m²). The zone is part of the
    /// world: `snapshotWorld` keeps its clock, and `restoreWorld` needs the same zones added in the
    /// same order. Returns its index, or `undefined` for a bad value.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addWindZone")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; the box, the direction and the wind's values are flat numbers"
    )]
    pub fn add_wind_zone(
        &mut self,
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
        dir_x: f64,
        dir_y: f64,
        dir_z: f64,
        base_speed: f64,
        gust_amplitude: f64,
        gust_hz: f64,
        air_density: f64,
        drag_coefficient: f64,
        area: f64,
    ) -> Option<u32> {
        let args = binding_api::WindZoneArgs {
            min: binding_api::vec3(min_x, min_y, min_z)?,
            max: binding_api::vec3(max_x, max_y, max_z)?,
            direction: binding_api::vec3(dir_x, dir_y, dir_z)?,
            base_speed,
            gust_amplitude,
            gust_hz,
            air_density,
            drag_coefficient,
            area,
        };
        binding_api::add_wind_zone(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// Add a box of fluid (`min_*` to `max_*`, surface at `max_y`): a body touching it feels the
    /// lift of the volume it displaces, from its collision radius, `density` (kg/m³) and `gravity`
    /// (m/s², upward lift), and the drag `drag_linear`·v + `drag_quadratic`·v·|v|. The zone is part
    /// of the world: `snapshotWorld` keeps it, and `restoreWorld` needs the same zones added in the
    /// same order. Returns its index, or `undefined` for a bad value.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addBuoyancyZone")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; the box and the fluid's values are flat numbers"
    )]
    pub fn add_buoyancy_zone(
        &mut self,
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
        density: f64,
        gravity: f64,
        drag_linear: f64,
        drag_quadratic: f64,
    ) -> Option<u32> {
        let args = binding_api::BuoyancyZoneArgs {
            min: binding_api::vec3(min_x, min_y, min_z)?,
            max: binding_api::vec3(max_x, max_y, max_z)?,
            density,
            gravity,
            drag_linear,
            drag_quadratic,
        };
        binding_api::add_buoyancy_zone(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// Add a rope from `start` to `end` (`[x, y, z]`) of `segments` segments and total `mass`,
    /// falling under the world's gravity, keeping `damping` of its velocity per frame (1 keeps it
    /// all). `start_body` and `end_body` tie an end to a body at `start_local` / `end_local` in the
    /// body's frame: the rope then pulls that body and is pulled by it. The rope is part of the
    /// world: `snapshotWorld` keeps it, and `restoreWorld` needs the same ropes added in the same
    /// order. Returns its index, or `undefined` for a bad value.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addRope")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; the ends and their ties are what a rope is"
    )]
    pub fn add_rope(
        &mut self,
        start: &[f64],
        end: &[f64],
        segments: u32,
        mass: f64,
        damping: f64,
        start_body: Option<u32>,
        start_local: &[f64],
        end_body: Option<u32>,
        end_local: &[f64],
    ) -> Option<u32> {
        let tie = |body: Option<u32>, local: &[f64]| match body {
            None => Some(None),
            Some(b) => Some(Some(binding_api::RopeTie {
                body: b as usize,
                local: binding_api::vec3_slice(local)?,
            })),
        };
        let args = binding_api::RopeArgs {
            start: binding_api::vec3_slice(start)?,
            end: binding_api::vec3_slice(end)?,
            segments,
            mass,
            damping,
            start_tie: tie(start_body, start_local)?,
            end_tie: tie(end_body, end_local)?,
        };
        binding_api::add_rope(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// The particles of the rope at participant `index` as `[x, y, z, ...]`, or `undefined` when
    /// that participant is not a rope.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "ropePositions")]
    pub fn rope_positions(&self, index: u32) -> Option<Vec<f64>> {
        let particles = binding_api::rope_particles(&self.inner, index as usize)?;
        Some(
            particles
                .iter()
                .flat_map(|(p, _)| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
                .collect(),
        )
    }

    /// Add a block of water filling `[min, max]` (`[x, y, z]` each) on a lattice of
    /// `spacing` metres, held by an open-topped tank around `[tank_min, tank_max]`: the
    /// water sees its tank and the bodies coupled with `coupleWaterBody`, not the
    /// world's static colliders. It falls under the world's gravity, at 1000 kg/m³. The
    /// water is part of the world: `stateDigest` and `snapshotWorld` keep it, and
    /// `restoreWorld` needs the same water added and coupled in the same order. Returns
    /// its participant index, or `undefined` for a bad value (a spacing that is not
    /// positive, a block not inside the tank, an empty block, or more than 16384
    /// particles). Not real time: with the default 8 substeps a step of 1/60 s took
    /// 475 ms at 256 particles and 36 s at 16384 in a native release build (wasm is
    /// slower); keep blocks small.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addWaterBlock")]
    pub fn add_water_block(
        &mut self,
        min: &[f64],
        max: &[f64],
        spacing: f64,
        tank_min: &[f64],
        tank_max: &[f64],
    ) -> Option<u32> {
        let args = binding_api::WaterBlockArgs {
            min: binding_api::vec3_slice(min)?,
            max: binding_api::vec3_slice(max)?,
            spacing,
            tank_min: binding_api::vec3_slice(tank_min)?,
            tank_max: binding_api::vec3_slice(tank_max)?,
        };
        binding_api::add_water_block(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// Couple body `body` to the water at participant `water` with the shape `kind` in
    /// the body frame (0 sphere of radius `a`; 1 box of half extents `a b c`; 2 capsule
    /// of radius `a` and half length `b` on the body's y axis): the water pushes the body
    /// and is pushed by it. `false` when the body or the water does not exist, the shape
    /// is bad, the body is already coupled, or the world has a fault; nothing changes then.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "coupleWaterBody")]
    pub fn couple_water_body(
        &mut self,
        water: u32,
        body: usize,
        kind: u32,
        a: f64,
        b: f64,
        c: f64,
    ) -> bool {
        binding_api::WaterSolid::new(kind, a, b, c).is_some_and(|s| {
            binding_api::couple_water_body(&mut self.inner, water as usize, body, s).is_ok()
        })
    }

    /// Stop coupling body `body` to the water at participant `water`. `false` when it was
    /// not coupled or does not exist, or while the world has a fault recorded (the water
    /// is not reached until the fault is cleared); nothing changes then.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "decoupleWaterBody")]
    pub fn decouple_water_body(&mut self, water: u32, body: usize) -> bool {
        binding_api::decouple_water_body(&mut self.inner, water as usize, body).is_ok()
    }

    /// The particles of the water at participant `index` as `[x, y, z, ...]` (one copy
    /// per call, meant once per frame), or `undefined` when that participant is not
    /// water.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "fluidPositions")]
    pub fn fluid_positions(&self, index: u32) -> Option<Vec<f64>> {
        let particles = binding_api::fluid_particles(&self.inner, index as usize)?;
        Some(
            particles
                .iter()
                .flat_map(|(p, _)| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
                .collect(),
        )
    }

    /// The number of particles of the water at participant `index`, or `undefined` when
    /// that participant is not water.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "fluidParticleCount")]
    pub fn fluid_particle_count(&self, index: u32) -> Option<u32> {
        let particles = binding_api::fluid_particles(&self.inner, index as usize)?;
        u32::try_from(particles.len()).ok()
    }

    /// Let the listed bodies attract each other by Newton's law with the gravitational constant
    /// `g`: `bodies` are body ids, `fixedMasses[k]` is 0 for a dynamic body (its own mass
    /// counts) and the attracting mass of a static or kinematic one, which pulls and is not
    /// moved. Bodies outside the list are left alone. `softening` (at least 1/1024) keeps the
    /// pull finite when two bodies meet: at a distance `r` it changes the pull by about
    /// `1.5 (softening / r)^2` of itself. The attraction is part of the world: `stateDigest`
    /// and `snapshotWorld` keep it, and `restoreWorld` needs the same lists, constants and
    /// order added again. Returns its participant index, or `undefined`, with nothing added,
    /// for a bad value: lists of different lengths, a body that does not exist or is listed
    /// twice, a mass for a dynamic body or none for a fixed one, no dynamic body with a
    /// partner, a `g` or softening that is not positive, a value out of range (below), too much
    /// work (below), two bodies that already attract each other in another call, or a world
    /// with a fault recorded.
    ///
    /// The scene: set the world's gravity to 0 for orbits, and make the world with
    /// `new WasmPhysicsWorld()`, because `withConfig` damps. The attraction does not collide
    /// bodies; `setCollisionRadius` does. Units are free, but not metres and kilograms for
    /// planets: `g` is at most 2^32, `g` times a mass at most 2^62, `g` times two masses at most
    /// 2^62, `g` times all masses over `softening^2` at most 2^30, that times the largest mass
    /// at most 2^62, and the energies `g m m / softening` of all pairs together at most 2^62. A
    /// body starts within 2^40 units of the origin and at most at 2^20 units (or radians) per
    /// second, along each axis. The pull itself is right at any distance, but a change of speed
    /// under 2^-64 per substep is lost: with `g m = 1` that is beyond about 2e8 units.
    ///
    /// The steps: each substep pulls with the places at its head (symplectic Euler), so an orbit
    /// closes better with more substeps (`setSubsteps`). A close pass is followed only while a
    /// substep is short against it, `h sqrt(g M / softening^3)` under about 1/4 with `M` the
    /// mass of the two: for `g = 1`, two masses of 1 and 8 substeps of a 1/60 s step a softening
    /// of 0.05. Below that the two fly apart much too fast. When a listed body passes 2^29 units
    /// (or radians) per second along an axis, `step` throws, and `restoreWorld` with an earlier
    /// snapshot brings the world back. The speed is read at the head of each substep: a push of
    /// more than 3.3e8 units per second within one substep, from another force or a contact, gets
    /// through for that substep, and the next one is refused.
    ///
    /// Work: attracting pairs times the world's substeps times 5, summed over all attractions
    /// of the world, at most 65536 in a step; pairs of two fixed bodies do not count. With 8
    /// substeps that is 57 dynamic bodies; 58 are refused. All attractions share it, so the order in which they
    /// are added decides which one is refused, and `setSubsteps` keeps to the same limit. The
    /// limit keeps a runaway scene out; it does not promise 8 ms. Whole steps with 8 substeps,
    /// one run in WebAssembly on an x86-64 server: 40 bodies 4.7 ms, 57 bodies 9.2 ms (median)
    /// and 10.7 ms (slowest); a phone is slower. Wind, buoyancy, ropes, cloth and water blocks
    /// are not counted. A snapshot written by native code can bring back more substeps than the
    /// limit allows; `restoreWorld` does not check that.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addNBody")]
    pub fn add_nbody(
        &mut self,
        bodies: &[u32],
        fixed_masses: &[f64],
        g: f64,
        softening: f64,
    ) -> Option<u32> {
        let args = binding_api::NBodyArgs {
            bodies,
            fixed_masses,
            g,
            softening,
        };
        binding_api::add_nbody(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// The potential energy of the attraction at participant `index`, minus the sum of
    /// `g m m / sqrt(r^2 + softening^2)` over its pairs, at the head of the last substep; 0
    /// before the first step. `undefined` when that participant is not an attraction or the
    /// world has a fault recorded. The velocities a page reads belong to the end of that
    /// substep, so the two do not add up to the energy of one moment.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "nbodyPotential")]
    pub fn nbody_potential(&self, index: u32) -> Option<f64> {
        binding_api::nbody_potential(&self.inner, index as usize)
    }

    /// Add a dry film of water over a bed of `nx` by `nz` heights (m, `heights[i + k * nx]`)
    /// of square cells of side `cell` (m, 0.001 to 1); the lower corner of cell (0, 0) is at
    /// `(originX, originZ)` (m). Water comes in as rain (mm/h over the plan area, on every
    /// cell) and by `pourWater`, and leaves by evaporation (mm/h) and, with `openEdge`, over
    /// the four edges; without it the edges are walls. It runs down under the world's gravity
    /// as it is at this call, which must point straight down (x and z 0, y negative); a later
    /// `setGravity` does not change this film. The film sees its bed only: no body and no
    /// collider touches it. Fixed: water of kinematic viscosity 1e-6 m²/s, inertia left out
    /// (diffusion wave), substeps of at most 1/256 s, films up to 1 mm deep between pools.
    /// The film is part of the world: `stateDigest` and `snapshotWorld` keep it, and
    /// `restoreWorld` needs the same films added in the same order. With `spray` (false when it
    /// is left out) `addWaterSpray` can take the water that leaves over the film's edges and let
    /// droplets land on the film; that can't be added to a film later. Returns its participant
    /// index, or `undefined`, with nothing added, for a bad value: a side of 0, a list of
    /// another length than `nx * nz`, too much work (below), a cell size out of range, a
    /// height or origin past 2^20 m, a rate that is negative, above 921600 mm/h or too small
    /// to keep, a gravity that is not straight down, or one too weak for the law at this cell
    /// size (under 0.0492 times the cell side squared; a strong one counts as work).
    ///
    /// Work: cells, times the world's substeps, times the film's own substeps in each, summed
    /// over all films of the world and with the attractions and sprays (`addNBody`,
    /// `addWaterSpray`), at most 65536 in a
    /// step of 1/60 s. With 8 substeps and g = 9.8 one film alone may have about 90 x 90 cells
    /// of 1 cm, 52 x 52 of 5 mm or 12 x 12 of 1 mm: scenes of 1 mm cells are not what this is
    /// for yet. `setSubsteps` keeps to the same limit. A snapshot written by native code can
    /// bring back more substeps than it allows; `restoreWorld` does not check that. The work
    /// grows with the length of the step: a page cuts a pause (a hidden tab, for example) into
    /// steps of 1/60 s.
    ///
    /// Water that flows deeper than 1 mm (a pool running over its rim, a pour, a fed channel)
    /// is stepped in many passes on top, about `8 h^3 g dt / (3 nu cell^2)` in a substep of
    /// `dt` for a depth `h`, at most 256. The work of a film's step is summed over its substeps:
    /// passes, times the cells plus 20 for each cell side the passes go over, plus 10 for each
    /// cell. `waterFilmWork` gives it with its limit, 2157311. Past the limit, or past the 256,
    /// `step` throws and names the cause, and the world stays as it was before that step. The
    /// same step would be refused again; a shorter one asks for less work and may pass.
    ///
    /// A pool that lies level has no such cell sides and costs little: it is levelled as a
    /// whole as long as the water running through it slopes it by less than 1 % of its depth.
    /// Water 22 mm deep that runs over a drop is a pool up to 75 cells long, and is stepped in
    /// passes when it is longer.
    ///
    /// The limit is one frame at 60 Hz: no step under it took longer than 16.7 ms (the median of
    /// three runs in WebAssembly) on the slowest of three x86-64 servers. A single frame can
    /// take longer: 34, 11 and 2 frames did in the three runs on the slowest server and 1 on
    /// the fastest, of some 73000 on each, at most 22.2 ms. A phone is slower. Measured with 8
    /// substeps on cells of 1 cm, up to 90 x 90 and 117 x 70 cells, the most the entrance takes
    /// there. Not measured: cells of another size, longer grids, other pours.
    ///
    /// The first frame of a page is slower, since the browser is still compiling: 7.0 to 10.4
    /// ms for the basin below. A page that steps a film of 8 x 8 cells in a world of its own
    /// once while it loads had 2.6 to 5.1 ms there.
    ///
    /// What fits, with the longest median of a frame from the fastest to the slowest server:
    /// a basin 10 mm deep with rain that empties through an outlet one cell wide on 50 x 40
    /// cells (4.1 to 8.1 ms after the first frame); a channel one
    /// cell wide, 10 to 20 mm deep (0.2 ms); 100 ml poured into a groove 30 mm deep (4.9 to 8.7
    /// ms) or 6 mm deep (5.3 to 9.9 ms). Refused, counted from the start of the pour on a dry
    /// floor: 20 ml/s after 9.9 to 13.7 s, 50 ml/s after 1.5 to 1.9 s, 200 ml/s after 0.1 s; an
    /// outlet two cells wide under 20 mm of water after 0.2 s; an outlet one cell wide on
    /// 74 x 64 cells after 5.9 s; a groove 100 mm deep after 0.9 s.
    ///
    /// A page that pours up to 50 ml/s stops pouring when `waterFilmWork` passes 0.8 of its
    /// limit: the work of the next steps then stayed under the limit in every measured pour. A
    /// pour of 200 ml/s or an outlet two cells wide can go from half of the limit past it in
    /// one step.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addWaterFilm")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; the grid, the bed and the two rates are flat numbers"
    )]
    pub fn add_water_film_for_spray(
        &mut self,
        nx: u32,
        nz: u32,
        cell: f64,
        origin_x: f64,
        origin_z: f64,
        heights: &[f64],
        rain_mm_per_hour: f64,
        evaporation_mm_per_hour: f64,
        open_edge: bool,
        spray: Option<bool>,
    ) -> Option<u32> {
        let args = binding_api::WaterFilmArgs {
            nx: nx as usize,
            nz: nz as usize,
            cell,
            origin_x,
            origin_z,
            heights,
            rain_mm_per_hour,
            evaporation_mm_per_hour,
            open_edge,
            spray: spray.unwrap_or(false),
        };
        binding_api::add_water_film(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// Pour `volume` (m³) into the cell of the film at participant `index` that `(x, z)` (m)
    /// lies in. Returns the volume added (m³): whole steps of 2^-32 m of depth, so a little
    /// under `volume`. Returns `undefined`, and nothing changes, when the point is outside the
    /// grid, the volume is not positive or adds less than one such step, the cell would be
    /// deeper than 4 m, the participant is not a film, or the world has a fault recorded. Pour
    /// a little per step and watch `waterFilmWork`: a step that would take more work than a
    /// film may do throws and changes nothing, and so does the same step again, until
    /// `restoreWorld` with an earlier snapshot takes water back.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "pourWater")]
    pub fn pour_water(&mut self, index: u32, x: f64, z: f64, volume: f64) -> Option<f64> {
        binding_api::pour_water(&mut self.inner, index as usize, x, z, volume)
    }

    /// The water depth of every cell (m, `[i + k * nx]`) of the film at participant `index`
    /// (one copy per call, meant once per frame), or `undefined` when that participant is not
    /// a film. The surface of a cell is its bed height plus its depth.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "waterFilmDepths")]
    pub fn water_film_depths(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::water_film_depths(&self.inner, index as usize)
    }

    /// What the film at participant `index` took in and gave off since it was added:
    /// `[rain, poured, evaporated, outflow]`, each the depth summed over the cells (m; times
    /// `cell * cell` it is a volume in m³), or `undefined` when that participant is not a
    /// film. Rain + poured - evaporated - outflow is the sum of `waterFilmDepths`.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "waterFilmLedger")]
    pub fn water_film_ledger(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::water_film_ledger(&self.inner, index as usize).map(|l| l.to_vec())
    }

    /// How much work the last step of the film at participant `index` took and the most a step
    /// may take, `[work, limit]`, or `undefined` when that participant is not a film. The work
    /// is counted as `addWaterFilm` describes; after a step that threw for its work it is more
    /// than the limit, and `restoreWorld` leaves it as it is.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "waterFilmWork")]
    pub fn water_film_work(&self, index: u32) -> Option<Vec<f64>> {
        let work = binding_api::water_film_work(&self.inner, index as usize)?;
        Some(work.map(|n| n as f64).to_vec())
    }

    /// Add a box of still air for smoke, `nx` by `ny` by `nz` cubic cells of side `cell` (m,
    /// 0.001 to 1), y up. Each extent is a power of two from 4 to 32; another one is refused,
    /// not rounded. With `openTop` heat and smoke leave through the top, otherwise it is closed.
    /// The walls and the floor are closed. The box has no place in the world: positions in it
    /// are cell numbers, and no body, wind or water meets the smoke.
    ///
    /// The way smoke rises here is not checked against a plume law: use it for looks, not for
    /// heights, speeds or temperatures.
    ///
    /// The air is at 300 K (1.2 kg/m³, viscosity 1.8e-5 Pa s, heat diffusivity 2.2e-5 m²/s; soot
    /// does not diffuse). Warm air rises with the gravity of the world as it is at this call,
    /// which must point straight down with 2^-16 to 30 m/s²; a later `setGravity` does not
    /// change this box. The box moves once per `step` in parts of at most 1/120 s, whatever
    /// `setSubsteps` says; a `step` longer than 8.5 s throws. The walls, the floor and a closed
    /// top take heat, 7.7 W/(m² K), and stand at the air's own temperature all the time. That is
    /// a value for the walls of rooms, heat radiation included; small cells are outside its
    /// range. Without walls that take heat a heated closed box would warm without end.
    ///
    /// The box is part of the world: `stateDigest` and `snapshotWorld` keep it, about 144 bytes a
    /// cell, and `restoreWorld` needs the same boxes and sources added in the same order.
    /// Returns its participant index, or `undefined`, and nothing changes, for a value outside
    /// the ranges above, another gravity, more cells than a world may have, or a world with a
    /// fault recorded.
    ///
    /// Cost: all smoke boxes of a world have at most 512 cells together. The limit keeps the median
    /// frame of a run under the 16.7 ms of 60 Hz; it promises no frame time. The dearest scene
    /// measured is 8 × 8 × 8 cells of 10 mm, an open top, 30 m/s² and 3000 K/s over the whole
    /// floor: a median of 6.6 to 10.7 ms in 8 runs of 600 frames (a release build under Node 22 and
    /// 24 on four x86-64 servers of two kinds). In 192 runs over 24 such scenes 12 of 115,200
    /// single frames took longer than 16.7 ms, up to 46.7 ms, all in the first scene after the
    /// start of the program, whose first frame was the longest each time: the first frames after
    /// a page has loaded are slow. With 1,024 cells the dearest median was 21.5 ms. Not measured:
    /// phones, browsers, and several boxes at once, whose cost is taken to go with the sum of
    /// their cells.
    ///
    /// A `step` the smoke refuses throws and the world stays as it was before it. That happens
    /// when the air gets so fast that a part would take more than 64 transport passes, and when a
    /// cell would hold more than 2.7e8 K or 1e6 kg/m³. The same step then throws again, until
    /// `restoreWorld` with an earlier snapshot goes back.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addSmokeBox")]
    pub fn add_smoke_box(
        &mut self,
        nx: u32,
        ny: u32,
        nz: u32,
        cell: f64,
        open_top: bool,
    ) -> Option<u32> {
        let cells = [nx, ny, nz].map(|n| n as usize);
        binding_api::add_smoke_box(&mut self.inner, cells, cell, open_top)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Heat and soot the cells from `(x0, y0, z0)` up to but not including `(x1, y1, z1)` of the
    /// smoke box at participant `index`, at a steady rate: `heatKPerS` kelvin a second and
    /// `sootKgPerM3S` kg/m³ a second in each cell. Only before the box has stepped, and it cannot
    /// be switched off: a source is part of what a snapshot is of, so one added after
    /// `snapshotWorld` makes `restoreWorld` refuse that snapshot. Use `addSmokePuff` for
    /// anything that starts and stops.
    ///
    /// Returns `true`, or `undefined` and nothing changes: once the box has stepped, for cells
    /// that are none or leave the box, a negative rate, one above 0 but under 2^-32 K/s or 2^-40
    /// kg/m³/s, two rates of 0, sources that together heat a cell by more than 3000 K/s or give
    /// it more than 1 kg/m³/s, sources that together cover more cells than the box has, another
    /// participant, or a world with a fault recorded. A cell counts once for every source on it,
    /// so many sources on one place are refused too: add one there, with the sum of their rates.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addSmokeSource")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; two corners of cells and two rates are flat numbers"
    )]
    pub fn add_smoke_source(
        &mut self,
        index: u32,
        x0: u32,
        y0: u32,
        z0: u32,
        x1: u32,
        y1: u32,
        z1: u32,
        heat_k_per_s: f64,
        soot_kg_per_m3_s: f64,
    ) -> Option<bool> {
        let cells = cell_box([x0, y0, z0], [x1, y1, z1]);
        let (w, index) = (&mut self.inner, index as usize);
        binding_api::add_smoke_source(w, index, cells, heat_k_per_s, soot_kg_per_m3_s)
            .map(|()| true)
    }

    /// Add `heatK` kelvin and `sootKgPerM3` kg/m³ at once to each of the cells from
    /// `(x0, y0, z0)` up to but not including `(x1, y1, z1)` of the smoke box at participant
    /// `index`, on top of what they hold. At any time.
    ///
    /// Returns `true`, or `undefined` and nothing changes: for cells that are none or leave the
    /// box, an amount that is negative, past 1000 K or 1 kg/m³, or above 0 but under 2^-32 K or
    /// 2^-40 kg/m³, two amounts of 0, a cell that would hold more than 2.7e8 K or 1e6 kg/m³,
    /// another participant, or a world with a fault recorded. Puffs add up: many on one place
    /// can heat it so far that `step` throws, see `addSmokeBox`.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addSmokePuff")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; two corners of cells and two amounts are flat numbers"
    )]
    pub fn add_smoke_puff(
        &mut self,
        index: u32,
        x0: u32,
        y0: u32,
        z0: u32,
        x1: u32,
        y1: u32,
        z1: u32,
        heat_k: f64,
        soot_kg_per_m3: f64,
    ) -> Option<bool> {
        let cells = cell_box([x0, y0, z0], [x1, y1, z1]);
        let (w, index) = (&mut self.inner, index as usize);
        binding_api::add_smoke_puff(w, index, cells, heat_k, soot_kg_per_m3).map(|()| true)
    }

    /// How much warmer than the air around the box each cell of the smoke box at participant
    /// `index` is (K, `[i + nx * (j + ny * k)]`, one copy per call), or `undefined` when that
    /// participant is no smoke box.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "smokeHeat")]
    pub fn smoke_heat(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::smoke_cells_of(&self.inner, index as usize).map(|[heat, _]| heat)
    }

    /// The soot in each cell of the smoke box at participant `index` (kg/m³, in the order of
    /// `smokeHeat`), or `undefined` when that participant is no smoke box. This is what to draw.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "smokeSoot")]
    pub fn smoke_soot(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::smoke_cells_of(&self.inner, index as usize).map(|[_, soot]| soot)
    }

    /// What the smoke box at participant `index` was given and gave off since it was added:
    /// `[heat put in, heat from sources, heat left, heat to the walls, soot put in, soot from
    /// sources, soot left]`, "left" through an open top, each summed over the cells (K and
    /// kg/m³; times `cell ** 3` it is K m³ and kg), or `undefined` when that participant is no
    /// smoke box. The first two less the next two are the sum of `smokeHeat`, and soot put in +
    /// from sources - left the sum of `smokeSoot`.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "smokeLedger")]
    pub fn smoke_ledger(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::smoke_ledger(&self.inner, index as usize).map(|l| l.to_vec())
    }

    /// Add a spray: the water that leaves the films `sources` over their open edges falls in
    /// droplets of `dropletDiameter` (m) and lands on the films `targets`, on the floor at height
    /// `floorY`, or leaves the box from (minX, minY, minZ) to (maxX, maxY, maxZ). The lists hold
    /// participant indices of films added with `spray`; `targets` may be empty and may name a
    /// source. All films need cells of one size and the world's gravity as it is at this call.
    ///
    /// The water leaves an edge as a free overfall (0.715 of the critical depth at the brink) and
    /// flies under gravity and the drag of still air. A diameter of 0 turns the drag off;
    /// otherwise it is 0.001 to 0.005. The law has one drag number for a sphere, so droplets end
    /// up falling faster than a fit to measured speeds of rain (Atlas and others, 1973): 4.8
    /// against 4.0 m/s at 1 mm (20 % more), 6.8 against 6.5 at 2 mm, 8.3 against 7.9 at 3 mm, 9.6
    /// against 8.7 at 4 mm, 10.7 against 9.1 at 5 mm (18 % more). Droplets pass through bodies
    /// and through each other, and land without a splash. A film is hit from above only; one that
    /// starts below the bed of a raised film flies on under it.
    ///
    /// Drawing: each side of a cell on the rim gathers its water and lets it go once every 1/60 s
    /// as one parcel, so a parcel is no single drop: it holds twice the water it would at
    /// 1/120 s. While the water runs steadily the parcels stand at the same places in every
    /// picture, to 0.001 mm, and dots would seem to hang still. Draw a line from each position
    /// back along its velocity, as long as the parcel falls in 1/60 s.
    ///
    /// Work, with that of the films and attractions at most 65536 in a step (see
    /// `addWaterFilm`): 5 times the world's substeps times the most parcels there can be in the
    /// air. That is, for each side of a cell on the rim of an open source (also where a raised bed
    /// keeps the water in), the time a droplet needs at most from the top of the box to its bottom
    /// or the floor, whichever is higher, in steps of 1/60 s, and 2 more. So keep the box low: over
    /// 1 m of fall a droplet of 1 mm makes 40 parcels a side, over 0.3 m 19, over 0.1 m 11. With 8
    /// substeps 28 sides over 1 m take 44800. The 5 comes from one kind of machine (x86-64: 575 ns a
    /// parcel and substep); the limit keeps scenes from running away and promises no frame time.
    ///
    /// The spray is part of the world: `stateDigest` and `snapshotWorld` keep it, and
    /// `restoreWorld` needs the same films and sprays added in the same order. It reads the films
    /// as they were one substep before. Returns its participant index, or `undefined`, with nothing
    /// added, for a film named twice in a list; an index that is no film added with `spray`; a
    /// source another spray already takes water from; no source with an open edge; cells of
    /// different size; gravity that is not straight down or not that of the films; a diameter out
    /// of range; a value past 2^20 m; a box without a volume; a floor above the box or further
    /// under it than the box is high; a box so tall that a droplet may need more than 8 s through
    /// it (from about 18 m for 1 mm, 30 m for 2 mm, 56 m for 5 mm); too much work; or a world with
    /// a fault recorded.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addWaterSpray")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; the two lists, the diameter, the floor and two corners are flat values"
    )]
    pub fn add_water_spray(
        &mut self,
        sources: &[u32],
        targets: &[u32],
        droplet_diameter: f64,
        floor_y: f64,
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
    ) -> Option<u32> {
        let args = binding_api::WaterSprayArgs {
            sources,
            targets,
            droplet_diameter,
            floor_y,
            min: [min_x, min_y, min_z],
            max: [max_x, max_y, max_z],
        };
        binding_api::add_water_spray(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// The parcels in the air of the spray at participant `index`, seven numbers each:
    /// `[x, y, z, vx, vy, vz, water, ...]`, position in m, velocity in m/s, and the water it
    /// carries as the depth over one cell of its films (m; times `cell * cell` it is a volume in
    /// m³). `undefined` when that participant is not a spray. One copy per call, meant once per
    /// frame. A page has to draw them as lines along the velocity, see `addWaterSpray`.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "waterSprayParcels")]
    pub fn water_spray_parcels(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::water_spray_parcels(&self.inner, index as usize)
    }

    /// Where the water of the spray at participant `index` is:
    /// `[started, landed, floor, escaped, airborne, waiting]`, each as the depth over one cell of
    /// its films (m, as in `waterFilmLedger`), or `undefined` when that participant is not a
    /// spray. Started is what has left as parcels: landed + floor + escaped + airborne. Waiting is
    /// what the edges have given off since their last parcel; started + waiting is the outflow of
    /// the sources one substep earlier. What has landed is poured water in the ledger of the film
    /// it landed on, one substep later.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "waterSprayLedger")]
    pub fn water_spray_ledger(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::water_spray_ledger(&self.inner, index as usize).map(|l| l.to_vec())
    }

    /// Set the moments of inertia of a body about its own x, y and z axes (kg m²), each from
    /// 1e-6 to 1e12. A body starts with those of a ball of radius 1 m, 0.4 times its mass; a
    /// long or flat one needs its own, for a box of sides a, b, c that is
    /// `mass / 12 * (b*b + c*c)` about the axis along a. A later `setBodyShape` leaves them as
    /// they are. `false`, with nothing changed, for a body that does not exist or is not
    /// dynamic, or a moment out of range.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "setBodyInertia")]
    pub fn set_body_inertia(&mut self, body_id: usize, ix: f64, iy: f64, iz: f64) -> bool {
        binding_api::set_body_inertia(&mut self.inner, body_id, [ix, iy, iz])
    }

    /// Make the body `bodyId` the chassis of a car that drives on the surface of the static
    /// collider `ground`, a plane that faces up or a height field. The body's z axis points
    /// forward and y up. The tyres push at the points where they touch the
    /// road, so the car steers, leans, brakes and slides. It starts in first gear with nobody
    /// at the wheel; `driveVehicle` drives it.
    ///
    /// `wheels` holds nine numbers for each of 1 to 32 wheels: `[x, y, z, radius, suspension,
    /// spring, damping, steer, driven, ...]`: where the suspension is attached, from the body's
    /// centre of mass (m); the wheel's radius and the length of the free suspension (m, 0.001
    /// to 20); the force that would press the suspension over its whole length (N, up to 1e7);
    /// its damping (N s/m, up to 1e6); the angle at full lock (rad, up to 1.5; 0 for a wheel
    /// that is not steered); 1 for a driven wheel, else 0. At rest a wheel is pressed by
    /// `load / spring` of its length. Wheels at `z > 0` are the front ones for the brakes.
    /// Wheels 0 and 1, 2 and 3 and so on are the pairs the anti-roll bar joins.
    ///
    /// `gears` holds the turns of the engine for one turn of the wheels, 1 to 16 gears, up to
    /// 100 either way; a negative one is a reverse gear. `engineTorque` is the torque at full
    /// throttle (N m, 0 to 1e6, the same at every speed) and `engineRpm` the speed where it cuts out
    /// (800 or more; 800 is idling). Half that torque at that speed brakes the car with the
    /// throttle closed. Fast wheels are refused: at `engineRpm` no rim may pass 10000 m/s.
    /// `brakeFront`, `brakeRear` and `handbrake` are the torques on each wheel (N m, up to
    /// 1e6), the handbrake's on the rear ones. `antiRoll` is a force (N, up to 1e7) per
    /// difference in how far the two suspensions of a pair are pressed. `stiffnessAlong` and
    /// `stiffnessAcross` are the tyre's force per unit of slip and per radian (N, up to 1e7;
    /// 80000 and 60000 for a passenger car). `dragArea` is the drag coefficient times the
    /// frontal area (m²; 0.66 for a passenger car), in still air. `weather` is 0 dry, 1 wet, 2
    /// snow or 3 ice, on asphalt, for good. Fixed: 1.2 kg m² for the inertia of a wheel, an
    /// open differential, no anti-lock brakes.
    ///
    /// Start from `new WasmPhysicsWorld()`: `withConfig` slows every body by about 1 % a frame.
    /// Give the body its moments with `setBodyInertia` first, and keep its own collision shape
    /// clear of the ground: the wheels are rays, only the chassis collides, with everything.
    /// The road is a copy: when the collider is removed later the car drives on where it was.
    /// Where a height field ends the car falls.
    ///
    /// Known defect: a car braked while it rolls down a slope can go on creeping instead of
    /// stopping. On a dry road (grip 1.0 static, 0.8 sliding) the steepest slope tried on which
    /// it stops is 0.2 (rise over run); between 0.3 and 0.75 it was seen to creep up to 0.23 m in
    /// 2 s. A car standing with locked wheels holds on 0.6 and creeps from 0.8 on, 0.07 to 0.30 m
    /// in 2 s. On the flat it stops. Nothing was measured on wet, snow or ice, where the static
    /// limit itself is lower.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`): for
    /// each wheel and substep 1670, on a height field 1970 and 2 more for each quarter of its
    /// spacing in the length of suspension and radius. A car of four wheels fits with up to 9
    /// substeps, two such cars with 4. The limit keeps scenes from running away and promises no
    /// frame time. A car holds itself up, so it never sleeps, and it counts the same when parked.
    ///
    /// The car is part of the world: `stateDigest` and `snapshotWorld` keep it and its driver,
    /// and `restoreWorld` needs the same car on the same road added in the same order. Returns
    /// its participant index, or `undefined`, with nothing added, for a body that does not
    /// exist, is not dynamic, drives already, weighs under 1 or over 1e6 kg, has a moment of
    /// inertia under 0.001 kg m², is further than 1e6 m out on an axis or faster than 1000 m/s
    /// or 100 rad/s; a collider that does not exist, is a triangle mesh or a plane that does
    /// not face up; a list of another length; a value out of its range, or a car so stiff and
    /// light that its numbers could overflow in a step of 1/30 s; too much work; or a world with
    /// a fault recorded.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addVehicle")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; the two lists and the numbers of engine, brakes, tyre and air are flat values"
    )]
    pub fn add_vehicle(
        &mut self,
        body_id: usize,
        ground: u32,
        wheels: &[f64],
        gears: &[f64],
        engine_torque: f64,
        engine_rpm: f64,
        brake_front: f64,
        brake_rear: f64,
        handbrake: f64,
        anti_roll: f64,
        stiffness_along: f64,
        stiffness_across: f64,
        drag_area: f64,
        weather: u32,
    ) -> Option<u32> {
        let args = binding_api::VehicleArgs {
            body: body_id,
            ground: ground as usize,
            wheels,
            gears,
            engine_torque,
            engine_rpm,
            brakes: [brake_front, brake_rear, handbrake],
            anti_roll,
            tyre: [stiffness_along, stiffness_across],
            drag_area,
            weather,
        };
        binding_api::add_vehicle(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// What the driver of the car at participant `index` does from the next step on, until
    /// told otherwise: `throttle`, `brake` and `handbrake` from 0 to 1, `steering` from -1 to 1
    /// and the gear, 0 the first. Positive steering turns towards the body's x axis: that is the
    /// driver's left where x, y and z are right-handed, as in most 3D libraries. The front wheels turn at once. `false`,
    /// with nothing changed, when that participant is not a car, a value is out of its range
    /// or the car has no such gear.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "driveVehicle")]
    pub fn drive_vehicle(
        &mut self,
        index: u32,
        throttle: f64,
        brake: f64,
        handbrake: f64,
        steering: f64,
        gear: u32,
    ) -> bool {
        let pedals = [throttle, brake, handbrake];
        binding_api::drive_vehicle(&mut self.inner, index as usize, pedals, steering, gear)
    }

    /// The car at participant `index` as the last substep left it: `[engine rpm, gear, ...]` and
    /// then eight numbers for each wheel, `[touching (0 or 1), pressed (0 to 1), load (N),
    /// steering angle (rad), spin (rad/s), angle turned (rad), force along (N), force across
    /// (N), ...]`, or `undefined` when that participant is not a car. A wheel's centre is the
    /// point its suspension is attached to less `suspension * (1 - pressed)` along the body's y
    /// axis.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "vehicleState")]
    pub fn vehicle_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::vehicle_state(&self.inner, index as usize)
    }

    /// Add a flat field of waves at rest: light in slow motion, seen from above, that bends in
    /// glass, bounces off metal and spreads behind an opening.
    ///
    /// The field has `nx * nz` square cells of side `cell` (m), 24 to 4096 a side; `speed` is how
    /// fast a wave runs in an empty cell (m/s). Real light would cross the page at once, so the
    /// speed is yours to choose: angles, reflected shares and wave lengths compare as those
    /// of light do, the clock does not. The field moves in steps of `tau = cell / (2 * speed)`
    /// (2^-20 to 1 s) whatever the frame time is, and keeps what is left over for the next frame.
    ///
    /// With `openX` the two edges across x let waves out, with `openZ` those across z; about
    /// 1e-4 of a wave comes back. An open edge takes the outer 10 cells. A closed edge is metal.
    ///
    /// `eps` and `sigma` hold one number a cell, cell `(x, z)` at `x + nx * z`, or nothing for an
    /// empty field. `eps` is the permittivity, 1 (empty) to 16: waves run `sqrt(eps)` times
    /// slower in it, so glass that breaks light by 1.5 has 2.25. `sigma` is the conductivity, 0 to
    /// 1000; 1000 acts as metal. An opening in metal lets a wave through only when it is wider
    /// than half of it. Open edges must stay empty. Slanted edges are staircases of
    /// cells.
    ///
    /// `sources` holds six numbers for each of up to 8 sources: `[x, z, axis, nodes, amplitude,
    /// period, ...]`: a straight row of `nodes` nodes from node `(x, z)` on, along x (axis 0) or
    /// z (axis 1), swinging as a sine with `amplitude` (-1 to 1) and `period` (s). Node `(x, z)`
    /// is the corner at `x * cell`, `z * cell`; sources stay off the outer wall and out of open
    /// edges. The period is at least `16 * tau * sqrt(largest eps)`, eight cells a wave in the
    /// densest glass, and at most 2^20 `tau`. A wave of 8 cells is 2 % too short, one of 10 cells
    /// 1.3 %, one of 20 0.3 %. A source grows to its amplitude over two periods.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`), for
    /// each step of `tau`: 51/64 a cell and 18/64 a driven node. It is counted here for a frame of
    /// 1/60 s, `floor(1 / 60 / tau) + 1` steps: 128 by 128 cells with four steps a frame and a
    /// whole row of them driven fit, and little beside them. A
    /// longer `step` that would need more throws, with nothing changed: cut it into several
    /// steps, for example after the page was hidden. The limit keeps scenes from running away
    /// and promises no frame time.
    ///
    /// Not in it: waves push no body and bodies do not move the glass; `eps` is the same for
    /// every period, so there are no colours; only the one direction of swing that stands
    /// upright on the field.
    ///
    /// The field is part of the world: `stateDigest` and `snapshotWorld` keep it and its
    /// sources, and `restoreWorld` needs the same field added in the same order. Returns its
    /// participant index, or `undefined`, with nothing added, for a value out of its range, a list
    /// of another length, glass or metal in or against an open edge, a source on the wall, in an
    /// open edge or outside, too much work, or a world with a fault recorded.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addWaveField")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; two sizes, two lengths, two flags and three lists are flat values"
    )]
    pub fn add_wave_field(
        &mut self,
        nx: u32,
        nz: u32,
        cell: f64,
        speed: f64,
        open_x: bool,
        open_z: bool,
        eps: &[f64],
        sigma: &[f64],
        sources: &[f64],
    ) -> Option<u32> {
        let args = binding_api::WaveFieldArgs {
            nx: nx as usize,
            nz: nz as usize,
            cell,
            speed,
            open: [open_x, open_z],
            eps,
            sigma,
            sources,
        };
        binding_api::add_wave_field(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// Give source `source` (0 the first) of the wave field at participant `index` another
    /// `amplitude` (-1 to 1) and `period` (s), limits as in `addWaveField`. The swing goes on from
    /// where it is and grows or fades to the new amplitude over two periods, so nothing jumps;
    /// amplitude 0 lets the source fade out. Every new amplitude starts the two periods anew: one
    /// changed in every frame, as by a slider being dragged, is reached only after the last change.
    /// `false`, with nothing changed, when that participant
    /// is not a wave field or has no such source, a value is out of its range, or the world has a
    /// fault recorded.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "driveWave")]
    pub fn drive_wave(&mut self, index: u32, source: u32, amplitude: f64, period: f64) -> bool {
        binding_api::drive_wave(
            &mut self.inner,
            index as usize,
            source as usize,
            amplitude,
            period,
        )
    }

    /// The wave field at participant `index`, one number for each of its `(nx + 1) * (nz + 1)`
    /// nodes, node `(x, z)` at `x + (nx + 1) * z`: positive for a crest and negative for a trough,
    /// or `undefined` when that participant is not a wave field.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "waveField")]
    pub fn wave_field(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::wave_field(&self.inner, index as usize)
    }

    /// The clock of the wave field at participant `index`: `[steps, owed, tau]`, the steps it
    /// has taken, the time (s) it still has to take, less than one step, and the time of a step
    /// (s), or `undefined` when that participant is not a wave field.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "waveState")]
    pub fn wave_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::wave_state(&self.inner, index as usize).map(|s| s.to_vec())
    }

    /// Add a soft block at rest: a box of elastic stuff, foam to stiff rubber, that falls, lands,
    /// wobbles, slides, tips over and comes to rest on the ground, the plane at height 0.
    ///
    /// The box has `nx * ny * nz` cubes of side `cell` (m, 0.005 to 1), 1 to 16 a side, its corner
    /// with the smallest coordinates at `(x, y, z)` (m, `y` at least 0, each within 1000).
    /// `young` is its stiffness (Pa, 1e4 to 1e7: soft foam to hard rubber), `poisson` how much it
    /// bulges when pressed (0 to 0.45), `density` in kg/m^3 (10 to 5000), `damping` (s, 0 to 0.1)
    /// how fast a wobble dies out, `friction` (0 to 1) that with the ground. Each end of these
    /// ranges is taken as written here.
    ///
    /// It takes one step for each 1/60 s. Pass exactly `1 / 60` to `step` for every frame: then it
    /// takes one step in each. Of other times it takes the whole steps that fit and keeps what is
    /// left over for the next `step`.
    ///
    /// The world's gravity must not press it flat: `density * gravity * longest side` may be at
    /// most half of `young`. A stiff block bounces less than a real one.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`): counted
    /// by the shape alone, for a step in which as many vertices touch the ground as may.
    /// One cube is 3783, a bar of `7 * 1 * 1` 65005, a plate of `4 * 2 * 1` 60166 and a block of
    /// `4 * 2 * 2` 53167, whichever way they lie; `8 * 1 * 1`, `5 * 2 * 1`, `3 * 3 * 1`,
    /// `5 * 2 * 2` and `3 * 3 * 2` are too many. Beside a `7 * 1 * 1` not even one cube fits.
    /// A longer `step` that would need more throws, with nothing changed: cut it into several
    /// steps. The limit keeps scenes from running away and promises no frame time.
    ///
    /// A vertex may go below the ground for a moment when more of them land at once than a step
    /// holds up (all of them in a block one cube thick, else as many as its largest face has).
    /// The deepest shape that fits, `4 * 2 * 2` at `young` 1e4, went 0.06 cubes deep in a tilted
    /// landing at 3 m/s and 1.55 at 8 m/s; a block one cube thick no more than 0.03.
    ///
    /// Not in it: bodies, water and other blocks do not touch it, nor does it touch itself; no part
    /// of it can be held, and it does not tear.
    ///
    /// The block is part of the world: `stateDigest` and `snapshotWorld` keep it, and
    /// `restoreWorld` needs the same block added in the same order. Returns its participant index,
    /// or `undefined`, with nothing added, for a value out of its range, a block too soft for its
    /// weight, too much work, or a world with a fault recorded.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addSoftBlock")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; three counts, a cell, a corner and five material values are flat values"
    )]
    pub fn add_soft_block(
        &mut self,
        nx: u32,
        ny: u32,
        nz: u32,
        cell: f64,
        x: f64,
        y: f64,
        z: f64,
        young: f64,
        poisson: f64,
        density: f64,
        damping: f64,
        friction: f64,
    ) -> Option<u32> {
        let args = binding_api::SoftBlockArgs {
            cubes: [nx, ny, nz].map(|n| n as usize),
            cell,
            corner: [x, y, z],
            young,
            poisson,
            density,
            damping,
            friction,
        };
        binding_api::add_soft_block(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// The places of the vertices of the soft block at participant `index`, `[x, y, z, ...]` (m),
    /// always in the same order, or `undefined` when that participant is not a soft block.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "softBlockPositions")]
    pub fn soft_block_positions(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::soft_block_positions(&self.inner, index as usize)
    }

    /// The skin of the soft block at participant `index` to draw it with: three vertex numbers a
    /// triangle, anticlockwise seen from outside, or `undefined` when that participant is not a
    /// soft block. It never changes: read it once.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "softBlockSurface")]
    pub fn soft_block_surface(&self, index: u32) -> Option<Vec<u32>> {
        binding_api::soft_block_surface(&self.inner, index as usize)
    }

    /// Poke the soft block at participant `index`: add the velocity `(vx, vy, vz)` (m/s, each at
    /// most 10 either way) to every vertex within `radius` (m, 0 to 1000) of `(x, y, z)`. Returns
    /// how many there were, or `undefined`, with nothing changed, when there is none, a value is
    /// out of its range, a vertex would be faster than 1000 m/s, that participant is not a soft
    /// block or the world has a fault recorded.
    ///
    /// The block takes up the whole push, but not the whole turn: a hard poke at one corner in the
    /// air can lose half of its spin in a single soft cube.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "pokeSoftBlock")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; an index, a place, a radius and a velocity are flat values"
    )]
    pub fn poke_soft_block(
        &mut self,
        index: u32,
        x: f64,
        y: f64,
        z: f64,
        radius: f64,
        vx: f64,
        vy: f64,
        vz: f64,
    ) -> Option<u32> {
        let (centre, velocity) = ([x, y, z], [vx, vy, vz]);
        binding_api::poke_soft_block(&mut self.inner, index as usize, centre, radius, velocity)
            .and_then(|n| u32::try_from(n).ok())
    }

    /// Add a tube of gas: shock waves, expansion fans, sound and blasts along a line, by the
    /// Euler equations of an ideal gas.
    ///
    /// The tube has as many cells as `density`, `velocity` and `pressure` are long, 4 to 512 and
    /// all three alike, from left to right. They are in units of a rest state of density 1 and
    /// pressure 1, in which sound runs at the root of `gamma`: densities and pressures 1/64 to 64,
    /// speeds within 8. `gamma` is 1.05 to 3, 1.4 for air. `cell` is the length of a cell (m) and
    /// `speed` how many metres a second one unit of speed is in the world; `cell / speed` lies
    /// between 2^-20 s and 1 s. For air at 20 degrees `speed` is 290, a page that wants to be
    /// watched takes far less. `openLeft` and `openRight` say whether waves leave at that end,
    /// else it is a wall.
    ///
    /// The tube has its own clock: the length of a gas step follows from the fastest wave, a
    /// `step` takes as many as fit into it, and the rest of the time is owed to the next one. So
    /// the gas after a number of gas steps is the same whatever the frame rate.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`):
    /// 361 and 65 for each cell in every gas step. The numbers cover the median time of a gas
    /// step at every length measured; 95 in 100 steps took at most 1.21 times the charge. Tubes
    /// longer than 512 cells weren't timed, so they are refused.
    ///
    /// Here, in `heatGas` and in `setSubsteps` the work is counted for a frame of 1/60 s
    /// in which the waves run twice as fast as now. A `step` that would take more throws, with
    /// nothing changed; the page can cut it into shorter ones.
    ///
    /// Not in it: it pushes no body and no body pushes it. There is no friction and no
    /// conduction of heat, and a shock is spread over two or three cells. A gas that cannot go
    /// on, for example one that ran empty through its open ends, stops alone and the world runs
    /// on: see `gasStopped`.
    ///
    /// The gas is part of the world: `stateDigest` and `snapshotWorld` keep it, and
    /// `restoreWorld` needs a tube with the same cells, gamma, ends and `cell / speed` added in
    /// the same order. Returns its participant index, or `undefined`, with nothing added, for a
    /// value out of its range, more work than allowed, or a world with a fault recorded.
    #[wasm_bindgen(js_name = "addGasTube")]
    #[allow(
        clippy::too_many_arguments,
        reason = "JavaScript passes flat numbers, and one name for each reads better than an array"
    )]
    pub fn add_gas_tube(
        &mut self,
        cell: f64,
        speed: f64,
        gamma: f64,
        density: &[f64],
        velocity: &[f64],
        pressure: &[f64],
        open_left: bool,
        open_right: bool,
    ) -> Option<u32> {
        let args = binding_api::GasTubeArgs {
            cell,
            speed,
            gamma,
            density,
            velocity,
            pressure,
            open: [open_left, open_right],
        };
        binding_api::add_gas_tube(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// Put heat into one cell of a gas tube at once: `energy`, in the units of its pressure, above
    /// 0 and at most 2^20. The pressure there rises by `(gamma - 1) * energy`, density and speed
    /// stay, and a blast runs off both ways.
    ///
    /// `false` when that participant is no gas tube or the world has a fault recorded. A pulse
    /// that is refused throws an `Error` and leaves the gas as it was; its `name` is one of
    /// `GasHeatRefusal`.
    #[wasm_bindgen(js_name = "heatGas")]
    pub fn heat_gas(&mut self, index: u32, cell: u32, energy: f64) -> Result<bool, JsValue> {
        let heated = binding_api::heat_gas(&mut self.inner, index as usize, cell as usize, energy);
        match heated {
            None => Ok(false),
            Some(Ok(())) => Ok(true),
            Some(Err(why)) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name(why.kind());
                Err(err.into())
            }
        }
    }

    /// The gas in a tube: the densities of all cells from left to right, then their speeds, then
    /// their pressures, in the units of `addGasTube`. A gas that stopped keeps its last ones.
    /// `undefined` when that participant is no gas tube.
    #[wasm_bindgen(js_name = "gasTube")]
    pub fn gas_tube(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::gas_tube(&self.inner, index as usize)
    }

    /// The clock of a gas tube as `[time, owed, next, steps, secondTries, heat]`: the time its
    /// steps have covered (s), the time owed (s), the length of its next step (s), the steps
    /// taken, how many of them the fine scheme could not take and the coarse one did, and the
    /// heat put in. `undefined` when that participant is no gas tube.
    #[wasm_bindgen(js_name = "gasState")]
    pub fn gas_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::gas_state(&self.inner, index as usize).map(|(numbers, _)| numbers.to_vec())
    }

    /// Why the gas in a tube stopped, as a word of `GasStop`. The time it stopped at is the first
    /// number of `gasState`. A stopped gas takes no work.
    ///
    /// `undefined` means that the gas runs. So, unlike `gasTube` and `gasState`, which answer
    /// `undefined` there, this throws an `Error` with the name `"index"` when that participant is
    /// no gas tube.
    #[wasm_bindgen(js_name = "gasStopped", unchecked_return_type = "GasStop | undefined")]
    pub fn gas_stopped(&self, index: u32) -> Result<Option<String>, JsValue> {
        match binding_api::gas_state(&self.inner, index as usize) {
            Some((_, stop)) => Ok(stop.map(|why| why.name().to_owned())),
            None => {
                let err = js_sys::Error::new(&format!("participant {index} is no gas tube"));
                err.set_name("index");
                Err(err.into())
            }
        }
    }

    /// Add a box of atoms that pull and push each other as the atoms of a noble gas do
    /// (Lennard-Jones): a crystal that melts and boils off when it is heated, a gas that clumps
    /// when it is cooled.
    ///
    /// `positions` and `velocities` hold three numbers an atom, for 2 to 256 atoms, in metres from
    /// the corner of the box and in metres a second. `diameter` is the distance (m) at which two
    /// atoms begin to push harder than they pull, `speed` how many metres a second one unit of
    /// speed is in the world: at temperature 1 an atom's root mean square speed is 1.73 `speed`.
    /// `speed / diameter` lies between 2^-10 and 2^6 a second. `width`, `height` and `depth` are
    /// 3.6 to 64 diameters each, with at most 4096 cells of 1.8 diameters: a cube goes up to 30
    /// diameters. No two atoms are nearer than 7/8 of a
    /// diameter, no atom is faster than 12 `speed`, and motion alone as well as motion and pull
    /// together hold at most 3 units of energy an atom. A crystal in space has its nearest atoms
    /// about 1.09 diameters apart.
    ///
    /// The box has no walls: an atom that leaves through one side comes in through the opposite
    /// one, and the page has to draw it so. Atoms that all have the same depth and no speed along
    /// it are a flat sheet and stay one.
    ///
    /// The atoms have their own clock: steps of `diameter / (128 * speed)`. A `step` takes as many
    /// as fit into it, and the rest of the time is owed to the next one, so the atoms after a
    /// number of steps are the same whatever the frame rate.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`): a step
    /// of the atoms takes about 20700 units for 108 of them and 50300 for 256, which covers the median
    /// time of every box measured. Here and in `setSubsteps` it is counted for a frame of
    /// 1/60 s. So alone in a world 108 atoms, a crystal of 27 cubes, run at
    /// a `speed / diameter` up to 1.40, and 256 only up to 0.46: they move slowly, they are not
    /// stuck. Faster ones are not added. A `step` that would take more throws, with nothing
    /// changed and no step left out; the page can cut it into shorter ones.
    ///
    /// Not in it: it pushes no body and no body pushes it. There is one kind of atom, no charges
    /// and no bonds, and nothing holds the temperature. Force and energy end at 1.8 diameters, so
    /// it melts and boils elsewhere than published for the uncut law. Atoms that get too fast for
    /// the step stop alone and the world runs on: see `atomsStopped`.
    ///
    /// The atoms are part of the world: `stateDigest` and `snapshotWorld` keep them, and
    /// `restoreWorld` needs a box with as many atoms, the same sides, `diameter` and `speed` added
    /// in the same order. Returns its participant index, or `undefined`,
    /// with nothing added, for a value out of its range, more work than allowed, or a world with a
    /// fault recorded.
    #[wasm_bindgen(js_name = "addAtomBox")]
    #[allow(
        clippy::too_many_arguments,
        reason = "JavaScript passes flat numbers, and one name for each reads better than an array"
    )]
    pub fn add_atom_box(
        &mut self,
        diameter: f64,
        speed: f64,
        width: f64,
        height: f64,
        depth: f64,
        positions: &[f64],
        velocities: &[f64],
    ) -> Option<u32> {
        let args = binding_api::AtomBoxArgs {
            diameter,
            speed,
            sides: [width, height, depth],
            positions,
            velocities,
        };
        binding_api::add_atom_box(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// Heat or cool a box of atoms: every atom's speed, less the drift they have in common, is
    /// multiplied by `factor`, 0 to 2. 0 stops them, below 1 cools, above 1 heats.
    ///
    /// `false` when that participant is no box of atoms or the world has a fault recorded. A
    /// factor that is refused throws an `Error` and leaves the atoms as they were; its `name` is
    /// one of `AtomHeatRefusal`.
    #[wasm_bindgen(js_name = "heatAtoms")]
    pub fn heat_atoms(&mut self, index: u32, factor: f64) -> Result<bool, JsValue> {
        match binding_api::heat_atoms(&mut self.inner, index as usize, factor) {
            None => Ok(false),
            Some(Ok(())) => Ok(true),
            Some(Err(why)) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name(why.word());
                Err(err.into())
            }
        }
    }

    /// The places of the atoms (m), three numbers an atom in the order of `addAtomBox`, counted
    /// from the corner of the box. Atoms that stopped keep their last ones. `undefined` when that
    /// participant is no box of atoms.
    #[wasm_bindgen(js_name = "atomPositions")]
    pub fn atom_positions(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::atom_positions(&self.inner, index as usize)
    }

    /// A box of atoms as `[time, owed, steps, kinetic, potential, temperature, heat]`: the time
    /// its steps have covered (s), the time owed (s), the steps taken, the energy of motion and
    /// of the pull between the atoms, each for one atom, the temperature without the common
    /// drift, and the energy that heating put in, for all atoms together. Energies are in the
    /// depth of the well between two atoms. `undefined` when that participant is no box of atoms.
    #[wasm_bindgen(js_name = "atomState")]
    pub fn atom_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::atom_state(&self.inner, index as usize).map(|(numbers, _)| numbers.to_vec())
    }

    /// Why a box of atoms stopped, as a word of `AtomStop`. The time it stopped at is the first
    /// number of `atomState`. A stopped box takes no work. In a large box a single atom can gain
    /// much energy before the mean shows it.
    ///
    /// `undefined` means that the atoms run. So, unlike `atomPositions` and `atomState`, which
    /// answer `undefined` there, this throws an `Error` with the name `"index"` when that
    /// participant is no box of atoms.
    #[wasm_bindgen(
        js_name = "atomsStopped",
        unchecked_return_type = "AtomStop | undefined"
    )]
    pub fn atoms_stopped(&self, index: u32) -> Result<Option<String>, JsValue> {
        match binding_api::atom_state(&self.inner, index as usize) {
            Some((_, stop)) => Ok(stop.map(|why| why.name().to_owned())),
            None => {
                let err = js_sys::Error::new(&format!("participant {index} is no box of atoms"));
                err.set_name("index");
                Err(err.into())
            }
        }
    }

    /// Add a box that melts and freezes: ice in water, or any solid and its melt. It holds heat
    /// in `nx` by `ny` by `nz` cells, 8 to 24 along each axis, cubes `cell` metres wide (1e-4 to
    /// 1), and conducts it; the solid that is left is drawn with `meltSurface`.
    ///
    /// The material: `solidConductivity` and `liquidConductivity` in W/(m K), 0.01 to 1000,
    /// `solidCapacity` and `liquidCapacity` in J/(m^3 K), 1e5 to 1e7, `latentHeat` in J/m^3, 1e6
    /// to 1e10. Ice has 2.2 and 1.93e6, water 0.6 and 4.19e6, with 3.06e8 between them.
    /// Temperatures are in kelvins or degrees, on one scale: `meltingPoint` within 10000 of 0,
    /// everything else within 1000 of it.
    ///
    /// `pace` is how many seconds of the box pass in a second of the world, 0 to 1e5: melting is
    /// slow, and a cube of ice of 16 mm in water takes about half an hour. `walls` holds six
    /// temperatures, for the walls at low and high x, low and high y, low and high z; `undefined`
    /// closes a wall, so that no heat passes. `temperatures` holds one number a cell, x running
    /// fastest, then y; a cell exactly at the melting point is solid.
    ///
    /// The box has its own clock: steps of `cell^2 / (10 a)`, `a` the larger conductivity over
    /// capacity. A `step` takes as many as fit into it, and the rest of the time is owed to the
    /// next one, so the heat after a number of steps is the same whatever the frame rate.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`): a
    /// step of the box takes 11 units, 0.34 a cell and 0.03 more for each cell at a held wall.
    /// Here and in `setSubsteps` it is counted for a frame of 1/60 s, so the `pace` is what a large
    /// box has to give. A `step` that would take more throws, with nothing changed and no step
    /// left out; the page can cut it into shorter ones.
    ///
    /// Not in it: the melt stays where it is. It does not flow, drip or stir, the solid does not
    /// float, nothing boils, solid and liquid are equally dense, and no body feels any of it.
    ///
    /// The box is part of the world: `stateDigest` and `snapshotWorld` keep its heat, and
    /// `restoreWorld` needs a box with the same numbers added in the same order. Returns its
    /// participant index, or `undefined`, with nothing added, for a value out of its range, more
    /// work than allowed, or a world with a fault recorded. A solid that spans fewer than 8 cells
    /// along an axis at the start throws an `Error` with the name `"small"`: its surface would be
    /// too coarse. Several pieces that span 8 cells between them are not noticed. A box without
    /// solid is taken: it can freeze from a wall.
    #[wasm_bindgen(js_name = "addMeltingBox")]
    #[allow(
        clippy::too_many_arguments,
        reason = "JavaScript passes flat numbers, and one name for each reads better than an array"
    )]
    pub fn add_melting_box(
        &mut self,
        nx: u32,
        ny: u32,
        nz: u32,
        cell: f64,
        #[wasm_bindgen(js_name = "solidConductivity")] solid_conductivity: f64,
        #[wasm_bindgen(js_name = "solidCapacity")] solid_capacity: f64,
        #[wasm_bindgen(js_name = "liquidConductivity")] liquid_conductivity: f64,
        #[wasm_bindgen(js_name = "liquidCapacity")] liquid_capacity: f64,
        #[wasm_bindgen(js_name = "latentHeat")] latent_heat: f64,
        #[wasm_bindgen(js_name = "meltingPoint")] melting_point: f64,
        pace: f64,
        #[wasm_bindgen(unchecked_param_type = "(number | undefined)[]")] walls: &js_sys::Array,
        temperatures: &[f64],
    ) -> Result<Option<u32>, JsValue> {
        let mut held = [None; 6];
        if walls.length() != 6 {
            return Ok(None);
        }
        for (wall, given) in held.iter_mut().zip(walls.iter()) {
            if given.is_undefined() {
                continue;
            }
            let Some(t) = given.as_f64() else {
                return Ok(None);
            };
            *wall = Some(t);
        }
        let args = binding_api::MeltingBoxArgs {
            cells: [nx, ny, nz].map(|n| n as usize),
            cell,
            solid: [solid_conductivity, solid_capacity],
            liquid: [liquid_conductivity, liquid_capacity],
            latent_heat,
            melting_point,
            pace,
            walls: held,
            temperatures,
        };
        match binding_api::add_melting_box(&mut self.inner, &args) {
            Ok(index) => Ok(index.and_then(|i| u32::try_from(i).ok())),
            Err(why) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name("small");
                Err(err.into())
            }
        }
    }

    /// Put `heat` (J) into the cells of a melting box whose centre lies within `radius` of
    /// `(x, y, z)`, in metres from the low corner of the box, or take it out when `heat` is
    /// negative. It is spread evenly over them.
    ///
    /// `false` when that participant is no melting box or the world has a fault recorded. Heat
    /// that is refused throws an `Error` and leaves the box as it was; its `name` is one of
    /// `MeltWarmRefusal`.
    #[wasm_bindgen(js_name = "warmMelt")]
    pub fn warm_melt(
        &mut self,
        index: u32,
        x: f64,
        y: f64,
        z: f64,
        radius: f64,
        heat: f64,
    ) -> Result<bool, JsValue> {
        match binding_api::warm_melt(&mut self.inner, index as usize, [x, y, z], radius, heat) {
            None => Ok(false),
            Some(Ok(())) => Ok(true),
            Some(Err(why)) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name(why.word());
                Err(err.into())
            }
        }
    }

    /// The surface of what is solid in a melting box, drawn where a cell is half solid:
    /// `positions` holds three numbers a corner (m, from the low corner of the box), `triangles`
    /// three corner numbers a triangle, anticlockwise seen from outside. It is closed, also at the
    /// walls. `undefined` when that participant is no melting box.
    ///
    /// It is made anew at each call, outside the work of a `step`, and changes nothing in the
    /// world. The volume in it can be off by about 6 % of the solid at the start when that was 8
    /// cells across, by about 4 % at 12. Without a cell that is half solid it is empty, though
    /// `meltSolid` still shows some: the last bit vanishes at once.
    ///
    /// It takes time, here in WebAssembly on x86-64 servers. One cube of ice, 8 cells each way in
    /// a box of 16: 2 to 4 ms (2880 triangles). 12 cells in a box of 24: 6 to 10 ms. The worst, a
    /// box filled with small lumps: 7 to 11 ms for 12 cells each way (13752 triangles), 15 to 25 ms
    /// for 16 and 54 to 85 ms for 24. So ask only when the box has stepped, not on every frame:
    /// while `steps` of `meltState` stays the same, so does the surface, unless `warmMelt` was
    /// called.
    #[wasm_bindgen(
        js_name = "meltSurface",
        unchecked_return_type = "{ positions: Float64Array; triangles: Uint32Array } | undefined"
    )]
    pub fn melt_surface(&self, index: u32) -> Result<JsValue, JsValue> {
        let Some((positions, triangles)) = binding_api::melt_surface(&self.inner, index as usize)
        else {
            return Ok(JsValue::UNDEFINED);
        };
        let surface = js_sys::Object::new();
        let positions = js_sys::Float64Array::from(&positions[..]);
        let triangles = js_sys::Uint32Array::from(&triangles[..]);
        js_sys::Reflect::set(&surface, &"positions".into(), &positions)?;
        js_sys::Reflect::set(&surface, &"triangles".into(), &triangles)?;
        Ok(surface.into())
    }

    /// The part of each cell of a melting box that is solid, 0 to 1, with a layer of zeros around
    /// the box: `(nx + 2) * (ny + 2) * (nz + 2)` numbers, x running fastest, then y. They stand
    /// at the centres of the cells, so the first one lies half a cell outside the low corner of
    /// the box and the next ones a cell apart. The level 1/2 of them is `meltSurface`.
    /// `undefined` when that participant is no melting box.
    #[wasm_bindgen(js_name = "meltSolid")]
    pub fn melt_solid(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::melt_solid(&self.inner, index as usize)
    }

    /// The temperature of each cell of a melting box, x running fastest, then y. A cell that
    /// melts is at the melting point as a whole, so the numbers go in steps while the front
    /// crosses a cell: they are off by up to 24 % of the melt's range with the front one cell
    /// deep, 10 % at 4 cells, 5 % at 8. `undefined` when that participant is no melting box.
    #[wasm_bindgen(js_name = "meltTemperature")]
    pub fn melt_temperature(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::melt_temperature(&self.inner, index as usize)
    }

    /// A melting box as `[time, owed, steps, solid, walls, hand]`: the time its steps have
    /// covered and the time owed, both in seconds of the box, the steps taken, the volume of the
    /// solid (m^3), and the heat (J) that the walls and `warmMelt` gave since it was added, less
    /// what they took. `undefined` when that participant is no melting box.
    #[wasm_bindgen(js_name = "meltState")]
    pub fn melt_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::melt_state(&self.inner, index as usize).map(|numbers| numbers.to_vec())
    }

    /// Add a strip of two metals, bonded together, that bends with its heat: the thermometer with
    /// a coil and a pointer, or a straight strip that curls when it is warmed.
    ///
    /// `left` and `right` are the layers, seen along the strip from its first end, five numbers
    /// each: thickness (m, 1e-5 to 1e-2), Young's modulus (Pa, 1e8 to 1e12), growth in length for
    /// a kelvin (-1e-5 to 3e-5), conductivity (W/(m K), 0.01 to 1000) and heat capacity
    /// (J/(m^3 K), 1e5 to 1e7). When the right one grows more, warmth turns the strip to the left.
    ///
    /// `length` in metres, 0.001 to 10 and at least ten times the thickness. `coil` is the
    /// curvature at the temperature `bondedAt`, 0 for a straight strip, 100 for a coil of 10 mm
    /// radius, above 0 to the left. `loss` is the heat each face gives to the air in W/(m^2 K), 0
    /// to 10000. `air` is the temperature of the air; `firstEnd` and `lastEnd` hold an end at a
    /// temperature, `undefined` shuts it. `temperatures` holds one number an element, 8 to 256 of
    /// them, from the first end on. Temperatures are in kelvins or degrees, on one scale:
    /// `bondedAt` within 10000 of 0, all others within 1000 of it.
    ///
    /// `pace` is how many seconds of the strip pass in a second of the world, 0 to 1e5. The strip
    /// has its own clock with steps of one length: the smaller of `ds^2 C / (10 Q)` and
    /// `C / (20 loss)`, with `ds` the length of an element and `C` and `Q` the sums over the layers
    /// of capacity and of conductivity times thickness. A `step` takes as many as fit into it, and
    /// the rest of the time is owed to the next one, so the frame rate changes nothing.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`): a
    /// strip takes 49 units in a `step`, and in each step of its own 0.8 more and a quarter of a
    /// unit an element. With 64 elements about 3900 steps of its own fit into a frame. Here and in
    /// `setSubsteps` it is counted for a frame of 1/60 s, so the `pace` is what a fine strip has to
    /// give: twice the elements take up to four times the steps. A `step` that would take more
    /// throws, with nothing changed and no step left out; the page can cut it into shorter ones.
    ///
    /// Not in it: the strip carries nothing, not its own weight either, touches nothing and does
    /// not swing; the turns of a coil pass through and do not warm one another. The metal stays
    /// elastic. A strip of 100 mm by 1 mm moves its end by 12.9 mm for 100 kelvins, and its weight
    /// would bend it by 0.10 mm; a longer or thinner one would sag more.
    ///
    /// The strip is part of the world: `stateDigest` and `snapshotWorld` keep its heat, and
    /// `restoreWorld` needs a strip with the same numbers added in the same order. Returns its
    /// participant index, or `undefined`, with nothing added, for a value out of its range, more
    /// work than allowed, or a world with a fault recorded. A strip that no single number rules
    /// out throws an `Error`; its `name` is one of `StripAddRefusal`. Numbers exactly on a limit
    /// are taken, also where two are combined: a coil of 50 on a strip of 1 mm whose metals grow
    /// alike.
    #[wasm_bindgen(js_name = "addBimetalStrip")]
    #[allow(
        clippy::too_many_arguments,
        reason = "JavaScript passes flat numbers, and one name for each reads better than an array"
    )]
    pub fn add_bimetal_strip(
        &mut self,
        left: &[f64],
        right: &[f64],
        length: f64,
        coil: f64,
        loss: f64,
        #[wasm_bindgen(js_name = "bondedAt")] bonded_at: f64,
        air: f64,
        pace: f64,
        #[wasm_bindgen(js_name = "firstEnd")] first_end: Option<f64>,
        #[wasm_bindgen(js_name = "lastEnd")] last_end: Option<f64>,
        temperatures: &[f64],
    ) -> Result<Option<u32>, JsValue> {
        let (Ok(left), Ok(right)) = (<[f64; 5]>::try_from(left), <[f64; 5]>::try_from(right))
        else {
            return Ok(None);
        };
        let args = binding_api::BimetalStripArgs {
            layers: [left, right],
            length,
            coil,
            loss,
            bonded_at,
            air,
            pace,
            ends: [first_end, last_end],
            temperatures,
        };
        match binding_api::add_bimetal_strip(&mut self.inner, &args) {
            Ok(index) => Ok(index.and_then(|i| u32::try_from(i).ok())),
            Err(why) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name(why.word().unwrap_or("range"));
                Err(err.into())
            }
        }
    }

    /// Put `heat` into the elements of a strip whose middle lies from `from` to `to`, in metres
    /// along the strip from its first end, or take it out when `heat` is negative: a flame or ice
    /// held to it. It is in joules for a metre of width, and spread evenly over them.
    ///
    /// `false` when that participant is no strip or the world has a fault recorded. Heat that is
    /// refused throws an `Error` and leaves the strip as it was; its `name` is one of
    /// `StripWarmRefusal`.
    #[wasm_bindgen(js_name = "warmStrip")]
    pub fn warm_strip(
        &mut self,
        index: u32,
        from: f64,
        to: f64,
        heat: f64,
    ) -> Result<bool, JsValue> {
        strip_changed(binding_api::warm_strip(
            &mut self.inner,
            index as usize,
            from,
            to,
            heat,
        ))
    }

    /// Give the air around a strip a new temperature, within 1000 of `bondedAt`. It holds from
    /// the next `step` on and is part of the state.
    ///
    /// `false` when that participant is no strip or the world has a fault recorded. A temperature
    /// that is refused throws an `Error` named `"limit"` or `"range"` and leaves the air as it was.
    #[wasm_bindgen(js_name = "setStripAir")]
    pub fn set_strip_air(&mut self, index: u32, temperature: f64) -> Result<bool, JsValue> {
        strip_changed(binding_api::set_strip_air(
            &mut self.inner,
            index as usize,
            temperature,
        ))
    }

    /// The shape of a strip: both ends of every element, one point more than there are elements,
    /// three numbers each: the place along the direction in which the strip leaves its first end
    /// and the place to the left of it (m), and the direction there (rad, above 0 to the left,
    /// whole turns counted). The last angle is where a pointer at the end of a coil stands.
    /// `undefined` when that participant is no strip.
    ///
    /// It is worked out at each call, outside the work of a `step`, and changes nothing in the
    /// world: at 256 elements in 0.14 ms at most, at 64 in 0.03 ms, in WebAssembly on x86-64
    /// servers. Ask when `steps` of `stripState` has grown or after `warmStrip`: between them it
    /// stays the same.
    #[wasm_bindgen(js_name = "stripShape")]
    pub fn strip_shape(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::strip_shape(&self.inner, index as usize)
    }

    /// The temperature of each element of a strip, from the first end on. `undefined` when that
    /// participant is no strip.
    #[wasm_bindgen(js_name = "stripTemperature")]
    pub fn strip_temperature(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::strip_temperature(&self.inner, index as usize)
    }

    /// A strip as `[time, owed, steps, ends, air, hand]`: the time its steps have covered and the
    /// time owed, both in seconds of the strip, the steps taken, and the heat (J for a metre of
    /// width) that the held ends, the air and `warmStrip` gave since it was added, less what they
    /// took. `undefined` when that participant is no strip.
    #[wasm_bindgen(js_name = "stripState")]
    pub fn strip_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::strip_state(&self.inner, index as usize).map(|numbers| numbers.to_vec())
    }

    /// Add a land that rises while its rivers cut into it: out of a nearly flat start grow valleys
    /// and ridges, until the rivers take away as much as rises.
    ///
    /// `nx` and `nz` are the cells along x and z, 1 to 128 each and 4 to 4096 in all, `cell` their
    /// side in metres, 1 to 10000. `heights` holds one number a cell in metres, those along x
    /// together, from the lowest z on. Give it small bumps: a perfectly even start leans towards the
    /// low cell numbers, and so does the land that grows from it.
    ///
    /// `erodibility` is how easily the rock is cut, 0 to 1 in metres^(1 - 2 m) a year, with
    /// `areaExponent` the `m`, 0 to 1. A river cuts by erodibility times (area whose rain passes)^m
    /// times slope: with 0.0007 and 0.4 a river of 1 km^2 on a slope of 1/100 cuts 1.8 mm a year.
    /// Those two and a cell of 100 m are settings of papers' tests, not those of a real mountain.
    /// `creep` smooths the slopes, 0 to 100 m^2 a year, and `uplift` lifts the land, 0 to 0.1 m a
    /// year.
    ///
    /// `openEdges` holds four numbers, 1 for an edge over which water and earth leave and 0 for a
    /// shut one: at the lowest x, the highest x, the lowest z and the highest z. `sea` is the height
    /// of the sea beyond them; it and all heights lie within 100000 m of 0.
    ///
    /// `yearsPerSecond` is how many years pass in a second of the world, 0 to 10^7. The land takes
    /// steps of one length, `yearsPerStep`, 1 to 10^6 years; a `step` takes as many as fit into it,
    /// and the rest of the time is owed to the next one, so the frame rate changes nothing. The same
    /// numbers give the same land. A longer `yearsPerStep` blurs what moves, not where it ends, but
    /// which cell becomes a ridge does depend on it.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`):
    /// `(cells * 3116 * (n + 1) + 20569 * n + 37948) / 1024`, rounded up, with `n` the steps of the
    /// land in it. Here and in `setSubsteps` that is asked for a frame of 1/60 s: the whole steps in a
    /// little less than `yearsPerSecond / 60 / yearsPerStep` (4 is 3 then, since 1/60 is cut off),
    /// and 1, a step that may be owed. So 4096
    /// cells may take four of their steps a frame. A `step` with too many of them throws, with
    /// nothing changed. On x86-64 servers one step of 4096 cells took 0.5 to 1.4 ms in WebAssembly,
    /// one of 1024 cells 0.1 to 0.3 ms; land under the sea is the quickest, lakes the slowest.
    ///
    /// Not in it: water in motion, floods, seasons, landslides, more than one kind of rock. What a
    /// river cuts loose leaves the land and is counted, but never laid down again, so there are no
    /// deltas or flood plains. Lakes are always full. Nothing in the world touches the land or stands
    /// on it: `addStaticHeightField` takes the same list of heights.
    ///
    /// The land is part of the world: `stateDigest` and `snapshotWorld` keep its heights, uplift and
    /// sea, and `restoreWorld` needs a land with the same numbers added in the same order. Returns its
    /// participant index, or `undefined`, with nothing added, for a value out of its range, more work
    /// than allowed, or a world with a fault recorded. A land that no single number rules out throws
    /// an `Error`; its `name` is one of `LandAddRefusal`. Numbers exactly on a limit are taken, also
    /// where they are combined: a creep of 1.25 with steps of 1000 years on cells of 100 m.
    #[wasm_bindgen(js_name = "addRiverLand")]
    #[allow(
        clippy::too_many_arguments,
        reason = "JavaScript passes flat numbers, and one name for each reads better than an array"
    )]
    pub fn add_river_land(
        &mut self,
        nx: u32,
        nz: u32,
        cell: f64,
        erodibility: f64,
        #[wasm_bindgen(js_name = "areaExponent")] area_exponent: f64,
        creep: f64,
        uplift: f64,
        #[wasm_bindgen(js_name = "yearsPerStep")] years_per_step: f64,
        #[wasm_bindgen(js_name = "yearsPerSecond")] years_per_second: f64,
        #[wasm_bindgen(js_name = "openEdges")] open_edges: &[u8],
        sea: f64,
        heights: &[f64],
    ) -> Result<Option<u32>, JsValue> {
        let mut open = [false; 4];
        if open_edges.len() != open.len() || open_edges.iter().any(|e| *e > 1) {
            return Ok(None);
        }
        for (to, edge) in open.iter_mut().zip(open_edges) {
            *to = *edge == 1;
        }
        let args = binding_api::RiverLandArgs {
            cells: [nx as usize, nz as usize],
            cell,
            erodibility,
            area_exponent,
            creep,
            uplift,
            years_per_step,
            pace: years_per_second,
            open,
            sea,
            heights,
        };
        match binding_api::add_river_land(&mut self.inner, &args) {
            Ok(index) => Ok(index.and_then(|i| u32::try_from(i).ok())),
            Err(why) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name(why.word().unwrap_or("range"));
                Err(err.into())
            }
        }
    }

    /// Heap `metres` of rock on every cell of a land whose middle lies within `radius` of
    /// (`x`, `z`), or dig as much away when negative. Places are in metres from the corner of the
    /// land with the lowest x and z. A hole fills with water at once, and the lake drains as its
    /// outlet is cut.
    ///
    /// `false` when that participant is no land or the world has a fault recorded. A change that is
    /// refused throws an `Error` and leaves the land as it was; its `name` is one of
    /// `LandChangeRefusal`.
    #[wasm_bindgen(js_name = "raiseLand")]
    pub fn raise_land(
        &mut self,
        index: u32,
        x: f64,
        z: f64,
        radius: f64,
        metres: f64,
    ) -> Result<bool, JsValue> {
        land_changed(binding_api::raise_land(
            &mut self.inner,
            index as usize,
            [x, z],
            radius,
            metres,
        ))
    }

    /// Let a land rise by `rate` metres a year, 0 to 0.1, from the next `step` on. It is part of
    /// the state.
    ///
    /// `false` when that participant is no land or the world has a fault recorded. A rate that is
    /// refused throws an `Error` named `"limit"` or `"range"` and leaves the uplift as it was.
    #[wasm_bindgen(js_name = "setLandUplift")]
    pub fn set_land_uplift(&mut self, index: u32, rate: f64) -> Result<bool, JsValue> {
        land_changed(binding_api::set_land_uplift(
            &mut self.inner,
            index as usize,
            rate,
        ))
    }

    /// Put the sea at the open edges of a land at `height`, within 100000 m of 0. When it falls, the
    /// rivers cut upstream from the coast. It is part of the state.
    ///
    /// `false` when that participant is no land or the world has a fault recorded. A height that is
    /// refused throws an `Error` named `"limit"` or `"range"` and leaves the sea as it was.
    #[wasm_bindgen(js_name = "setLandSea")]
    pub fn set_land_sea(&mut self, index: u32, height: f64) -> Result<bool, JsValue> {
        land_changed(binding_api::set_land_sea(
            &mut self.inner,
            index as usize,
            height,
        ))
    }

    /// The height of each cell of a land in metres, those along x together, from the lowest z on.
    /// `undefined` when that participant is no land.
    #[wasm_bindgen(js_name = "landHeights")]
    pub fn land_heights(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::land_heights(&self.inner, index as usize)
    }

    /// The water level at each cell of a land in metres: its height, or more where a lake or the
    /// sea stands over it. `undefined` when that participant is no land.
    ///
    /// Ask once a frame, after the `step`. The way of the water is worked out at the first question
    /// after the land or its sea has changed and kept for the next, also for `landArea` and for the
    /// next `step`; the work of a `step` holds it once. A page that changes the land and asks again
    /// and again between two steps pays for each time.
    #[wasm_bindgen(js_name = "landWater")]
    pub fn land_water(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::land_water(&self.inner, index as usize)
    }

    /// For each cell of a land the number of cells whose rain passes it, itself among them: large
    /// along a river. `undefined` when that participant is no land. Ask once a frame, after the
    /// `step`, as for `landWater`.
    #[wasm_bindgen(js_name = "landArea")]
    pub fn land_area(&self, index: u32) -> Option<Vec<u32>> {
        binding_api::land_area(&self.inner, index as usize)
    }

    /// A land as `[years, owed, steps, start, uplift, rivers, creep, hand]`: the years its steps have
    /// covered, the years owed, the steps taken, and in metres summed over the cells the heights at
    /// the start, what the uplift added, what the rivers cut away, what crept out over the open edges
    /// and what `raiseLand` heaped, less what it dug. All heights together are
    /// `start + uplift - rivers - creep + hand`. `undefined` when that participant is no land.
    #[wasm_bindgen(js_name = "landState")]
    pub fn land_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::land_state(&self.inner, index as usize).map(|numbers| numbers.to_vec())
    }

    /// Add a block with a slit that a ball splits. It stands upright and stays where it is: the
    /// middle of its upper face is at (`x`, `y`, `z`), the slit runs along z, and the two arms give
    /// way along x. A ball that falls into the slit drives them apart, and the crack runs on below
    /// it. The ball is an ordinary body, put on the block's list with `listSplitBall`.
    ///
    /// In metres: `arm` is the thickness of one arm, half of the block, 0.001 to 1, and `width` the
    /// block's width along the slit, in the same range; `height` is at most 10. The top has a notch
    /// for the ball: `notch` is half its opening, 0.0001 at least and less than `arm`, and
    /// `notchDepth` its depth, 0.0001 at least. `cut` is how deep the slit is at the start, no less
    /// than the notch.
    ///
    /// `stiffness` is 10^6 to 10^12 Pa. `toughness` is what splitting takes, 0.1 to 10^6 J/m^2.
    /// `density` is 1 to 10^5 kg/m^3: the arms move without mass, and it only tells where that
    /// stops being right (`splitBallOutside`). `strength` is the stress at which an arm would break
    /// off, 1000 to 10^12 Pa. `friction` is that between ball and block, 0 to 10.
    ///
    /// The material is an ideal brittle one, not acrylic and not wood: a real block of acrylic would
    /// split clearly less far. The arms don't swing, nothing splinters off, and the ball's spin
    /// plays no part: the world turns the ball as if the block weren't there. Other bodies pass
    /// through the block.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`), with a
    /// ball or without: `(50494 * (70 * n + 400) + 4656 * (65 * n + 90)) / 1024`, rounded up, with
    /// `n` the substeps. That is 35123 at 4 and 50112 at 8 of them. It is measured up to 8: more are
    /// refused. A substep is at most 1/240 s, so a frame of 1/60 s needs 4 at least.
    ///
    /// The block is part of the world: `stateDigest` and `snapshotWorld` keep the crack, the ball and
    /// where the energy went, and `restoreWorld` needs a block with the same numbers added in the
    /// same order. Returns its participant index, or `undefined` for a value out of its range or a
    /// world with a fault recorded.
    ///
    /// `undefined` is also how it refuses for the work: when the block and the residents already
    /// there would take more than 65536 together. In the same way a resident added beside a block
    /// gives `undefined` when there is no room left. Nothing is added then, and the world stays the
    /// same to the bit.
    ///
    /// A block that no single number rules out throws an `Error`; its `name` is one of
    /// `SplitAddRefusal`.
    #[wasm_bindgen(js_name = "addSplitBlock")]
    #[allow(
        clippy::too_many_arguments,
        reason = "JavaScript passes flat numbers, and one name for each reads better than an array"
    )]
    pub fn add_split_block(
        &mut self,
        x: f64,
        y: f64,
        z: f64,
        arm: f64,
        width: f64,
        height: f64,
        notch: f64,
        #[wasm_bindgen(js_name = "notchDepth")] notch_depth: f64,
        cut: f64,
        stiffness: f64,
        toughness: f64,
        density: f64,
        strength: f64,
        friction: f64,
    ) -> Result<Option<u32>, JsValue> {
        let args = binding_api::SplitBlockArgs {
            top: [x, y, z],
            arm,
            width,
            height,
            notch,
            notch_depth,
            cut,
            stiffness,
            toughness,
            density,
            strength,
            friction,
        };
        match binding_api::add_split_block(&mut self.inner, &args) {
            Ok(index) => Ok(index.and_then(|i| u32::try_from(i).ok())),
            Err(why) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name(why.word());
                Err(err.into())
            }
        }
    }

    /// Put body `body` on the list of a split block, as the one ball it can have, with the mass and
    /// the collision radius it has now. Above the block the ball is thrown or falls as any other, and
    /// from the first touch on the block moves it. A ball that is in the slit already is let go there
    /// by hand: it has to be in the slit's middle, and a speed it has counts as a push.
    ///
    /// The ball must be able to fall freely: make the world with `new`, not with `withConfig`, which
    /// slows every motion down. Give it a collision radius first (`setCollisionRadius`), and let
    /// gravity point straight down (`setGravity`).
    ///
    /// `false` when that participant is no split block, there is no such body or it isn't a dynamic
    /// one, or the world has a fault recorded. A ball that is refused throws an `Error` and changes
    /// nothing; its `name` is one of `SplitListRefusal`.
    #[wasm_bindgen(js_name = "listSplitBall")]
    pub fn list_split_ball(&mut self, index: u32, body: usize) -> Result<bool, JsValue> {
        match binding_api::list_split_ball(&mut self.inner, index as usize, body) {
            None => Ok(false),
            Some(Ok(())) => Ok(true),
            Some(Err(why)) => {
                let err = js_sys::Error::new(&why.to_string());
                err.set_name(why.word());
                Err(err.into())
            }
        }
    }

    /// Take body `body` off the list of a split block. The arms close, what they held is lost, and
    /// the crack stays as deep as it is; the next ball finds it so. `false` when the body isn't on
    /// that list or the world has a fault recorded.
    #[wasm_bindgen(js_name = "unlistSplitBall")]
    pub fn unlist_split_ball(&mut self, index: u32, body: usize) -> bool {
        binding_api::unlist_split_ball(&mut self.inner, index as usize, body)
    }

    /// A split block as `[tip, split, rubbed, lost, others, held, store]`: how deep the crack's tip
    /// is under the top in metres, and in joules what splitting took, what rubbed away, what was lost
    /// otherwise, what a hand or other bodies gave, what the bent arms hold now, and what is kept
    /// back of the ball's motion for its next substeps. `undefined` when that participant is no split
    /// block.
    #[wasm_bindgen(js_name = "splitBlockState")]
    pub fn split_block_state(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::split_block_state(&self.inner, index as usize).map(|n| n.to_vec())
    }

    /// How often a split block had to take one of its long searches since it was added, as
    /// `[inFull, byHalving]`: for the end of a way up, and for the place where the ball touches. The
    /// block's work is measured without them, so where a number grows a step may take longer than the
    /// budget says; what comes out is as good. Both stayed 0 in everything tried. The numbers are no
    /// part of the state: `snapshotWorld` doesn't keep them and `restoreWorld` leaves them as they are.
    /// `undefined` when that participant is no split block.
    #[wasm_bindgen(js_name = "splitBlockSearches")]
    pub fn split_block_searches(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::split_block_searches(&self.inner, index as usize).map(|n| n.to_vec())
    }

    /// How the arms of a split block are bent, to draw them, as `[depth, left, right, length]` in
    /// metres: how deep under the top the ball touches them, how far the arm on the side of smaller x
    /// and the other one are pushed aside there, and how far below that they are held. At `s` of
    /// `length` above that lower end an arm is aside by `(3 (s/length)^2 - (s/length)^3) / 2` of
    /// what it is at the ball; above the ball it is straight. `undefined` when no ball touches them or
    /// that participant is no split block.
    #[wasm_bindgen(js_name = "splitBlockBend")]
    pub fn split_block_bend(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::split_block_bend(&self.inner, index as usize).map(|n| n.to_vec())
    }

    /// The body on the list of a split block, `undefined` without one.
    #[wasm_bindgen(js_name = "splitBallBody")]
    pub fn split_ball_body(&self, index: u32) -> Option<usize> {
        binding_api::split_ball(&self.inner, index as usize).map(|b| b.body)
    }

    /// Where the ball of a split block is, one of `SplitBallPlace`. `undefined` without a ball.
    #[wasm_bindgen(js_name = "splitBallPlace")]
    pub fn split_ball_place(&self, index: u32) -> Option<String> {
        binding_api::split_ball(&self.inner, index as usize).map(|b| b.at.to_string())
    }

    /// The ball of a split block as the block has it: `[down, across, along, speedDown, speedAcross,
    /// speedAlong]`, its centre under the top, off the middle towards larger x, and along the slit,
    /// in metres, and its speeds in m/s. Across, off the middle, that is the speed at the end of the
    /// last substep, and the body's own is the mean over it. Before the first touch they are those of
    /// the last substep's start. `undefined` without a ball.
    #[wasm_bindgen(js_name = "splitBallMotion")]
    pub fn split_ball_motion(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::split_ball(&self.inner, index as usize).map(|b| b.motion.to_vec())
    }

    /// Why this drop isn't claimed to end where the law says, one of `SplitOutside`. The ball goes on
    /// by the same rules and the books still close, but don't show its end as a result. `undefined`
    /// while the law stands for it, and without a ball.
    #[wasm_bindgen(js_name = "splitBallOutside")]
    pub fn split_ball_outside(&self, index: u32) -> Option<String> {
        let ball = binding_api::split_ball(&self.inner, index as usize)?;
        ball.outside.map(str::to_string)
    }

    /// Whether this very drop is of a kind that was compared with arms that have mass. It says how well
    /// the drop is checked and changes no figure. `false` before the first touch and without a ball.
    #[wasm_bindgen(js_name = "splitBallCompared")]
    pub fn split_ball_compared(&self, index: u32) -> bool {
        binding_api::split_ball(&self.inner, index as usize).is_some_and(|b| b.compared)
    }

    /// Add a stirred medium, one mass with one velocity, that drags the listed bodies along and
    /// is dragged by them: a bath of water or air that gets moving when a ball is thrown through
    /// it, and takes the others with it.
    ///
    /// The medium has the mass `mass` (kg, 1/1024 to 2^30) and starts at `(ux, uy, uz)` (m/s, each
    /// within 1000). `bodies` are 1 to 256 dynamic bodies, none twice, and `coefficients` their
    /// drag (kg/s, 0 to 2^20), one for each. Each body feels the force
    /// `coefficient * (velocity of the medium - its own)`, and the medium the opposite one: what
    /// the bodies lose it gains. A ball falling in a heavy medium at rest ends at
    /// `mass of the ball * gravity / coefficient`.
    ///
    /// The drag of one substep `h` must not be more than would stop a body against the medium:
    /// `h` times the coefficients of all media on a body is at most the body's mass, and `h` times
    /// all coefficients of a medium at most the medium's. That is asked here and in `setSubsteps`
    /// for a frame of 1/60 s (with 8 substeps a ball of 1 kg takes up to 480 kg/s), and before
    /// each `step`, which throws, with nothing changed, when it is too long for it.
    ///
    /// Apart from rounding, the drag alone then never makes anything faster than the fastest was.
    /// Rounding can add, in one substep, at most `(M / m + 1 / m + 1 / M + 2) * 2^-64` m/s for each
    /// listed body, `M` its mass and `m` the medium's in kg: about 5e-14 m/s for a body a million
    /// times heavier than the medium. Gravity, contacts and `setVelocity` do as they always do.
    ///
    /// Work, with that of the other residents at most 65536 in a step (see `addWaterFilm`):
    /// 9 for each body and 9 for the medium, times the world's substeps.
    ///
    /// Not in it: it has no place and no edge, so a listed body is dragged wherever it is, and
    /// other bodies never are; it turns nothing, lifts nothing, and its drag grows with the speed
    /// and not with its square (`addWindZone` has that). A world made by `withConfig` slows its bodies
    /// by 1 % in a frame of its own accord, and through them the medium; one made by
    /// `new WasmPhysicsWorld()` does not.
    ///
    /// The medium is part of the world: `stateDigest` and `snapshotWorld` keep it, and
    /// `restoreWorld` needs the same medium added in the same order. Returns its participant index,
    /// or `undefined`, with nothing added, for a value out of its range, a drag too strong for a
    /// substep, too much work, or a world with a fault recorded.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "addDragMedium")]
    pub fn add_drag_medium(
        &mut self,
        mass: f64,
        ux: f64,
        uy: f64,
        uz: f64,
        bodies: &[u32],
        coefficients: &[f64],
    ) -> Option<u32> {
        let args = binding_api::DragMediumArgs {
            mass,
            velocity: [ux, uy, uz],
            bodies,
            coefficients,
        };
        binding_api::add_drag_medium(&mut self.inner, &args).and_then(|i| u32::try_from(i).ok())
    }

    /// The velocity `[x, y, z]` (m/s) of the drag medium at participant `index`, or `undefined`
    /// when that participant is not one.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "mediumVelocity")]
    #[must_use]
    pub fn medium_velocity(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::medium_velocity(&self.inner, index as usize).map(Vec::from)
    }

    /// The momentum `[x, y, z]` (kg m/s) of the drag medium at participant `index` alone; that of
    /// the bodies is their mass times their velocity. `undefined` when that participant is not a
    /// medium.
    #[cfg(feature = "std")]
    #[wasm_bindgen(js_name = "mediumMomentum")]
    #[must_use]
    pub fn medium_momentum(&self, index: u32) -> Option<Vec<f64>> {
        binding_api::medium_momentum(&self.inner, index as usize).map(Vec::from)
    }

    /// Drop a body's own collision radius (it falls back to the world default).
    #[wasm_bindgen(js_name = "clearCollisionRadius")]
    pub fn clear_collision_radius(&mut self, body_id: usize) -> bool {
        binding_api::clear_collision_radius(&mut self.inner, body_id)
    }

    /// Add a dynamic body with a collision shape (`kind` and sizes as in the
    /// C ABI's `AlicePhysicsShape`: 0 box, 1 cylinder, 2 cone, 3 ellipsoid,
    /// 4 wedge, 5 torus); mass and inertia come from `density`.
    #[wasm_bindgen(js_name = "addShapedBody")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export cannot take a struct from JS cheaply; kind, three sizes, density and xyz position are flat numbers"
    )]
    pub fn add_shaped_body(
        &mut self,
        kind: u32,
        a: f64,
        b: f64,
        c: f64,
        density: f64,
        x: f64,
        y: f64,
        z: f64,
    ) -> Option<u32> {
        let shape = binding_api::shape(kind, a, b, c)?;
        let p = binding_api::vec3(x, y, z)?;
        binding_api::add_shaped_body(&mut self.inner, shape, density, p)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Give an existing body a collision shape (its mass is unchanged).
    #[wasm_bindgen(js_name = "setBodyShape")]
    pub fn set_body_shape(&mut self, body_id: usize, kind: u32, a: f64, b: f64, c: f64) -> bool {
        match binding_api::shape(kind, a, b, c) {
            Some(s) => binding_api::set_body_shape(&mut self.inner, body_id, s),
            None => false,
        }
    }

    /// Add the static plane `normal · p = offset`.
    #[wasm_bindgen(js_name = "addStaticPlane")]
    pub fn add_static_plane(&mut self, nx: f64, ny: f64, nz: f64, offset: f64) -> Option<u32> {
        let n = binding_api::vec3(nx, ny, nz)?;
        binding_api::add_static_plane(&mut self.inner, n, offset)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Add a static height field (`width × depth` heights, row-major, `x`
    /// fastest) from the min corner `(ox, oy, oz)`.
    #[wasm_bindgen(js_name = "addStaticHeightField")]
    #[allow(
        clippy::too_many_arguments,
        reason = "wasm-bindgen export takes heights, grid size, spacing and origin xyz as flat JS numbers instead of a struct"
    )]
    pub fn add_static_heightfield(
        &mut self,
        heights: &[f64],
        width: u32,
        depth: u32,
        spacing: f64,
        ox: f64,
        oy: f64,
        oz: f64,
    ) -> Option<u32> {
        let o = binding_api::vec3(ox, oy, oz)?;
        binding_api::add_static_heightfield(&mut self.inner, heights, width, depth, spacing, o)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Add a static triangle mesh (`vertices` as `x, y, z` triples, three
    /// indices per triangle).
    #[wasm_bindgen(js_name = "addStaticTriMesh")]
    pub fn add_static_trimesh(&mut self, vertices: &[f64], indices: &[u32]) -> Option<u32> {
        binding_api::add_static_trimesh(&mut self.inner, vertices, indices)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Remove static collider `index` (later colliders shift down by one).
    #[wasm_bindgen(js_name = "removeStaticCollider")]
    pub fn remove_static_collider(&mut self, index: usize) -> bool {
        binding_api::remove_static_collider(&mut self.inner, index)
    }

    /// Number of static colliders.
    #[wasm_bindgen(js_name = "staticColliderCount")]
    pub fn static_collider_count(&self) -> usize {
        self.inner.static_collider_count()
    }

    /// Add a ball-and-socket joint. `anchors` = `[ax, ay, az, bx, by, bz]`
    /// (body-local).
    #[wasm_bindgen(js_name = "addBallJoint")]
    pub fn add_ball_joint(&mut self, body_a: usize, body_b: usize, anchors: &[f64]) -> Option<u32> {
        let (aa, ab) = binding_api::two_vec3(anchors)?;
        let j = Joint::Ball(BallJoint::new(body_a, body_b, aa, ab));
        binding_api::add_joint(&mut self.inner, j).and_then(|i| u32::try_from(i).ok())
    }

    /// Add a hinge joint. `anchors` = `[ax, ay, az, bx, by, bz]`, `axes` =
    /// `[axis_a…, axis_b…]` (body-local, non-zero).
    #[wasm_bindgen(js_name = "addHingeJoint")]
    pub fn add_hinge_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        anchors: &[f64],
        axes: &[f64],
    ) -> Option<u32> {
        let (aa, ab) = binding_api::two_vec3(anchors)?;
        let (xa, xb) = binding_api::two_vec3(axes)?;
        let j = Joint::Hinge(HingeJoint::new(
            body_a,
            body_b,
            aa,
            ab,
            xa.try_normalize()?,
            xb.try_normalize()?,
        ));
        binding_api::add_joint(&mut self.inner, j).and_then(|i| u32::try_from(i).ok())
    }

    /// Add a fixed joint. `anchors` = `[ax, ay, az, bx, by, bz]`,
    /// `relative_rotation` = `[x, y, z, w]` (normalised, non-zero).
    #[wasm_bindgen(js_name = "addFixedJoint")]
    pub fn add_fixed_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        anchors: &[f64],
        relative_rotation: &[f64],
    ) -> Option<u32> {
        let (aa, ab) = binding_api::two_vec3(anchors)?;
        let [x, y, z, w] = <[f64; 4]>::try_from(relative_rotation).ok()?;
        let j = Joint::Fixed(FixedJoint::new(
            body_a,
            body_b,
            aa,
            ab,
            binding_api::unit_quat(x, y, z, w)?,
        ));
        binding_api::add_joint(&mut self.inner, j).and_then(|i| u32::try_from(i).ok())
    }

    /// Add a slider joint along `axis` = `[x, y, z]` (body A local, non-zero).
    /// `anchors` = `[ax, ay, az, bx, by, bz]`.
    #[wasm_bindgen(js_name = "addSliderJoint")]
    pub fn add_slider_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        axis: &[f64],
        anchors: &[f64],
    ) -> Option<u32> {
        let [x, y, z] = <[f64; 3]>::try_from(axis).ok()?;
        let (aa, ab) = binding_api::two_vec3(anchors)?;
        let j = Joint::Slider(SliderJoint::new(
            body_a,
            body_b,
            binding_api::vec3(x, y, z)?.try_normalize()?,
            aa,
            ab,
        ));
        binding_api::add_joint(&mut self.inner, j).and_then(|i| u32::try_from(i).ok())
    }

    /// Add a spring. `anchors` = `[ax, ay, az, bx, by, bz]`; rest length and
    /// damping not negative, stiffness positive.
    #[wasm_bindgen(js_name = "addSpringJoint")]
    pub fn add_spring_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        anchors: &[f64],
        rest_length: f64,
        stiffness: f64,
        damping: f64,
    ) -> Option<u32> {
        let (aa, ab) = binding_api::two_vec3(anchors)?;
        let j = Joint::Spring(SpringJoint::new(
            body_a,
            body_b,
            aa,
            ab,
            binding_api::non_negative(rest_length)?,
            binding_api::positive(stiffness)?,
            binding_api::non_negative(damping)?,
        ));
        binding_api::add_joint(&mut self.inner, j).and_then(|i| u32::try_from(i).ok())
    }

    /// Remove joint `index` (the last joint moves into `index`).
    #[wasm_bindgen(js_name = "removeJoint")]
    pub fn remove_joint(&mut self, index: usize) -> bool {
        binding_api::remove_joint(&mut self.inner, index)
    }

    /// Number of joints.
    #[wasm_bindgen(js_name = "jointCount")]
    pub fn joint_count(&self) -> usize {
        self.inner.joint_count()
    }

    // ---- cloths / soft letters ([`crate::cloth::Cloth::from_outline`]) ----

    /// Add a cloth cut from a planar outline (a soft letter). `contours` is the flat list of plane
    /// coordinates `[x0, y0, x1, y1, …]` of every contour in turn and `contour_lens`
    /// the point count of each; the plane is `origin + u·x + v·y` (`origin`, `u`, `v`
    /// as 9 numbers in `plane`). `tether_k` / `tether_c` are the rest tether's
    /// stiffness and damping (both 0: no tether). Returns the cloth index, or -1 when
    /// the description is refused (empty outline, spacing or mass not positive, no
    /// triangle kept).
    #[wasm_bindgen(js_name = "addClothOutline")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the outline, lattice and cloth configuration arrive as plain numbers from JS"
    )]
    pub fn add_cloth_outline(
        &mut self,
        plane: &[f64],
        contours: &[f64],
        contour_lens: &[u32],
        spacing: f64,
        mass_per_particle: f64,
        tether_k: f64,
        tether_c: f64,
        iterations: u32,
        substeps: u32,
        damping: f64,
        stretch_compliance: f64,
        bend_compliance: f64,
    ) -> i32 {
        use crate::cloth::{Cloth, ClothConfig, OutlineDesc};
        if plane.len() != 9 || contours.len() % 2 != 0 {
            return -1;
        }
        let total: usize = contour_lens.iter().map(|&n| n as usize).sum();
        if total * 2 != contours.len() {
            return -1;
        }
        let v3 = |k: usize| {
            Vec3Fix::new(
                Fix128::from_f64(plane[k]),
                Fix128::from_f64(plane[k + 1]),
                Fix128::from_f64(plane[k + 2]),
            )
        };
        let mut polys = Vec::with_capacity(contour_lens.len());
        let mut at = 0usize;
        for &n in contour_lens {
            let n = n as usize;
            let mut poly = Vec::with_capacity(n);
            for k in 0..n {
                poly.push([
                    Fix128::from_f64(contours[(at + k) * 2]),
                    Fix128::from_f64(contours[(at + k) * 2 + 1]),
                ]);
            }
            at += n;
            polys.push(poly);
        }
        let tether = (tether_k != 0.0 || tether_c != 0.0)
            .then(|| (Fix128::from_f64(tether_k), Fix128::from_f64(tether_c)));
        let desc = OutlineDesc {
            origin: v3(0),
            u: v3(3),
            v: v3(6),
            contours: polys,
            spacing: Fix128::from_f64(spacing),
            mass_per_particle: Fix128::from_f64(mass_per_particle),
            config: ClothConfig {
                iterations: iterations as usize,
                substeps: substeps.max(1) as usize,
                gravity: Vec3Fix::ZERO,
                damping: Fix128::from_f64(damping),
                stretch_compliance: Fix128::from_f64(stretch_compliance),
                bend_compliance: Fix128::from_f64(bend_compliance),
                ..ClothConfig::default()
            },
            tether,
        };
        match Cloth::from_outline(&desc) {
            Ok(cloth) => i32::try_from(self.inner.add_cloth(cloth)).unwrap_or(-1),
            Err(_) => -1,
        }
    }

    /// Number of cloths.
    #[wasm_bindgen(js_name = "clothCount")]
    pub fn cloth_count(&self) -> usize {
        self.inner.cloths.len()
    }

    /// Number of particles of cloth `body` (0 when there is no such cloth).
    #[wasm_bindgen(js_name = "clothParticleCount")]
    pub fn cloth_particle_count(&self, body: usize) -> usize {
        self.inner
            .cloths
            .get(body)
            .map_or(0, crate::cloth::Cloth::particle_count)
    }

    /// Particle positions of cloth `body` as `[x, y, z, …]` (empty when none).
    #[wasm_bindgen(js_name = "clothPositions")]
    pub fn cloth_positions(&self, body: usize) -> Vec<f64> {
        self.inner.cloths.get(body).map_or_else(Vec::new, |c| {
            c.positions
                .iter()
                .flat_map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
                .collect()
        })
    }

    /// Rest positions of cloth `body` as `[x, y, z, …]`.
    #[wasm_bindgen(js_name = "clothRestPositions")]
    pub fn cloth_rest_positions(&self, body: usize) -> Vec<f64> {
        self.inner.cloths.get(body).map_or_else(Vec::new, |c| {
            c.rest_positions()
                .iter()
                .flat_map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
                .collect()
        })
    }

    /// Triangles of cloth `body` as `[i0, i1, i2, …]`.
    #[wasm_bindgen(js_name = "clothTriangles")]
    pub fn cloth_triangles(&self, body: usize) -> Vec<u32> {
        self.inner.cloths.get(body).map_or_else(Vec::new, |c| {
            c.triangles
                .iter()
                .flat_map(|t| t.iter().map(|&k| k as u32))
                .collect()
        })
    }

    /// State digest of cloth `body` ([`crate::cloth::Cloth::state_digest`]: SHA-256 over every
    /// bit a step reads or writes), 32 bytes; empty when there is no such cloth.
    #[wasm_bindgen(js_name = "clothStateDigest")]
    pub fn cloth_state_digest(&self, body: usize) -> Vec<u8> {
        self.inner
            .cloths
            .get(body)
            .map_or_else(Vec::new, |c| c.state_digest().to_vec())
    }

    /// The bytes [`crate::cloth::Cloth::state_bytes`] hashes for cloth `body` (its section of
    /// the world snapshot); empty when there is no such cloth.
    #[wasm_bindgen(js_name = "clothStateBytes")]
    pub fn cloth_state_bytes(&self, body: usize) -> Vec<u8> {
        self.inner
            .cloths
            .get(body)
            .map_or_else(Vec::new, crate::cloth::Cloth::state_bytes)
    }

    /// Whether cloth `body` is asleep at its exact fixed point.
    #[wasm_bindgen(js_name = "clothAsleep")]
    pub fn cloth_asleep(&self, body: usize) -> bool {
        self.inner
            .cloths
            .get(body)
            .is_some_and(crate::cloth::Cloth::is_asleep)
    }

    /// Grab cloth `body` at `(x, y, z)` within `reach`: the grab id (a `number`, the id
    /// `clothMoveGrab` / `clothRelease` take), or `undefined` when no free particle is in reach.
    #[wasm_bindgen(js_name = "clothGrab")]
    pub fn cloth_grab(&mut self, body: usize, x: f64, y: f64, z: f64, reach: f64) -> Option<u32> {
        let p = Vec3Fix::new(
            Fix128::from_f64(x),
            Fix128::from_f64(y),
            Fix128::from_f64(z),
        );
        self.inner
            .cloth_grab(body, p, Fix128::from_f64(reach))
            .map(|g| g.0)
    }

    /// Move grab `id`'s pointer; `false` when no grab has that id.
    #[wasm_bindgen(js_name = "clothMoveGrab")]
    pub fn cloth_move_grab(&mut self, id: u32, x: f64, y: f64, z: f64) -> bool {
        let p = Vec3Fix::new(
            Fix128::from_f64(x),
            Fix128::from_f64(y),
            Fix128::from_f64(z),
        );
        self.inner.cloth_move_grab(crate::cloth::GrabId(id), p)
    }

    /// Release grab `id` with the pointer's velocity over the last step.
    #[wasm_bindgen(js_name = "clothRelease")]
    pub fn cloth_release(&mut self, id: u32) -> bool {
        self.inner.cloth_release(crate::cloth::GrabId(id))
    }

    /// Release grab `id` giving the particle exactly `(vx, vy, vz)`.
    #[wasm_bindgen(js_name = "clothReleaseWithVelocity")]
    pub fn cloth_release_with_velocity(&mut self, id: u32, vx: f64, vy: f64, vz: f64) -> bool {
        let v = Vec3Fix::new(
            Fix128::from_f64(vx),
            Fix128::from_f64(vy),
            Fix128::from_f64(vz),
        );
        self.inner
            .cloth_release_with_velocity(crate::cloth::GrabId(id), v)
    }
}

// Rust only: no `#[wasm_bindgen]`, so nothing here reaches JavaScript.
impl WasmPhysicsWorld {
    /// Set number of substeps per frame. It does not check the work of the world's residents:
    /// past their cap the next step can take very long. JavaScript's `setSubsteps` is
    /// [`Self::try_set_substeps`], which refuses such a number.
    #[deprecated(note = "use `try_set_substeps`, which checks the work of the residents")]
    pub fn set_substeps(&mut self, substeps: u32) {
        self.inner.config.substeps = substeps as usize;
    }

    /// Add a film no spray can use: [`Self::add_water_film_for_spray`] without its last argument.
    #[cfg(feature = "std")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the signature this method had before the film could take part in a spray"
    )]
    pub fn add_water_film(
        &mut self,
        nx: u32,
        nz: u32,
        cell: f64,
        origin_x: f64,
        origin_z: f64,
        heights: &[f64],
        rain_mm_per_hour: f64,
        evaporation_mm_per_hour: f64,
        open_edge: bool,
    ) -> Option<u32> {
        self.add_water_film_for_spray(
            nx,
            nz,
            cell,
            origin_x,
            origin_z,
            heights,
            rain_mm_per_hour,
            evaporation_mm_per_hour,
            open_edge,
            None,
        )
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

/// Get the library version string.
#[wasm_bindgen(js_name = "alicePhysicsVersion")]
pub fn alice_physics_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// The semantics identifier of this build ([`crate::PHYSICS_SEMANTICS_ID`], 32 bytes): two builds
/// with the same value compute every pinned scenario to the same bits, so a caller can tell whether
/// a replay recorded with another build still reproduces (the package's content hash changes on any
/// rebuild, this only when results can change).
#[wasm_bindgen(js_name = "semanticsId")]
#[must_use]
pub fn semantics_id() -> Vec<u8> {
    crate::PHYSICS_SEMANTICS_ID.to_vec()
}

// ============================================================================
// Tests
// ============================================================================

/// What a change to a strip answers a page: `false` without a strip, an `Error` named after the
/// reason of a refusal.
fn strip_changed(
    answer: Option<Result<(), crate::bimetal_strip::StripWarmError>>,
) -> Result<bool, JsValue> {
    match answer {
        None => Ok(false),
        Some(Ok(())) => Ok(true),
        Some(Err(why)) => {
            let err = js_sys::Error::new(&why.to_string());
            err.set_name(why.word());
            Err(err.into())
        }
    }
}

/// What a change to a land answers a page: `false` without a land, an `Error` named after the
/// reason of a refusal.
fn land_changed(
    answer: Option<Result<(), crate::river_land::LandChangeError>>,
) -> Result<bool, JsValue> {
    match answer {
        None => Ok(false),
        Some(Ok(())) => Ok(true),
        Some(Err(why)) => {
            let err = js_sys::Error::new(&why.to_string());
            err.set_name(why.word());
            Err(err.into())
        }
    }
}

/// What the words a gas, the atoms, a melting box, a strip, a land and a split block answer with mean, in the package's type file.
#[wasm_bindgen(typescript_custom_section)]
const STOP_WORDS: &str = r#"
/**
 * The words a gas tube, a box of atoms, a melting box, a strip of two metals, a land with rivers and a split block answer with:
 * `GasStop` from `gasStopped`,
 * `AtomStop` from `atomsStopped`, and as the name of the `Error` that they throw `GasHeatRefusal`
 * from `heatGas`, `AtomHeatRefusal` from `heatAtoms`, `MeltAddRefusal` from `addMeltingBox`,
 * `MeltWarmRefusal` from `warmMelt`, `StripAddRefusal` from `addBimetalStrip`,
 * `StripWarmRefusal` from `warmStrip` and `setStripAir`, `LandAddRefusal` from `addRiverLand`,
 * `LandChangeRefusal` from `raiseLand`, `setLandUplift` and `setLandSea`, and `SplitAddRefusal` from
 * `addSplitBlock`. A word means the same in all of them:
 *
 * - `"cell"`: the tube has no such cell
 * - `"energy"`: the heat is not a number above 0 and at most 2^20
 * - `"thin"`: too little gas in a cell; under 1/64 in density it takes no heat, under 2^-20 the gas stops
 * - `"cold"`: the pressure in a cell is under 2^-40
 * - `"strong"`: the pressure would be over 1024 times the lowest in the tube
 * - `"full"`: the whole tube would hold more than 2^32 of energy
 * - `"factor"`: the factor is not a number from 0 to 2
 * - `"fast"`: an atom would be faster than 12, asked only of a factor above 1
 * - `"hot"`: the atoms would hold more energy than 3 an atom, asked only of a factor above 1
 * - `"drift"`: the energy of the atoms moved by more than 1 an atom: they are too fast for the step
 * - `"range"`: a number is too large to hold; no scene is known that stops a gas or atoms so
 * - `"small"`: the solid at the start spans fewer than 8 cells along an axis
 * - `"miss"`: no cell has its centre in the ball, no element of the strip its middle in the stretch, or no cell of the land its middle in the circle
 * - `"limit"`: a cell would be more than 1000 from the melting point, an element or the air more than 1000 from the temperature of bonding, a height or the sea of a land more than 100000 from 0, or its uplift outside 0 to 0.1
 * - `"thick"`: the strip loses heat too fast for its thickness: loss times thickness is over a tenth of a layer's conductivity
 * - `"bent"`: curvature times thickness could pass 1/20 within 1000 of the temperature of bonding
 * - `"coarse"`: an element could turn by more than 1/2 radian within 1000 of the temperature of bonding: use more elements
 * - `"shut"`: no edge of the land is open, so its water could not leave
 * - `"loose"`: creep times the years of a step is over an eighth of the area of a cell: use a shorter step
 * - `"swift"`: erodibility times the years of a step is too large for the water of all cells: use a shorter step
 * - `"stopped"`: the gas or the atoms have stopped, `gasStopped` or `atomsStopped` says why
 * - `"work"`: the gas would take more work than allowed, see `addGasTube`
 * - `"through"`: the slit of the block has to end two arm thicknesses above its lower end at least
 * - `"short"`: the arms of the block would be shorter than six times their thickness
 * - `"weak"`: the arms would break off before the block splits
 * - `"substeps"`: the world has more than 8 substeps, and the block's work is only measured up to 8;
 *   `setSubsteps` throws an `Error` of this name too, once there is a block
 *
 * The ball of a split block has words of its own, below.
 */
export type GasStop = "thin" | "cold" | "full" | "range";
export type GasHeatRefusal = "cell" | "energy" | "thin" | "strong" | "full" | "range" | "stopped" | "work";
export type AtomStop = "drift" | "range";
export type AtomHeatRefusal = "factor" | "fast" | "hot" | "stopped";
export type MeltAddRefusal = "small";
export type MeltWarmRefusal = "miss" | "limit" | "range";
export type StripAddRefusal = "thick" | "bent" | "coarse";
export type StripWarmRefusal = "miss" | "limit" | "range";
export type LandAddRefusal = "shut" | "loose" | "swift";
export type LandChangeRefusal = "miss" | "limit" | "range";
export type SplitAddRefusal = "through" | "short" | "weak" | "substeps";

/**
 * The name of the `Error` that `listSplitBall` throws:
 *
 * - `"short"`, `"weak"`: with this ball the arms would be too short, or would break off
 * - `"mass"`: the ball weighs less than 10^-5 kg or more than 10^4 kg
 * - `"size"`: its radius is over 1 m, or it fits through half the notch's opening
 * - `"bent"`: it would open the arms by more than a tenth of their length
 * - `"closing"`: friction would let it in and bar its way deeper down: take less friction
 * - `"listed"`: the block has a ball already
 * - `"deep"`: it is so deep in the slit that the block would fall apart at once
 * - `"damping"`: this world slows every motion down: make it with `new`
 * - `"range"`: it is more than 4000 km from the block
 */
export type SplitListRefusal = "short" | "weak" | "mass" | "size" | "bent" | "closing" | "listed" | "deep" | "damping" | "range";

/**
 * Where the ball of a split block is, from `splitBallPlace`:
 *
 * - `"free"`: above the block, not touched yet
 * - `"in"`: between the arms, or just above them after they threw it up
 * - `"held"`: friction holds it at rest
 * - `"jammed"`: it stuck at the first touch, since friction is too large for this notch; `"aside"`: so, off the middle
 * - `"off"`: it left the slit along z
 * - `"missed"`: it fell past the block
 * - `"through"`: the block has fallen apart
 */
export type SplitBallPlace = "free" | "in" | "held" | "jammed" | "aside" | "off" | "missed" | "through";

/**
 * Why the end of a drop isn't claimed, from `splitBallOutside`; the first reason stays:
 *
 * - `"fast"`: the ball came faster than the arms can follow without swinging
 * - `"aside"`: it touched off the middle
 * - `"pushed"`: something other than the block and gravity moved it after the first touch
 * - `"substep"`, `"gravity"`: the length of the substep or gravity changed after the first touch
 * - `"balance"`: the block needs hardly more force to split than the ball weighs
 * - `"end"`: it touched so near the lower end that one substep could pass it
 * - `"shut"`: friction closed in the middle of its way
 */
export type SplitOutside = "fast" | "aside" | "pushed" | "substep" | "balance" | "end" | "shut" | "gravity";

/**
 * When a split block refuses a `step`, the `StepError` has the reason as `reason`, the block's
 * participant index as `block` and the ball's body index as `ball`, and the world is as it was before:
 *
 * - `"substep"`: a substep is over 1/240 s or under 10^-5 s
 * - `"coarse"`: the substeps are too long for this block: take more a frame
 * - `"gravity"`: gravity doesn't point straight down, or is over 1000 m/s^2
 * - `"scale"`: the ball's gravity scale isn't 1
 * - `"ball"`: its mass or radius isn't the listed one any more: list it anew
 * - `"deep"`, `"aside"`: it was let go too deep in the slit, or off its middle
 * - `"moved"`: something put it elsewhere, by more than its radius or into the block
 * - `"range"`: it is faster than 1000 m/s or over 4000 km away
 */
export type SplitStepRefusal = "substep" | "coarse" | "gravity" | "scale" | "ball" | "deep" | "aside" | "moved" | "range";
"#;

/// A query refused for a walled SDF collider, as a JS `Error` named
/// `WalledQueryRefusal` with the refusal's text (the collider's index and why its field cannot be read).
fn walled_error(e: crate::world_shape_query::WalledQueryRefusal) -> JsValue {
    let err = js_sys::Error::new(&e.to_string());
    err.set_name("WalledQueryRefusal");
    err.into()
}

/// The cells from one corner up to but not including the other.
#[cfg(feature = "std")]
fn cell_box(lo: [u32; 3], hi: [u32; 3]) -> crate::smoke_plume::CellBox {
    let [lo, hi] = [lo, hi].map(|c| c.map(|n| n as usize));
    crate::smoke_plume::CellBox { lo, hi }
}

/// A step that did not run normally, as a JS `Error` named `StepError` whose
/// message says what was refused and whether the world was written, and when a water film or a
/// split block refused, why and where. A split block's reason is on the error too, as `reason`,
/// `block` and `ball`.
fn step_error(e: &binding_api::StepRefusal) -> JsValue {
    let why = e.film.map(|r| format!(": {r}"));
    let split = e.split.map(|s| format!(": {}", s.refusal.reason));
    let why = why.or(split).unwrap_or_default();
    let err = js_sys::Error::new(&format!(
        "step did not run normally: {}{why} (world written: {})",
        e.error, !e.unchanged
    ));
    err.set_name("StepError");
    if let Some(s) = e.split {
        for (name, value) in [
            ("reason", JsValue::from_str(s.refusal.reason.word())),
            ("block", JsValue::from_f64(s.index as f64)),
            ("ball", JsValue::from_f64(s.body as f64)),
        ] {
            // an error just made takes new properties
            let _ = js_sys::Reflect::set(&err, &JsValue::from_str(name), &value);
        }
    }
    err.into()
}

/// A query hit as `[t, px, py, pz, nx, ny, nz, kind, index, body]` (body -1
/// for none), or an empty array.
fn hit_array(hit: Option<binding_api::QueryHit>) -> Vec<f64> {
    let Some(h) = hit else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(10);
    out.push(h.t);
    out.extend_from_slice(&h.point);
    out.extend_from_slice(&h.normal);
    out.push(f64::from(h.target.0));
    out.push(h.target.1 as f64);
    out.push(h.body.map_or(-1.0, |b| b as f64));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantics_id_is_the_physics_semantics_id() {
        assert_eq!(semantics_id(), crate::PHYSICS_SEMANTICS_ID.to_vec());
        assert_eq!(semantics_id().len(), 32);
    }

    /// A world with a magnet at the origin and a steel-mass ball of material 1 above it, no
    /// gravity; returns (world, ball)
    fn magnet_world() -> (WasmPhysicsWorld, usize) {
        let mut w = WasmPhysicsWorld::with_config(0.0, 0.0, 0.0, 4, 8);
        let ball = w.add_dynamic_body(0.0, 0.06, 0.0, 0.00411);
        assert!(w.set_collision_radius(ball, 0.005));
        assert!(w.set_body_material(ball, 1));
        assert_eq!(
            w.add_magnet(0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.01, 1, 3.0, 1.7e6, 7850.0),
            Some(0)
        );
        (w, ball)
    }

    /// A ball falling onto a resting ball and a plane: each contact in the flat form, with
    /// the speed of the fall.
    #[test]
    fn contact_events_report_bodies_and_static_colliders() {
        let mut w = WasmPhysicsWorld::with_config(0.0, -10.0, 0.0, 4, 8);
        let ball = w.add_dynamic_body(0.0, 2.5, 0.0, 1.0);
        assert!(w.set_collision_radius(ball, 0.5));
        assert_eq!(w.add_static_plane(0.0, 1.0, 0.0, 0.0), Some(0));
        let mut hit = Vec::new();
        for _ in 0..600 {
            w.step(1.0 / 240.0)
                .expect("nothing in this scene is refused");
            hit = w.get_contact_events();
            if !hit.is_empty() {
                break;
            }
        }
        assert_eq!(hit.len(), 10);
        assert_eq!(&hit[..3], &[0.0, -1.0, 3.0]);
        // a fall of 2 m at 10 m/s2 with this binding's damping rate k: y = g/k t - g/k2 (1 -
        // exp(-k t)), v = g/k (1 - exp(-k t)); bisection on t
        let k = -(0.99_f64.ln()) * 60.0;
        let fallen = |t: f64| 10.0 / k * t - 10.0 / (k * k) * (1.0 - (-k * t).exp());
        let (mut low, mut high) = (0.0_f64, 2.0_f64);
        for _ in 0..60 {
            let mid = 0.5 * (low + high);
            if fallen(mid) < 2.0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        let want = 10.0 / k * (1.0 - (-k * low).exp());
        assert!(
            (hit[3] - want).abs() < 0.03 * want,
            "{} against {want}",
            hit[3]
        );
        assert_eq!(hit[8], 1.0);

        let mut w = WasmPhysicsWorld::with_config(0.0, 0.0, 0.0, 4, 8);
        let a = w.add_dynamic_body(0.0, 0.0, 0.0, 1.0);
        let b = w.add_dynamic_body(1.5, 0.0, 0.0, 1.0);
        assert!(w.set_collision_radius(a, 1.0));
        assert!(w.set_collision_radius(b, 1.0));
        w.set_velocity(a, 1.0, 0.0, 0.0);
        w.set_velocity(b, -1.0, 0.0, 0.0);
        w.step(1.0 / 60.0)
            .expect("nothing in this scene is refused");
        let hit = w.get_contact_events();
        assert_eq!(&hit[..3], &[0.0, 1.0, 0.0]);
        assert!((hit[3] - 2.0).abs() < 0.1, "{}", hit[3]);
    }

    /// The wasm call builds the fluid the Rust API builds: every argument has its own value, a
    /// body sinks through it, and 240 steps later both worlds are bit-equal.
    #[test]
    fn buoyancy_zone_call_equals_the_rust_api() {
        let v = |x: f64, y: f64, z: f64| {
            Vec3Fix::new(
                Fix128::from_f64(x),
                Fix128::from_f64(y),
                Fix128::from_f64(z),
            )
        };
        let mut a = WasmPhysicsWorld::with_config(0.0, -1.5, 0.0, 4, 8);
        let ball = a.add_dynamic_body(0.5, 1.0, -0.25, 2.5);
        assert_eq!(
            a.add_buoyancy_zone(-3.0, -4.0, -5.0, 6.0, 7.0, 8.0, 1.25, 1.5, 0.75, 0.3),
            Some(0)
        );
        let mut b = WasmPhysicsWorld::with_config(0.0, -1.5, 0.0, 4, 8);
        b.add_dynamic_body(0.5, 1.0, -0.25, 2.5);
        let zone = crate::buoyancy_zone::BuoyancyZone {
            shape: crate::buoyancy_zone::ZoneShape::Aabb {
                min: v(-3.0, -4.0, -5.0),
                max: v(6.0, 7.0, 8.0),
            },
            density_kg_m3: Fix128::from_f64(1.25),
            gravity: Fix128::from_f64(1.5),
            drag_linear: Fix128::from_f64(0.75),
            drag_quadratic: Fix128::from_f64(0.3),
        };
        b.inner
            .add_participant(Box::new(
                crate::buoyancy_zone::BuoyancyZoneParticipant::new(zone),
            ))
            .expect("register");
        for _ in 0..240 {
            a.step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
            b.step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
        }
        assert_eq!(a.inner.bodies[ball].position, b.inner.bodies[ball].position);
        assert_eq!(a.inner.bodies[ball].velocity, b.inner.bodies[ball].velocity);
        assert_eq!(a.snapshot_world(), b.snapshot_world());
    }

    /// Every argument the binding checks is refused alone, and a refusal registers nothing.
    #[test]
    fn a_bad_buoyancy_zone_is_refused() {
        let good = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5];
        let call = |w: &mut WasmPhysicsWorld, p: &[f64; 10]| {
            w.add_buoyancy_zone(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9])
        };
        let mut w = WasmPhysicsWorld::with_config(0.0, 0.0, 0.0, 4, 8);
        let bad: &[(usize, f64)] = &[
            (0, f64::NAN),
            (0, 2.0), // inside out on x
            (1, 2.0), // inside out on y
            (2, 2.0), // inside out on z
            (5, f64::INFINITY),
            (6, 0.0),
            (6, 1e-300),
            (7, 0.0),
            (7, 1e-300),
            (8, -1.0),
            (9, -1.0),
        ];
        for &(i, value) in bad {
            let mut p = good;
            p[i] = value;
            assert_eq!(call(&mut w, &p), None, "argument {i} = {value}");
        }
        // past the range of Fix128, on every argument and on either side
        for i in 0..good.len() {
            for value in [1e19, 1e30, f64::MAX, -1e19, -1e30, f64::MIN] {
                let mut p = good;
                p[i] = value;
                assert_eq!(call(&mut w, &p), None, "argument {i} = {value}");
            }
        }
        assert_eq!(w.inner.participant_kinds().len(), 0);
        assert_eq!(call(&mut w, &good), Some(0));
    }

    /// The wasm call builds the zone the Rust API builds: every argument has its own value, the
    /// wind blows off the axes with a gust running, and 240 steps later both worlds are bit-equal.
    #[test]
    fn wind_zone_call_equals_the_rust_api() {
        let v = |x: f64, y: f64, z: f64| {
            Vec3Fix::new(
                Fix128::from_f64(x),
                Fix128::from_f64(y),
                Fix128::from_f64(z),
            )
        };
        let mut a = WasmPhysicsWorld::with_config(0.0, -1.5, 0.0, 4, 8);
        let ball = a.add_dynamic_body(0.5, 1.0, -0.25, 2.5);
        assert_eq!(
            a.add_wind_zone(
                -3.0, -4.0, -5.0, 6.0, 7.0, 8.0, 1.0, 2.0, -2.0, 4.0, 1.5, 0.75, 1.25, 0.8, 0.6
            ),
            Some(0)
        );
        let mut b = WasmPhysicsWorld::with_config(0.0, -1.5, 0.0, 4, 8);
        b.add_dynamic_body(0.5, 1.0, -0.25, 2.5);
        let zone = crate::wind_zone::WindZone {
            shape: crate::buoyancy_zone::ZoneShape::Aabb {
                min: v(-3.0, -4.0, -5.0),
                max: v(6.0, 7.0, 8.0),
            },
            air_density_kg_m3: Fix128::from_f64(1.25),
            direction: v(1.0, 2.0, -2.0).try_normalize().expect("direction"),
            base_speed_m_s: Fix128::from_f64(4.0),
            turbulence_amplitude: Fix128::from_f64(1.5),
            gust_frequency_hz: Fix128::from_f64(0.75),
            drag_coefficient: Fix128::from_f64(0.8),
            reference_area_m2: Fix128::from_f64(0.6),
        };
        b.inner
            .add_participant(Box::new(crate::wind_zone::WindZoneParticipant::new(zone)))
            .expect("register");
        for _ in 0..240 {
            a.step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
            b.step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
        }
        assert_eq!(a.inner.bodies[ball].position, b.inner.bodies[ball].position);
        assert_eq!(a.inner.bodies[ball].velocity, b.inner.bodies[ball].velocity);
        assert_eq!(a.snapshot_world(), b.snapshot_world());
    }

    /// Every argument the binding checks is refused alone, and a refusal registers nothing.
    /// oracle: the wasm call builds the rope the Rust API builds, bit for bit after 60 frames,
    /// and past the range of Fix128 every float argument is refused.
    #[test]
    fn rope_call_equals_the_rust_api_and_refuses_bad_values() {
        let mut a = WasmPhysicsWorld::with_config(0.0, -10.0, 0.0, 4, 8);
        let ball = a.add_dynamic_body(1.0, -1.0, 0.0, 2.0);
        let index = a.add_rope(
            &[0.0, 0.0, 0.0],
            &[1.0, -1.0, 0.0],
            4,
            0.5,
            0.99,
            None,
            &[],
            Some(ball as u32),
            &[0.0, 0.0, 0.0],
        );
        assert_eq!(index, Some(0));
        let fx = Fix128::from_f64;
        let v3 = |x, y, z| Vec3Fix::new(fx(x), fx(y), fx(z));
        let mut b = PhysicsWorld::new(a.inner.config);
        let body = b.add_body(RigidBody::new_dynamic(v3(1.0, -1.0, 0.0), fx(2.0)));
        let length = v3(1.0, -1.0, 0.0).length();
        let mut rope =
            crate::rope::Rope::new(Vec3Fix::ZERO, v3(1.0, -1.0, 0.0), 4, fx(0.5) / length);
        rope.config.damping = fx(0.99);
        let anchors = vec![crate::rope_participant::RopeAnchor {
            particle: 4,
            body,
            local_anchor: Vec3Fix::ZERO,
        }];
        let resident = crate::rope_participant::RopeParticipant::new(rope, anchors).unwrap();
        b.add_participant(Box::new(resident)).unwrap();
        for _ in 0..60 {
            a.step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
            b.step(fx(1.0 / 60.0))
                .expect("nothing in this scene is refused");
        }
        assert_eq!(a.inner.snapshot_world(), b.snapshot_world());
        assert_eq!(a.rope_positions(0).unwrap().len(), 15);
        assert_eq!(a.rope_positions(1), None);

        let o = [0.0, 0.0, 0.0];
        let x = [1.0, 0.0, 0.0];
        let mut w = WasmPhysicsWorld::with_config(0.0, -10.0, 0.0, 4, 8);
        for value in [1e19, 1e30, f64::MAX, -1e19, -1e30, f64::MIN, f64::NAN] {
            let high = [value, 0.0, 0.0];
            let mut add = |s: &[f64], e: &[f64], m: f64, d: f64| {
                w.add_rope(s, e, 2, m, d, None, &[], None, &[])
            };
            assert_eq!(add(&high, &x, 1.0, 1.0), None, "start {value}");
            assert_eq!(add(&o, &high, 1.0, 1.0), None, "end {value}");
            assert_eq!(add(&o, &x, value, 1.0), None, "mass {value}");
            assert_eq!(add(&o, &x, 1.0, value), None, "damping {value}");
        }
        assert_eq!(w.add_rope(&o, &o, 2, 1.0, 1.0, None, &[], None, &[]), None);
        assert_eq!(w.add_rope(&o, &x, 0, 1.0, 1.0, None, &[], None, &[]), None);
        assert_eq!(
            w.add_rope(&o, &x, 1025, 1.0, 1.0, None, &[], None, &[]),
            None
        );
        assert_eq!(
            w.add_rope(&o, &x, 2, 1.0, 1.0, Some(9), &o, None, &[]),
            None
        );
        assert_eq!(
            w.add_rope(&o, &x, 2, 1.0, 1.0, None, &[], None, &[]),
            Some(0)
        );
    }

    #[test]
    fn a_bad_wind_zone_is_refused() {
        let good = [
            -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 2.0, 0.5, 1.0, 1.0, 1.0, 1.0,
        ];
        let call = |w: &mut WasmPhysicsWorld, p: &[f64; 15]| {
            w.add_wind_zone(
                p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12],
                p[13], p[14],
            )
        };
        let mut w = WasmPhysicsWorld::with_config(0.0, 0.0, 0.0, 4, 8);
        let bad: &[(usize, f64)] = &[
            (0, f64::NAN),
            (0, 2.0), // inside out on x
            (1, 2.0), // inside out on y
            (2, 2.0), // inside out on z
            (5, f64::INFINITY),
            (6, f64::NAN),
            (9, -1.0),
            (10, -1.0),
            (11, -1.0),
            (12, 0.0),
            (12, 1e-300),
            (13, 0.0),
            (14, 0.0),
        ];
        for &(i, value) in bad {
            let mut p = good;
            p[i] = value;
            assert_eq!(call(&mut w, &p), None, "argument {i} = {value}");
        }
        // past the range of Fix128, on every argument and on either side
        for i in 0..good.len() {
            for value in [1e19, 1e30, f64::MAX, -1e19, -1e30, f64::MIN] {
                let mut p = good;
                p[i] = value;
                assert_eq!(call(&mut w, &p), None, "argument {i} = {value}");
            }
        }
        let mut zero = good;
        zero[6] = 0.0;
        assert_eq!(call(&mut w, &zero), None, "zero direction");
        assert_eq!(call(&mut w, &good), Some(0), "nothing registered before it");
    }

    /// The wasm calls build the world the Rust API builds: a registered material with friction and
    /// restitution of different values, a ball of it rolling into a resting ball, and a magnet
    /// with a different value for every argument; 120 steps later both are bit-equal (a swapped
    /// argument would differ, the hit makes the material's values matter).
    #[test]
    fn material_and_magnet_calls_equal_the_rust_api() {
        let scene = |w: &mut WasmPhysicsWorld| {
            let a = w
                .add_shaped_body(3, 0.2, 0.2, 0.2, 7800.0, 0.0, 0.0, 0.0)
                .unwrap() as usize;
            let b = w
                .add_shaped_body(3, 0.2, 0.2, 0.2, 7800.0, 0.9, 0.05, 0.0)
                .unwrap() as usize;
            w.set_velocity(a, 1.5, 0.0, 0.0);
            (a, b)
        };
        let mut c = WasmPhysicsWorld::with_config(0.0, 0.0, 0.0, 4, 8);
        let (a, _) = scene(&mut c);
        let m = c.register_material(0.7, 0.4).unwrap();
        assert!(c.set_body_material(a, m));
        assert_eq!(
            c.add_magnet(1.6, 0.3, 0.1, 0.2, 900.0, 0.3, 0.15, m, 2.5, 1.2e6, 7700.0),
            Some(0)
        );

        let mut r = WasmPhysicsWorld::with_config(0.0, 0.0, 0.0, 4, 8);
        let (ra, _) = scene(&mut r);
        let fx = Fix128::from_f64;
        let v = |x: f64, y: f64, z: f64| Vec3Fix::new(fx(x), fx(y), fx(z));
        let rm = r
            .inner
            .material_table
            .register(crate::material::PhysicsMaterial::new(0, fx(0.7), fx(0.4)));
        r.inner.set_body_material(ra, rm);
        r.inner
            .add_force_field(crate::force::ForceFieldInstance::new(
                crate::force::ForceField::InducedDipole {
                    position: v(1.6, 0.3, 0.1),
                    moment: v(0.2, 900.0, 0.3),
                    radius: fx(0.15),
                    material: rm,
                    response: crate::electromagnetic::MagneticResponse {
                        chi_eff: fx(2.5),
                        saturation_magnetization: fx(1.2e6),
                    },
                    density: fx(7700.0),
                },
            ));
        for _ in 0..120 {
            c.step(1.0 / 120.0)
                .expect("nothing in this scene is refused");
            r.step(1.0 / 120.0)
                .expect("nothing in this scene is refused");
        }
        assert_eq!(c.get_positions(), r.get_positions());
        assert_eq!(c.get_velocities(), r.get_velocities());
        // the hit happened: the resting ball moves
        assert!(c.get_velocities()[3] > 0.0, "{:?}", c.get_velocities());
    }

    /// A magnet survives the snapshot: a run saved at step 30, run on, restored and run again
    /// ends bit for bit where it did; the ball is pulled toward the magnet. Bad values give `None`.
    #[test]
    fn magnet_pulls_and_survives_save_and_restore() {
        let (mut a, ball) = magnet_world();
        for _ in 0..30 {
            a.step(1.0 / 120.0)
                .expect("nothing in this scene is refused");
        }
        let saved = a.serialize_state();
        for _ in 0..30 {
            a.step(1.0 / 120.0)
                .expect("nothing in this scene is refused");
        }
        let straight = a.get_positions();
        assert!(a.deserialize_state(&saved));
        for _ in 0..30 {
            a.step(1.0 / 120.0)
                .expect("nothing in this scene is refused");
        }
        assert_eq!(a.get_positions(), straight);
        assert!(a.get_positions()[ball * 3 + 1] < 0.06);
        assert_eq!(
            a.add_magnet(0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1, 3.0, 1.7e6, 7850.0),
            None
        );
        assert_eq!(
            a.add_magnet(
                f64::NAN,
                0.0,
                0.0,
                0.0,
                0.5,
                0.0,
                0.01,
                1,
                3.0,
                1.7e6,
                7850.0
            ),
            None
        );
        assert_eq!(
            a.add_magnet(0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.01, 1, 2.0, 1.7e6, 7850.0),
            None
        );
        assert!(!a.set_body_material(ball, 70_000));
        assert!(!a.set_body_material(99, 1));
    }

    #[test]
    fn test_world_creation() {
        let world = WasmPhysicsWorld::new();
        assert_eq!(world.body_count(), 0);
    }

    #[test]
    fn test_world_with_config() {
        let world = WasmPhysicsWorld::with_config(0.0, -9.81, 0.0, 4, 8);
        assert_eq!(world.body_count(), 0);
    }

    #[test]
    fn test_add_bodies() {
        let mut world = WasmPhysicsWorld::new();
        let d = world.add_dynamic_body(0.0, 10.0, 0.0, 1.0);
        let s = world.add_static_body(0.0, 0.0, 0.0);
        let k = world.add_kinematic_body(5.0, 0.0, 0.0);
        assert_eq!(d, 0);
        assert_eq!(s, 1);
        assert_eq!(k, 2);
        assert_eq!(world.body_count(), 3);
    }

    #[test]
    fn test_body_type() {
        let mut world = WasmPhysicsWorld::new();
        world.add_dynamic_body(0.0, 0.0, 0.0, 1.0);
        world.add_static_body(0.0, 0.0, 0.0);
        world.add_kinematic_body(0.0, 0.0, 0.0);
        assert_eq!(world.get_body_type(0), BodyType::Dynamic as u8);
        assert_eq!(world.get_body_type(1), BodyType::Static as u8);
        assert_eq!(world.get_body_type(2), BodyType::Kinematic as u8);
        assert_eq!(world.get_body_type(999), 255);
    }

    #[test]
    fn test_step_gravity() {
        let mut world = WasmPhysicsWorld::new();
        world.add_dynamic_body(0.0, 10.0, 0.0, 1.0);

        for _ in 0..60 {
            world
                .step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
        }

        let positions = world.get_positions();
        assert!(positions[1] < 10.0, "Body should fall, y={}", positions[1]);
    }

    #[test]
    fn test_batch_getters() {
        let mut world = WasmPhysicsWorld::new();
        world.add_static_body(1.0, 2.0, 3.0);
        world.add_static_body(4.0, 5.0, 6.0);

        let pos = world.get_positions();
        assert_eq!(pos.len(), 6);
        assert!((pos[0] - 1.0).abs() < 1e-10);
        assert!((pos[4] - 5.0).abs() < 1e-10);

        let vel = world.get_velocities();
        assert_eq!(vel.len(), 6);

        let rot = world.get_rotations();
        assert_eq!(rot.len(), 8); // 2 bodies * 4 quat components

        let states = world.get_states();
        assert_eq!(states.len(), 20); // 2 bodies * 10 values
    }

    #[test]
    fn test_set_position_velocity() {
        let mut world = WasmPhysicsWorld::new();
        world.set_gravity(0.0, 0.0, 0.0);
        world.add_dynamic_body(0.0, 0.0, 0.0, 1.0);

        world.set_position(0, 5.0, 6.0, 7.0);
        let pos = world.get_positions();
        assert!((pos[0] - 5.0).abs() < 1e-10);
        assert!((pos[1] - 6.0).abs() < 1e-10);

        world.set_velocity(0, 1.0, 0.0, 0.0);
        let vel = world.get_velocities();
        assert!((vel[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_state_serialization() {
        let mut world = WasmPhysicsWorld::new();
        world.add_dynamic_body(0.0, 10.0, 0.0, 1.0);

        for _ in 0..30 {
            world
                .step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
        }

        let state = world.serialize_state();
        assert!(!state.is_empty());

        for _ in 0..30 {
            world
                .step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
        }
        let pos_after = world.get_positions();

        world.deserialize_state(&state);
        for _ in 0..30 {
            world
                .step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
        }
        let pos_restored = world.get_positions();

        assert!(
            (pos_after[1] - pos_restored[1]).abs() < 1e-10,
            "State restore should be deterministic"
        );
    }

    #[test]
    fn test_impulse_batch() {
        let mut world = WasmPhysicsWorld::new();
        world.set_gravity(0.0, 0.0, 0.0);
        world.add_dynamic_body(0.0, 0.0, 0.0, 1.0);

        world.apply_impulses_batch(&[0.0, 10.0, 0.0, 0.0]);
        world
            .step(1.0 / 60.0)
            .expect("nothing in this scene is refused");

        let pos = world.get_positions();
        assert!(pos[0] > 0.0, "Impulse should move body, x={}", pos[0]);
    }

    #[test]
    fn test_raycast_miss() {
        let mut world = WasmPhysicsWorld::new();
        world.add_static_body(100.0, 0.0, 0.0);

        // Ray pointing away from body
        let result = world.raycast(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 1.0);
        assert!(result.is_empty(), "Should miss body at x=100");
    }

    /// oracle: the WebAssembly calls do what the Rust API calls with the
    /// same values do — the worlds stay bit-identical through 30 steps.
    #[test]
    fn binding_calls_match_the_rust_api_bit_for_bit() {
        use crate::plane_collider::PlaneCollider;
        use crate::shape::Shape;
        use crate::static_collider::StaticCollider;
        let f = Fix128::from_f64;
        let mut w = WasmPhysicsWorld::new();
        let mut r = PhysicsWorld::new(PhysicsConfig::default());
        w.add_static_body(0.0, 0.0, 0.0);
        w.add_dynamic_body(2.0, 0.0, 0.0, 1.0);
        r.add_body(RigidBody::new_static(Vec3Fix::ZERO));
        r.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(2, 0, 0),
            Fix128::ONE,
        ));

        assert!(w.set_collision_radius(1, 0.5));
        r.set_body_collision_radius(1, f(0.5));
        assert_eq!(
            w.add_shaped_body(0, 0.5, 0.5, 0.5, 2.0, 5.0, 3.0, 0.0),
            Some(2)
        );
        let cube = Shape::Box {
            half_extents: Vec3Fix::new(f(0.5), f(0.5), f(0.5)),
        };
        r.add_shaped_body(&cube, f(2.0), Vec3Fix::from_int(5, 3, 0))
            .unwrap();
        assert_eq!(w.add_static_plane(0.0, 2.0, 0.0, -1.0), Some(0));
        r.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
            Vec3Fix::UNIT_Y,
            -Fix128::ONE,
        )));
        assert_eq!(
            w.add_ball_joint(0, 1, &[0.0, 0.0, 0.0, -2.0, 0.0, 0.0]),
            Some(0)
        );
        r.add_joint(Joint::Ball(BallJoint::new(
            0,
            1,
            Vec3Fix::ZERO,
            Vec3Fix::from_int(-2, 0, 0),
        )));
        assert_eq!(w.add_spring_joint(1, 2, &[0.0; 6], 3.0, 50.0, 0.5), Some(1));
        r.add_joint(Joint::Spring(SpringJoint::new(
            1,
            2,
            Vec3Fix::ZERO,
            Vec3Fix::ZERO,
            f(3.0),
            f(50.0),
            f(0.5),
        )));
        assert_eq!((w.joint_count(), w.static_collider_count()), (2, 1));

        for _ in 0..30 {
            w.step(1.0 / 60.0)
                .expect("nothing in this scene is refused");
            r.step(Fix128::from_ratio(1, 60))
                .expect("nothing in this scene is refused");
        }
        for (a, b) in w.inner.bodies.iter().zip(&r.bodies) {
            assert_eq!(
                (a.position, a.velocity, a.rotation),
                (b.position, b.velocity, b.rotation)
            );
        }
        assert_eq!(w.inner.joints, r.joints);
    }

    /// Refused arguments return `None` / `false` and leave the world as it was.
    #[test]
    fn binding_calls_refuse_bad_arguments_without_touching_the_world() {
        let mut w = WasmPhysicsWorld::new();
        w.add_static_body(0.0, 0.0, 0.0);
        w.add_dynamic_body(2.0, 0.0, 0.0, 1.0);
        assert!(!w.set_collision_radius(1, 0.0));
        assert!(!w.set_collision_radius(9, 1.0));
        assert!(!w.clear_collision_radius(9));
        assert_eq!(
            w.add_shaped_body(9, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            None
        );
        assert_eq!(
            w.add_shaped_body(0, 1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0),
            None
        );
        assert!(
            !w.set_body_shape(1, 5, 1.0, 2.0, 0.0),
            "torus minor >= major"
        );
        assert_eq!(w.add_static_plane(0.0, 0.0, 0.0, 0.0), None);
        assert_eq!(
            w.add_static_heightfield(&[0.0; 3], 2, 2, 1.0, 0.0, 0.0, 0.0),
            None
        );
        assert_eq!(w.add_static_trimesh(&[0.0; 9], &[0, 1, 3]), None);
        assert!(!w.remove_static_collider(0));
        assert_eq!(w.add_ball_joint(1, 1, &[0.0; 6]), None, "self joint");
        assert_eq!(
            w.add_ball_joint(0, 1, &[0.0; 5]),
            None,
            "five anchor values"
        );
        assert_eq!(
            w.add_hinge_joint(0, 1, &[0.0; 6], &[0.0; 6]),
            None,
            "zero axes"
        );
        assert_eq!(
            w.add_fixed_joint(0, 1, &[0.0; 6], &[0.0; 4]),
            None,
            "zero rotation"
        );
        assert_eq!(
            w.add_slider_joint(0, 1, &[0.0, 0.0, 0.0], &[0.0; 6]),
            None,
            "zero axis"
        );
        assert_eq!(
            w.add_spring_joint(0, 1, &[0.0; 6], 1.0, 0.0, 0.0),
            None,
            "stiffness 0"
        );
        assert!(!w.remove_joint(0));
        assert_eq!(
            (w.body_count(), w.joint_count(), w.static_collider_count()),
            (2, 0, 0)
        );
    }

    // ------------------------------------------------------------------
    // World queries and body observation
    // ------------------------------------------------------------------

    /// A static body of collision radius 1 at (0, 0, 10), a dynamic body of
    /// radius 1 at (0, 0, 20) and the static plane y = -2, through the
    /// binding and through the Rust API.
    fn query_twins() -> (WasmPhysicsWorld, PhysicsWorld) {
        use crate::plane_collider::PlaneCollider;
        use crate::static_collider::StaticCollider;
        let f = Fix128::from_f64;
        let mut w = WasmPhysicsWorld::new();
        assert_eq!(w.add_static_body(0.0, 0.0, 10.0), 0);
        assert_eq!(w.add_dynamic_body(0.0, 0.0, 20.0, 1.0), 1);
        assert!(w.set_collision_radius(0, 1.0));
        assert!(w.set_collision_radius(1, 1.0));
        assert_eq!(w.add_static_plane(0.0, 1.0, 0.0, -2.0), Some(0));
        let mut r = PhysicsWorld::new(PhysicsConfig::default());
        r.add_body(RigidBody::new_static(Vec3Fix::new(f(0.0), f(0.0), f(10.0))));
        r.add_body(RigidBody::new_dynamic(
            Vec3Fix::new(f(0.0), f(0.0), f(20.0)),
            Fix128::ONE,
        ));
        r.set_body_collision_radius(0, Fix128::ONE);
        r.set_body_collision_radius(1, Fix128::ONE);
        r.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
            Vec3Fix::UNIT_Y,
            f(-2.0),
        )));
        (w, r)
    }

    /// `[t, point, normal, kind, index, body]` of a Rust hit, every Fix128
    /// through `to_f64` (the binding must equal it exactly).
    fn expected(t: Fix128, p: Vec3Fix, n: Vec3Fix, kind: f64, index: f64, body: f64) -> Vec<f64> {
        vec![
            t.to_f64(),
            p.x.to_f64(),
            p.y.to_f64(),
            p.z.to_f64(),
            n.x.to_f64(),
            n.y.to_f64(),
            n.z.to_f64(),
            kind,
            index,
            body,
        ]
    }

    fn near(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-12, "{a:?} vs {b:?}");
        }
    }

    /// oracle: castRay / castSphere / castCapsule / overlapSphere return the
    /// Rust API's answer on the same scene, and it is the closed form (ray to
    /// a sphere of radius 1 at distance 10: t = 9; a radius 0.5 sphere or
    /// capsule: t = 8.5; the plane y = -2 straight down: t = 2).
    // covers: COV-ENGINE-070
    #[test]
    fn query_calls_match_the_rust_api_and_the_closed_form() {
        use crate::shape_raycast::{RayFilter, RayTarget};
        let f = Fix128::from_f64;
        let vf = |x, y, z| Vec3Fix::new(f(x), f(y), f(z));
        let (w, r) = query_twins();
        let flt = RayFilter::default();
        let o = [0.0, 0.0, 0.0];
        let pz = [0.0, 0.0, 1.0];

        let got = w
            .cast_ray(&o, &pz, 100.0, None)
            .expect("no SDF collider in this world has walls");
        let h = r
            .cast_ray(Vec3Fix::ZERO, Vec3Fix::UNIT_Z, f(100.0), &flt)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(got, expected(h.t, h.point, h.normal, 0.0, 0.0, 0.0));
        near(&got, &[9.0, 0.0, 0.0, 9.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]);

        // off-axis ray from (0.25, 0.5, 0): lateral d^2 = 0.3125, so
        // t = 10 - sqrt(1 - d^2) and the normal is hit - centre
        let got = w
            .cast_ray(&[0.25, 0.5, 0.0], &pz, 100.0, None)
            .expect("no SDF collider in this world has walls");
        let h = r
            .cast_ray(vf(0.25, 0.5, 0.0), Vec3Fix::UNIT_Z, f(100.0), &flt)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(got, expected(h.t, h.point, h.normal, 0.0, 0.0, 0.0));
        let tc = 10.0 - 0.6875f64.sqrt();
        near(
            &got,
            &[tc, 0.25, 0.5, tc, 0.25, 0.5, tc - 10.0, 0.0, 0.0, 0.0],
        );

        let got = w
            .cast_ray(&o, &pz, 100.0, Some(0))
            .expect("no SDF collider in this world has walls");
        let h = r
            .cast_ray(
                Vec3Fix::ZERO,
                Vec3Fix::UNIT_Z,
                f(100.0),
                &flt.excluding_body(0),
            )
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(got, expected(h.t, h.point, h.normal, 0.0, 1.0, 1.0));
        near(&got[..1], &[19.0]);

        let got = w
            .cast_ray(&o, &[0.0, -3.0, 0.0], 10.0, None)
            .expect("no SDF collider in this world has walls");
        let h = r
            .cast_ray(Vec3Fix::ZERO, vf(0.0, -3.0, 0.0), f(10.0), &flt)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(got, expected(h.t, h.point, h.normal, 1.0, 0.0, -1.0));
        near(&got, &[2.0, 0.0, -2.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0]);

        assert!(w
            .cast_ray(&o, &[1.0, 0.0, 0.0], 100.0, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());

        let got = w
            .cast_sphere(&o, 0.5, &pz, 100.0, None)
            .expect("no SDF collider in this world has walls");
        let h = r
            .cast_sphere(Vec3Fix::ZERO, f(0.5), Vec3Fix::UNIT_Z, f(100.0), &flt)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(got, expected(h.t, h.point, h.normal, 0.0, 0.0, 0.0));
        near(&got, &[8.5, 0.0, 0.0, 9.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]);

        let got = w
            .cast_capsule(&[-1.0, 0.0, 0.0], &[1.0, 0.0, 0.0], 0.5, &pz, 100.0, None)
            .expect("no SDF collider in this world has walls");
        let h = r
            .cast_capsule(
                vf(-1.0, 0.0, 0.0),
                vf(1.0, 0.0, 0.0),
                f(0.5),
                Vec3Fix::UNIT_Z,
                f(100.0),
                &flt,
            )
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(got, expected(h.t, h.point, h.normal, 0.0, 0.0, 0.0));
        near(&got, &[8.5, 0.0, 0.0, 9.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]);

        // centre (0, -1.2, 10), radius 1: body 0 (distance 1.2 < 2) and the
        // plane (distance 0.8 < 1)
        assert_eq!(
            r.overlap_sphere(vf(0.0, -1.2, 10.0), Fix128::ONE, &flt)
                .expect("no SDF collider in this world has walls"),
            vec![RayTarget::Body(0), RayTarget::StaticCollider(0)]
        );
        assert_eq!(
            w.overlap_sphere(&[0.0, -1.2, 10.0], 1.0, None)
                .expect("no SDF collider in this world has walls"),
            vec![0.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(
            w.overlap_sphere(&[0.0, -1.2, 10.0], 1.0, Some(0))
                .expect("no SDF collider in this world has walls"),
            vec![1.0, 0.0]
        );
    }

    /// oracle: observeBody is the Rust observation through `to_f64`, before
    /// and after a step.
    #[test]
    fn observe_body_matches_the_rust_api() {
        let (mut w, mut r) = query_twins();
        w.set_velocity(1, 1.0, 2.0, 3.0);
        r.bodies[1].velocity = Vec3Fix::new(
            Fix128::from_f64(1.0),
            Fix128::from_f64(2.0),
            Fix128::from_f64(3.0),
        );
        assert_eq!(
            w.observe_body(1),
            vec![0.0, 0.0, 20.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        w.step(1.0 / 60.0)
            .expect("nothing in this scene is refused");
        r.step(Fix128::from_f64(1.0 / 60.0))
            .expect("nothing in this scene is refused");
        for i in 0..2 {
            let o = r.observe_body(i).unwrap();
            let b = |x: bool| if x { 1.0 } else { 0.0 };
            assert_eq!(
                w.observe_body(i),
                vec![
                    o.position.x.to_f64(),
                    o.position.y.to_f64(),
                    o.position.z.to_f64(),
                    o.velocity.x.to_f64(),
                    o.velocity.y.to_f64(),
                    o.velocity.z.to_f64(),
                    o.rotation.x.to_f64(),
                    o.rotation.y.to_f64(),
                    o.rotation.z.to_f64(),
                    o.rotation.w.to_f64(),
                    o.angular_velocity.x.to_f64(),
                    o.angular_velocity.y.to_f64(),
                    o.angular_velocity.z.to_f64(),
                    b(o.sleeping),
                    b(o.in_contact),
                ]
            );
        }
    }

    /// oracle: degenerate queries give an empty array (zero direction,
    /// negative radius, max_t <= 0 as the Rust API; non-finite values, a
    /// vector that is not 3 values, an exclude index that is not a body, an
    /// unknown body to observe refused) and an empty world answers nothing.
    #[test]
    fn query_calls_refuse_degenerate_arguments() {
        let (w, _) = query_twins();
        let o = [0.0, 0.0, 0.0];
        let pz = [0.0, 0.0, 1.0];
        let nan = f64::NAN;
        assert!(
            w.cast_ray(&o, &o, 100.0, None)
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "zero dir"
        );
        assert!(
            w.cast_ray(&o, &pz, 0.0, None)
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "max_t 0"
        );
        assert!(
            w.cast_ray(&o, &pz, nan, None)
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "max_t nan"
        );
        assert!(w
            .cast_ray(&[nan, 0.0, 0.0], &pz, 100.0, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(
            w.cast_ray(&[0.0, 0.0], &pz, 100.0, None)
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "2 values"
        );
        assert!(
            w.cast_ray(&o, &pz, 100.0, Some(2))
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "exclude 2"
        );
        assert!(
            w.cast_sphere(&o, -0.5, &pz, 100.0, None)
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "r < 0"
        );
        assert!(w
            .cast_sphere(&o, nan, &pz, 100.0, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(
            w.cast_sphere(&o, 0.5, &o, 100.0, None)
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "zero dir"
        );
        let (a, b) = ([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!(w
            .cast_capsule(&a, &b, -0.5, &pz, 100.0, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(w
            .cast_capsule(&a, &b, 0.5, &o, 100.0, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(w
            .cast_capsule(&a, &b, 0.5, &pz, 100.0, Some(9))
            .expect("no SDF collider in this world has walls")
            .is_empty());
        let c = [0.0, -1.2, 10.0];
        assert!(
            w.overlap_sphere(&c, -1.0, None)
                .expect("no SDF collider in this world has walls")
                .is_empty(),
            "r < 0"
        );
        assert!(w
            .overlap_sphere(&c, nan, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(w
            .overlap_sphere(&c, 1.0, Some(5))
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(w.observe_body(2).is_empty());

        let empty = WasmPhysicsWorld::new();
        assert!(empty
            .cast_ray(&o, &pz, 100.0, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(empty
            .overlap_sphere(&o, 1.0, None)
            .expect("no SDF collider in this world has walls")
            .is_empty());
        assert!(empty.observe_body(0).is_empty());
    }
}

/// What was done to a world, as bytes the host writes ([`crate::input_log::InputLog`]).
#[wasm_bindgen]
#[derive(Default)]
pub struct WasmInputLog {
    inner: crate::input_log::InputLog<Vec<u8>>,
}

#[wasm_bindgen]
impl WasmInputLog {
    /// An empty log.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// What happened at `step`. `false` for a step before the last.
    pub fn record(&mut self, step: f64, input: &[u8]) -> bool {
        if !(step.is_finite()
            && step >= 0.0
            && step.fract() == 0.0
            && step <= 9_007_199_254_740_991.0)
        {
            return false;
        }
        self.inner.record(step as u64, input.to_vec()).is_ok()
    }

    /// How many entries.
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> u32 {
        self.inner.entries().len() as u32
    }

    /// The step of entry `i`.
    #[wasm_bindgen(js_name = "stepAt")]
    pub fn step_at(&self, i: u32) -> Option<f64> {
        self.inner.entries().get(i as usize).map(|e| e.0 as f64)
    }

    /// The bytes of entry `i`.
    #[wasm_bindgen(js_name = "inputAt")]
    pub fn input_at(&self, i: u32) -> Option<Vec<u8>> {
        self.inner.entries().get(i as usize).map(|e| e.1.clone())
    }

    /// The log as a code, with the first bytes of the digest it reaches (32 bytes). `undefined` for another length.
    #[wasm_bindgen(js_name = "toCode")]
    pub fn to_code(&self, digest: &[u8]) -> Option<String> {
        let digest: &[u8; 32] = digest.try_into().ok()?;
        Some(self.inner.to_code(digest))
    }

    /// A code back into a log. `undefined` when it is not a code.
    #[wasm_bindgen(js_name = "fromCode")]
    pub fn from_code(code: &str) -> Option<WasmInputLog> {
        let (_, inner) = crate::input_log::InputLog::from_code(code).ok()?;
        Some(Self { inner })
    }

    /// The digest's first four bytes a code says it reaches. `undefined` when it is not a code.
    #[wasm_bindgen(js_name = "codeHead")]
    pub fn code_head(code: &str) -> Option<Vec<u8>> {
        let (head, _) = crate::input_log::InputLog::<Vec<u8>>::from_code(code).ok()?;
        Some(head.to_vec())
    }
}
