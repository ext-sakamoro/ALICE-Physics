//! C Foreign Function Interface for ALICE-Physics
//!
//! Provides a C-compatible API for Unity, Unreal Engine, and other
//! game engines to use the deterministic physics simulation.
//!
//! # Safety
//!
//! All functions that take raw pointers require valid, non-null pointers.
//! The caller is responsible for proper lifecycle management (create/destroy pairs).
//!
//! Author: Moroya Sakamoto

use crate::binding_api;
use crate::joint::{BallJoint, FixedJoint, HingeJoint, Joint, SliderJoint, SpringJoint};
use crate::math::{Fix128, QuatFix, Vec3Fix};
use crate::solver::{PhysicsWorld, RigidBody, SolverConfig};

// ============================================================================
// Panic isolation (1.2.0)
// ============================================================================

/// Message of the most recent panic caught at the FFI boundary on this
/// thread; read with [`alice_physics_last_error`], cleared with
/// [`alice_physics_clear_last_error`].
///
/// A panic that reaches an `extern "C"` frame aborts the process on Rust
/// 1.81+ and takes the host (Unity, Unreal, a Python interpreter) down with
/// it. Every exported function therefore runs its body through
/// [`ffi_guard`]: a panic is caught inside the function, its message stored
/// here, and the function returns its documented sentinel (`0`, `u32::MAX`,
/// null). Before 1.2.0 only `alice_physics_world_step` / `_step_n` were
/// guarded (31 exported functions, 29 raw).
mod guard {
    use crate::solver::PhysicsWorld;
    use std::cell::RefCell;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    thread_local! {
        static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    }

    /// Record an error message for `alice_physics_last_error`.
    pub fn set_last_error(msg: impl Into<String>) {
        LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(msg.into()));
    }

    /// Take the most recent error message (leaves the slot empty).
    pub fn take_last_error() -> Option<String> {
        LAST_ERROR.with(|slot| slot.borrow_mut().take())
    }

    /// Clear the most recent error message.
    pub fn clear_last_error() {
        LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
    }

    /// Run `body`, converting a panic into `default` plus a recorded message.
    ///
    /// The closure is treated as unwind-safe: every FFI body only touches its
    /// arguments and the world behind the caller's pointer, and a
    /// `PhysicsWorld` that panicked mid-step is left in whatever state the
    /// panic found it in — the host is told (return sentinel + message) and
    /// should destroy the world rather than keep stepping it.
    #[inline]
    pub fn ffi_guard<T>(default: T, body: impl FnOnce() -> T) -> T {
        match catch_unwind(AssertUnwindSafe(body)) {
            Ok(v) => v,
            Err(payload) => {
                set_last_error(format!(
                    "alice-physics FFI panic: {}",
                    panic_text(&*payload)
                ));
                default
            }
        }
    }

    fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
        payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic with non-string payload".to_string())
    }

    /// [`ffi_guard`] for a call that changes the world behind `world`: a
    /// panic records [`crate::world_participant::WorldFault::Panicked`] on that world (it may have
    /// changed part way), so every later changing call on it is refused
    /// ([`writable`]) and the host can read why
    /// ([`super::alice_physics_world_fault`]).
    ///
    /// # Safety
    /// `world` must be null or a valid pointer from `alice_physics_world_create*`.
    #[inline]
    pub unsafe fn ffi_guard_world<T>(
        world: *mut PhysicsWorld,
        default: T,
        body: impl FnOnce() -> T,
    ) -> T {
        match catch_unwind(AssertUnwindSafe(body)) {
            Ok(v) => v,
            Err(payload) => {
                if let Some(w) = world.as_mut() {
                    w.record_panic();
                }
                set_last_error(format!(
                    "alice-physics FFI panic: {}; the world is faulted",
                    panic_text(&*payload)
                ));
                default
            }
        }
    }

    /// The world behind `world` for a call that changes it, or `None` (the
    /// call returns its failure value) when it is null or faulted. A faulted
    /// world records why in the error message; such a world may be
    /// half-updated, so the host reads what it needs and destroys it.
    ///
    /// # Safety
    /// `world` must be null or a valid pointer from `alice_physics_world_create*`.
    pub unsafe fn writable<'a>(world: *mut PhysicsWorld) -> Option<&'a mut PhysicsWorld> {
        let w = world.as_mut()?;
        if let Some(f) = w.fault() {
            set_last_error(format!(
                "alice-physics: the world is faulted ({f}); it is not changed, read it and destroy it"
            ));
            return None;
        }
        Some(w)
    }
}

use guard::{ffi_guard, ffi_guard_world, writable};

/// Most recent panic message caught at the FFI boundary on this thread, as a
/// heap-allocated C string, or null when there is none. Free it with
/// [`alice_physics_string_free`]. Reading takes the message (a second call
/// returns null until the next error).
#[no_mangle]
pub extern "C" fn alice_physics_last_error() -> *mut std::os::raw::c_char {
    ffi_guard(std::ptr::null_mut(), || match guard::take_last_error() {
        Some(msg) => std::ffi::CString::new(msg.replace('\0', " "))
            .map_or(std::ptr::null_mut(), std::ffi::CString::into_raw),
        None => std::ptr::null_mut(),
    })
}

/// Discard the most recent FFI panic message on this thread.
#[no_mangle]
pub extern "C" fn alice_physics_clear_last_error() {
    ffi_guard((), guard::clear_last_error);
}

/// Free a string returned by [`alice_physics_last_error`].
///
/// # Safety
/// `s` must be null or a pointer returned by `alice_physics_last_error` that
/// has not been freed yet.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_string_free(s: *mut std::os::raw::c_char) {
    ffi_guard((), || {
        if !s.is_null() {
            drop(std::ffi::CString::from_raw(s));
        }
    });
}

// ============================================================================
// C-compatible types
// ============================================================================

/// C-compatible 3D vector (f64 for FFI boundary, converted to Fix128 internally)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AliceVec3 {
    /// X component
    pub x: f64,
    /// Y component
    pub y: f64,
    /// Z component
    pub z: f64,
}

/// C-compatible quaternion
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AliceQuat {
    /// X component (imaginary i)
    pub x: f64,
    /// Y component (imaginary j)
    pub y: f64,
    /// Z component (imaginary k)
    pub z: f64,
    /// W component (scalar/real part)
    pub w: f64,
}

/// C-compatible physics config
#[repr(C)]
pub struct AlicePhysicsConfig {
    /// Number of substeps per step
    pub substeps: u32,
    /// Number of solver iterations per substep
    pub iterations: u32,
    /// Gravity X component (m/s^2)
    pub gravity_x: f64,
    /// Gravity Y component (m/s^2)
    pub gravity_y: f64,
    /// Gravity Z component (m/s^2)
    pub gravity_z: f64,
    /// World damping rate in 1/s (0 = none): velocities are multiplied by
    /// `exp(−damping_rate·dt)` once per step. (Was `damping`, a retention factor
    /// per step; renamed so that a caller that set a factor fails to compile
    /// instead of passing it as a rate.)
    pub damping_rate: f64,
}

/// C-compatible body info (read-only snapshot)
#[repr(C)]
pub struct AliceBodyInfo {
    /// Body position in world space
    pub position: AliceVec3,
    /// Linear velocity (m/s)
    pub velocity: AliceVec3,
    /// Angular velocity (rad/s)
    pub angular_velocity: AliceVec3,
    /// Orientation quaternion
    pub rotation: AliceQuat,
    /// Inverse mass (0 for static bodies)
    pub inv_mass: f64,
    /// 1 if static body, 0 otherwise
    pub is_static: u8,
    /// 1 if sensor/trigger body, 0 otherwise
    pub is_sensor: u8,
}

// ============================================================================
// Helper conversions
// ============================================================================

impl AliceVec3 {
    fn to_vec3fix(self) -> Vec3Fix {
        Vec3Fix::new(
            Fix128::from_f64(self.x),
            Fix128::from_f64(self.y),
            Fix128::from_f64(self.z),
        )
    }

    fn from_vec3fix(v: Vec3Fix) -> Self {
        Self {
            x: v.x.to_f64(),
            y: v.y.to_f64(),
            z: v.z.to_f64(),
        }
    }
}

impl AliceQuat {
    fn from_quatfix(q: QuatFix) -> Self {
        Self {
            x: q.x.to_f64(),
            y: q.y.to_f64(),
            z: q.z.to_f64(),
            w: q.w.to_f64(),
        }
    }
}

// ============================================================================
// World lifecycle
// ============================================================================

/// Create a new physics world with default config.
/// Returns an opaque pointer. Must be freed with `alice_physics_world_destroy`.
#[no_mangle]
pub extern "C" fn alice_physics_world_create() -> *mut PhysicsWorld {
    ffi_guard(std::ptr::null_mut(), || {
        let world = PhysicsWorld::new(SolverConfig::default());
        Box::into_raw(Box::new(world))
    })
}

/// Create a physics world with custom config.
#[no_mangle]
pub extern "C" fn alice_physics_world_create_with_config(
    config: AlicePhysicsConfig,
) -> *mut PhysicsWorld {
    ffi_guard(std::ptr::null_mut(), || {
        let solver_config = SolverConfig {
            substeps: config.substeps as usize,
            iterations: config.iterations as usize,
            gravity: Vec3Fix::new(
                Fix128::from_f64(config.gravity_x),
                Fix128::from_f64(config.gravity_y),
                Fix128::from_f64(config.gravity_z),
            ),
            damping_rate: Fix128::from_f64(config.damping_rate),
            ..Default::default()
        };
        let world = PhysicsWorld::new(solver_config);
        Box::into_raw(Box::new(world))
    })
}

/// Destroy a physics world.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_destroy(world: *mut PhysicsWorld) {
    ffi_guard((), || {
        if !world.is_null() {
            drop(Box::from_raw(world));
        }
    })
}

/// Step the simulation by dt seconds (as f64, converted to Fix128).
///
/// Returns 1 when the step ran without a fault, 0 otherwise: a null pointer,
/// a world already faulted (the step is refused and changes nothing), a fault
/// raised during the step (a participant failed; the step ran to its end), or
/// a panic (the world is then faulted). `alice_physics_last_error` says which,
/// and `alice_physics_world_fault` gives the world's fault.
///
/// # Safety
/// `world` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_step(world: *mut PhysicsWorld, dt: f64) -> u8 {
    ffi_guard_world(world, 0, || {
        let Some(w) = writable(world) else {
            return 0;
        };
        step_result(w.step(Fix128::from_f64(dt)))
    })
}

/// 1 for a step that ran without a fault, else 0 with the reason recorded
/// for `alice_physics_last_error`.
fn step_result(r: Result<(), crate::world_participant::StepError>) -> u8 {
    match r {
        Ok(()) => 1,
        Err(e) => {
            guard::set_last_error(format!("alice-physics: {e}"));
            0
        }
    }
}

/// Step the simulation N times with fixed dt (batch stepping).
///
/// Amortizes FFI overhead — ideal for training loops and rollback re-simulation.
/// Returns 1 on success, 0 on failure.
///
/// # Safety
/// `world` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_step_n(
    world: *mut PhysicsWorld,
    dt: f64,
    steps: u32,
) -> u8 {
    ffi_guard_world(world, 0, || {
        let Some(w) = writable(world) else {
            return 0;
        };
        let dt_fix = Fix128::from_f64(dt);
        for _ in 0..steps {
            if step_result(w.step(dt_fix)) == 0 {
                return 0;
            }
        }
        1
    })
}

/// The world's recorded fault, as the code the snapshot uses: 0 none, 1 a
/// participant failed (its own fault, or it panicked), 2 the rigid
/// integration left the range of Fix128, 3 a participant force left the
/// range, 4 a field commit left the range, 5 a panic left a call on the world
/// part way through. 255 for a null world.
///
/// Call this first after any call returned its failure value. While it is not
/// 0, every call that changes the world is refused and changes nothing; the
/// reading calls (positions, velocities, observations, casts, counts,
/// `alice_physics_state_serialize`) still answer, from a state that may be
/// half-updated. Read what is needed, then destroy the world.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`, or null.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_fault(world: *const PhysicsWorld) -> u8 {
    use crate::world_participant::WorldFault;
    ffi_guard(u8::MAX, || match world.as_ref() {
        Some(w) => match w.fault() {
            None => 0,
            Some(WorldFault::Participant { .. }) => 1,
            Some(WorldFault::RigidOverflow) => 2,
            Some(WorldFault::ForceOutOfRange { .. }) => 3,
            Some(WorldFault::FieldOutOfRange { .. }) => 4,
            Some(WorldFault::Panicked) => 5,
            Some(WorldFault::WalledReach { .. }) => 6,
        },
        None => u8::MAX,
    })
}

/// Get the number of bodies.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`, or null.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_body_count(world: *const PhysicsWorld) -> u32 {
    ffi_guard(0, || match world.as_ref() {
        Some(w) => w.bodies.len() as u32,
        None => 0,
    })
}

/// Get all body positions as a flat [x,y,z, x,y,z, ...] f64 array (zero-copy write).
///
/// Caller provides a buffer of `body_count * 3` f64 values.
/// Returns 1 on success, 0 on failure.
///
/// # Safety
/// `out` must point to at least `body_count * 3` f64 values.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_get_positions_batch(
    world: *const PhysicsWorld,
    out: *mut f64,
    out_capacity: u32,
) -> u8 {
    ffi_guard(0, || {
        let w = match world.as_ref() {
            Some(w) => w,
            None => return 0,
        };
        if out.is_null() {
            return 0;
        }
        let n = w.bodies.len();
        if (out_capacity as usize) < n * 3 {
            return 0;
        }
        let buf = std::slice::from_raw_parts_mut(out, n * 3);
        for (i, body) in w.bodies.iter().enumerate() {
            buf[i * 3] = body.position.x.to_f64();
            buf[i * 3 + 1] = body.position.y.to_f64();
            buf[i * 3 + 2] = body.position.z.to_f64();
        }
        1
    })
}

/// Get all body velocities as a flat [vx,vy,vz, ...] f64 array (zero-copy write).
///
/// # Safety
/// `out` must point to at least `body_count * 3` f64 values.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_get_velocities_batch(
    world: *const PhysicsWorld,
    out: *mut f64,
    out_capacity: u32,
) -> u8 {
    ffi_guard(0, || {
        let w = match world.as_ref() {
            Some(w) => w,
            None => return 0,
        };
        if out.is_null() {
            return 0;
        }
        let n = w.bodies.len();
        if (out_capacity as usize) < n * 3 {
            return 0;
        }
        let buf = std::slice::from_raw_parts_mut(out, n * 3);
        for (i, body) in w.bodies.iter().enumerate() {
            buf[i * 3] = body.velocity.x.to_f64();
            buf[i * 3 + 1] = body.velocity.y.to_f64();
            buf[i * 3 + 2] = body.velocity.z.to_f64();
        }
        1
    })
}

/// Set all body velocities from a flat [vx,vy,vz, ...] f64 array (batch update).
///
/// # Safety
/// `data` must point to at least `body_count * 3` f64 values.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_set_velocities_batch(
    world: *mut PhysicsWorld,
    data: *const f64,
    count: u32,
) -> u8 {
    ffi_guard_world(world, 0, || {
        let w = match writable(world) {
            Some(w) => w,
            None => return 0,
        };
        if data.is_null() {
            return 0;
        }
        let n = w.bodies.len();
        if (count as usize) < n * 3 {
            return 0;
        }
        let buf = std::slice::from_raw_parts(data, n * 3);
        for (i, body) in w.bodies.iter_mut().enumerate() {
            body.velocity = Vec3Fix::new(
                Fix128::from_f64(buf[i * 3]),
                Fix128::from_f64(buf[i * 3 + 1]),
                Fix128::from_f64(buf[i * 3 + 2]),
            );
        }
        1
    })
}

/// Apply impulses to multiple bodies in batch.
///
/// `data` is a flat array of [body_id_as_f64, ix, iy, iz, ...] with `count/4` impulses.
///
/// # Safety
/// `data` must point to at least `count` f64 values, with `count` divisible by 4.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_apply_impulses_batch(
    world: *mut PhysicsWorld,
    data: *const f64,
    count: u32,
) -> u8 {
    ffi_guard_world(world, 0, || {
        let w = match writable(world) {
            Some(w) => w,
            None => return 0,
        };
        if data.is_null() || count % 4 != 0 {
            return 0;
        }
        let buf = std::slice::from_raw_parts(data, count as usize);
        let n_bodies = w.bodies.len();

        for chunk in buf.chunks_exact(4) {
            let body_id = chunk[0] as usize;
            if body_id >= n_bodies {
                continue;
            }
            let impulse = Vec3Fix::new(
                Fix128::from_f64(chunk[1]),
                Fix128::from_f64(chunk[2]),
                Fix128::from_f64(chunk[3]),
            );
            w.bodies[body_id].apply_impulse(impulse);
        }
        1
    })
}

// ============================================================================
// Body management
// ============================================================================

/// Add a dynamic body. Returns body index.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_add_dynamic(
    world: *mut PhysicsWorld,
    position: AliceVec3,
    mass: f64,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || match writable(world) {
        Some(w) => {
            let body = RigidBody::new_dynamic(position.to_vec3fix(), Fix128::from_f64(mass));
            w.add_body(body) as u32
        }
        None => u32::MAX,
    })
}

/// Add a static body. Returns body index.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_add_static(
    world: *mut PhysicsWorld,
    position: AliceVec3,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || match writable(world) {
        Some(w) => {
            let body = RigidBody::new_static(position.to_vec3fix());
            w.add_body(body) as u32
        }
        None => u32::MAX,
    })
}

/// Add a sensor (trigger) body. Returns body index.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_add_sensor(
    world: *mut PhysicsWorld,
    position: AliceVec3,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || match writable(world) {
        Some(w) => {
            let body = RigidBody::new_sensor(position.to_vec3fix());
            w.add_body(body) as u32
        }
        None => u32::MAX,
    })
}

/// Get body info (read-only snapshot).
///
/// # Safety
/// `world` must be a valid pointer. `out` must point to a valid `AliceBodyInfo`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_get_info(
    world: *const PhysicsWorld,
    body_id: u32,
    out: *mut AliceBodyInfo,
) -> u8 {
    ffi_guard(0, || {
        let (w, o) = match (world.as_ref(), out.as_mut()) {
            (Some(w), Some(o)) => (w, o),
            _ => return 0,
        };
        match w.bodies.get(body_id as usize) {
            Some(b) => {
                o.position = AliceVec3::from_vec3fix(b.position);
                o.velocity = AliceVec3::from_vec3fix(b.velocity);
                o.angular_velocity = AliceVec3::from_vec3fix(b.angular_velocity);
                o.rotation = AliceQuat::from_quatfix(b.rotation);
                o.inv_mass = b.inv_mass.to_f64();
                o.is_static = b.is_static() as u8;
                o.is_sensor = b.is_sensor as u8;
                1
            }
            None => 0,
        }
    })
}

/// Get body position.
///
/// # Safety
/// `world` must be a valid pointer. `out` must point to a valid `AliceVec3`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_get_position(
    world: *const PhysicsWorld,
    body_id: u32,
    out: *mut AliceVec3,
) -> u8 {
    ffi_guard(0, || {
        let (w, o) = match (world.as_ref(), out.as_mut()) {
            (Some(w), Some(o)) => (w, o),
            _ => return 0,
        };
        match w.bodies.get(body_id as usize) {
            Some(b) => {
                *o = AliceVec3::from_vec3fix(b.position);
                1
            }
            None => 0,
        }
    })
}

/// Raw Fix128 pair (hi:i64, lo:u64) exposed across the C ABI so
/// Unity/UE5 hosts can pin down determinism to the exact bit-pattern
/// used by the Rust solver (Phase F 11.3 byte-for-byte contract).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliceFix128Raw {
    /// High 64 bits (integer part).
    pub hi: i64,
    /// Low 64 bits (fractional part).
    pub lo: u64,
}

/// Raw Fix128 3-tuple exposed for byte-for-byte determinism contracts.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliceVec3Fix128Raw {
    /// X component (raw Fix128 hi/lo pair).
    pub x: AliceFix128Raw,
    /// Y component (raw Fix128 hi/lo pair).
    pub y: AliceFix128Raw,
    /// Z component (raw Fix128 hi/lo pair).
    pub z: AliceFix128Raw,
}

/// Get body position as the raw Fix128 hi/lo pair (Phase F 11.3
/// byte-for-byte determinism contract). Unity/UE5 hosts assert on
/// the exact `(hi, lo)` pair to guarantee that every solver step
/// produces identical state on every platform.
///
/// Returns 1 on success, 0 on invalid pointer or body index.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
/// `out` must be a valid pointer to writable `AliceVec3Fix128Raw`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_get_position_fix128_raw(
    world: *const PhysicsWorld,
    body_id: u32,
    out: *mut AliceVec3Fix128Raw,
) -> u8 {
    ffi_guard(0, || {
        let (w, o) = match (world.as_ref(), out.as_mut()) {
            (Some(w), Some(o)) => (w, o),
            _ => return 0,
        };
        match w.bodies.get(body_id as usize) {
            Some(b) => {
                *o = AliceVec3Fix128Raw {
                    x: AliceFix128Raw {
                        hi: b.position.x.hi,
                        lo: b.position.x.lo,
                    },
                    y: AliceFix128Raw {
                        hi: b.position.y.hi,
                        lo: b.position.y.lo,
                    },
                    z: AliceFix128Raw {
                        hi: b.position.z.hi,
                        lo: b.position.z.lo,
                    },
                };
                1
            }
            None => 0,
        }
    })
}

/// Set body position.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_position(
    world: *mut PhysicsWorld,
    body_id: u32,
    position: AliceVec3,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => match w.bodies.get_mut(body_id as usize) {
            Some(b) => {
                b.position = position.to_vec3fix();
                1
            }
            None => 0,
        },
        None => 0,
    })
}

/// Get body velocity.
///
/// # Safety
/// `world` must be a valid pointer. `out` must point to a valid `AliceVec3`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_get_velocity(
    world: *const PhysicsWorld,
    body_id: u32,
    out: *mut AliceVec3,
) -> u8 {
    ffi_guard(0, || {
        let (w, o) = match (world.as_ref(), out.as_mut()) {
            (Some(w), Some(o)) => (w, o),
            _ => return 0,
        };
        match w.bodies.get(body_id as usize) {
            Some(b) => {
                *o = AliceVec3::from_vec3fix(b.velocity);
                1
            }
            None => 0,
        }
    })
}

/// Set body velocity.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_velocity(
    world: *mut PhysicsWorld,
    body_id: u32,
    velocity: AliceVec3,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => match w.bodies.get_mut(body_id as usize) {
            Some(b) => {
                b.velocity = velocity.to_vec3fix();
                1
            }
            None => 0,
        },
        None => 0,
    })
}

/// Set a body's orientation (normalised in `Fix128`). Returns 1, or 0 for an
/// unknown body, a non-finite component or the zero quaternion.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_rotation(
    world: *mut PhysicsWorld,
    body_id: u32,
    rotation: AliceQuat,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(crate::binding_api::set_rotation(
            w,
            body_id as usize,
            rotation.x,
            rotation.y,
            rotation.z,
            rotation.w,
        )),
        None => 0,
    })
}

/// Set a body's angular velocity (world frame, radians per second). Returns 1,
/// or 0 for an unknown body or a non-finite component.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_angular_velocity(
    world: *mut PhysicsWorld,
    body_id: u32,
    angular_velocity: AliceVec3,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(crate::binding_api::set_angular_velocity(
            w,
            body_id as usize,
            angular_velocity.x,
            angular_velocity.y,
            angular_velocity.z,
        )),
        None => 0,
    })
}

/// Get body rotation as quaternion.
///
/// # Safety
/// `world` must be a valid pointer. `out` must point to a valid `AliceQuat`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_get_rotation(
    world: *const PhysicsWorld,
    body_id: u32,
    out: *mut AliceQuat,
) -> u8 {
    ffi_guard(0, || {
        let (w, o) = match (world.as_ref(), out.as_mut()) {
            (Some(w), Some(o)) => (w, o),
            _ => return 0,
        };
        match w.bodies.get(body_id as usize) {
            Some(b) => {
                *o = AliceQuat::from_quatfix(b.rotation);
                1
            }
            None => 0,
        }
    })
}

/// Set body restitution (bounciness, 0.0-1.0).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_restitution(
    world: *mut PhysicsWorld,
    body_id: u32,
    restitution: f64,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => match w.bodies.get_mut(body_id as usize) {
            Some(b) => {
                b.restitution = Fix128::from_f64(restitution);
                1
            }
            None => 0,
        },
        None => 0,
    })
}

/// Set body friction coefficient.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_friction(
    world: *mut PhysicsWorld,
    body_id: u32,
    friction: f64,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => match w.bodies.get_mut(body_id as usize) {
            Some(b) => {
                b.friction = Fix128::from_f64(friction);
                1
            }
            None => 0,
        },
        None => 0,
    })
}

/// Apply impulse at center of mass.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_apply_impulse(
    world: *mut PhysicsWorld,
    body_id: u32,
    impulse: AliceVec3,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => match w.bodies.get_mut(body_id as usize) {
            Some(b) => {
                b.apply_impulse(impulse.to_vec3fix());
                1
            }
            None => 0,
        },
        None => 0,
    })
}

/// Apply impulse at a world-space point.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_apply_impulse_at(
    world: *mut PhysicsWorld,
    body_id: u32,
    impulse: AliceVec3,
    point: AliceVec3,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => match w.bodies.get_mut(body_id as usize) {
            Some(b) => {
                b.apply_impulse_at(impulse.to_vec3fix(), point.to_vec3fix());
                1
            }
            None => 0,
        },
        None => 0,
    })
}

// ============================================================================
// Config
// ============================================================================

/// Get default physics config.
#[no_mangle]
pub extern "C" fn alice_physics_config_default() -> AlicePhysicsConfig {
    // panic 時は全 0 (substeps 0 は solver 側で無効 config として扱われる)
    ffi_guard(
        AlicePhysicsConfig {
            substeps: 0,
            iterations: 0,
            gravity_x: 0.0,
            gravity_y: 0.0,
            gravity_z: 0.0,
            damping_rate: 0.0,
        },
        || {
            let cfg = SolverConfig::default();
            AlicePhysicsConfig {
                substeps: cfg.substeps as u32,
                iterations: cfg.iterations as u32,
                gravity_x: cfg.gravity.x.to_f64(),
                gravity_y: cfg.gravity.y.to_f64(),
                gravity_z: cfg.gravity.z.to_f64(),
                damping_rate: cfg.damping_rate.to_f64(),
            }
        },
    )
}

/// Set gravity on an existing world.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_set_gravity(
    world: *mut PhysicsWorld,
    x: f64,
    y: f64,
    z: f64,
) {
    ffi_guard_world(world, (), || {
        if let Some(w) = writable(world) {
            w.config.gravity = Vec3Fix::new(
                Fix128::from_f64(x),
                Fix128::from_f64(y),
                Fix128::from_f64(z),
            );
        }
    })
}

/// Set substeps on an existing world.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_set_substeps(world: *mut PhysicsWorld, substeps: u32) {
    ffi_guard_world(world, (), || {
        if let Some(w) = writable(world) {
            w.config.substeps = substeps as usize;
        }
    })
}

// ============================================================================
// State serialization (for rollback netcode)
// ============================================================================

/// Serialize world state. Caller must free with `alice_physics_state_free`.
/// Returns data pointer and writes length to `out_len`.
///
/// # Safety
/// `world` must be a valid pointer. `out_len` must point to a valid `u32`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_state_serialize(
    world: *const PhysicsWorld,
    out_len: *mut u32,
) -> *mut u8 {
    ffi_guard(std::ptr::null_mut(), || {
        let w = match world.as_ref() {
            Some(w) => w,
            None => {
                if let Some(len) = out_len.as_mut() {
                    *len = 0;
                }
                return std::ptr::null_mut();
            }
        };
        let state = w.serialize_state();
        let len = state.len();
        if let Some(out) = out_len.as_mut() {
            *out = len as u32;
        }
        let boxed = state.into_boxed_slice();
        Box::into_raw(boxed) as *mut u8
    })
}

/// Deserialize world state (restores from serialized snapshot).
/// Returns 1 on success, 0 on failure.
///
/// # Safety
/// `world` must be a valid pointer. `data` must point to `len` valid bytes.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_state_deserialize(
    world: *mut PhysicsWorld,
    data: *const u8,
    len: u32,
) -> u8 {
    ffi_guard_world(world, 0, || {
        let w = match writable(world) {
            Some(w) => w,
            None => return 0,
        };
        if data.is_null() || len == 0 {
            return 0;
        }
        let slice = std::slice::from_raw_parts(data, len as usize);
        w.deserialize_state(slice) as u8
    })
}

/// Free a serialized state buffer.
///
/// # Safety
/// `data` must be a pointer returned by `alice_physics_state_serialize` with matching `len`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_state_free(data: *mut u8, len: u32) {
    ffi_guard((), || {
        if !data.is_null() && len > 0 {
            let slice = std::slice::from_raw_parts_mut(data, len as usize);
            drop(Box::from_raw(slice as *mut [u8]));
        }
    })
}

/// The whole world as bytes (`PhysicsWorld::snapshot_world`: bodies, joints,
/// constraints, static colliders, materials, under the header's semantics and
/// law identifiers). Returns the buffer and writes its length to `out_len`;
/// free it with `alice_physics_state_free`. A null `world` returns null and
/// length 0.
///
/// # Safety
/// `world` must be a valid pointer. `out_len` must point to a valid `u32`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_snapshot(
    world: *const PhysicsWorld,
    out_len: *mut u32,
) -> *mut u8 {
    ffi_guard(std::ptr::null_mut(), || {
        let Some(w) = world.as_ref() else {
            if let Some(len) = out_len.as_mut() {
                *len = 0;
            }
            return std::ptr::null_mut();
        };
        let blob = w.snapshot_world();
        if let Some(out) = out_len.as_mut() {
            *out = blob.len() as u32;
        }
        Box::into_raw(blob.into_boxed_slice()) as *mut u8
    })
}

/// Restore the whole world from `alice_physics_world_snapshot`'s bytes.
/// Returns 0 on success; a refused blob returns `WorldSnapshotError::code`
/// (1 to 17, e.g. 15 = SemanticsMismatch, 7 = ChecksumMismatch) and leaves the
/// world unchanged; 255 for a null pointer or a zero length.
///
/// # Safety
/// `world` must be a valid pointer. `data` must point to `len` valid bytes.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_restore(
    world: *mut PhysicsWorld,
    data: *const u8,
    len: u32,
) -> u32 {
    ffi_guard_world(world, 255, || {
        let Some(w) = writable(world) else {
            return 255;
        };
        if data.is_null() || len == 0 {
            return 255;
        }
        let slice = std::slice::from_raw_parts(data, len as usize);
        match w.restore_world(slice) {
            Ok(()) => 0,
            Err(e) => e.code(),
        }
    })
}

/// Write `PhysicsWorld::state_digest` (32 bytes, SHA-256 of the world snapshot)
/// to `out`. Returns 1, or 0 when a pointer is null.
///
/// # Safety
/// `world` must be a valid pointer. `out` must point to 32 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_state_digest(
    world: *const PhysicsWorld,
    out: *mut u8,
) -> u8 {
    ffi_guard(0, || {
        let (Some(w), false) = (world.as_ref(), out.is_null()) else {
            return 0;
        };
        std::ptr::copy_nonoverlapping(w.state_digest().as_ptr(), out, 32);
        1
    })
}

/// Write the world's law identifier under this build's semantics
/// (`PhysicsWorld::law_id(&PHYSICS_SEMANTICS_ID)`, 32 bytes) to `out`.
/// Returns 1, or 0 when a pointer is null.
///
/// # Safety
/// `world` must be a valid pointer. `out` must point to 32 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_law_id(world: *const PhysicsWorld, out: *mut u8) -> u8 {
    ffi_guard(0, || {
        let (Some(w), false) = (world.as_ref(), out.is_null()) else {
            return 0;
        };
        std::ptr::copy_nonoverlapping(w.law_id(&crate::PHYSICS_SEMANTICS_ID).as_ptr(), out, 32);
        1
    })
}

// ============================================================================
// Version
// ============================================================================

/// Get library version string. Returns a static null-terminated string.
///
/// Always equals `CARGO_PKG_VERSION` of the built crate (v1.0.1 fix: the
/// string was a hardcoded `"0.6.0"` before).
#[no_mangle]
pub extern "C" fn alice_physics_version() -> *const std::os::raw::c_char {
    ffi_guard(std::ptr::null(), || {
        // `concat!` + `env!` keeps this a `&'static str` with an explicit NUL;
        // no C-string literal so the `ffi` feature stays within the 1.70 MSRV.
        const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
        VERSION.as_ptr().cast()
    })
}

// ============================================================================
// Tests
// ============================================================================

// ============================================================================
// Collision radius, shapes, static colliders, joints
// ============================================================================

/// A collision shape for [`alice_physics_body_add_shaped`] /
/// [`alice_physics_body_set_shape`]. `kind` picks the shape and `a`, `b`, `c`
/// its sizes (unused sizes are ignored):
///
/// | kind | shape     | a            | b           | c          |
/// |------|-----------|--------------|-------------|------------|
/// | 0    | box       | half x       | half y      | half z     |
/// | 1    | cylinder  | radius       | half height |            |
/// | 2    | cone      | radius       | half height |            |
/// | 3    | ellipsoid | radius x     | radius y    | radius z   |
/// | 4    | wedge     | width        | height      | depth      |
/// | 5    | torus     | major radius | minor radius|            |
///
/// Every used size must be finite and positive; a torus needs
/// `minor < major`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlicePhysicsShape {
    /// Shape kind (0 box … 5 torus, see the table above).
    pub kind: u32,
    /// First size.
    pub a: f64,
    /// Second size.
    pub b: f64,
    /// Third size.
    pub c: f64,
}

impl AlicePhysicsShape {
    fn to_shape(self) -> Option<crate::shape::Shape> {
        binding_api::shape(self.kind, self.a, self.b, self.c)
    }
}

fn vec3_arg(v: &AliceVec3) -> Option<Vec3Fix> {
    binding_api::vec3(v.x, v.y, v.z)
}

fn index_result(r: Option<usize>) -> u32 {
    r.and_then(|i| u32::try_from(i).ok()).unwrap_or(u32::MAX)
}

/// Set a body's collision sphere radius. Returns 1 on success, 0 for a null
/// world, an unknown body or a radius that is not finite and positive.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_collision_radius(
    world: *mut PhysicsWorld,
    body_id: u32,
    radius: f64,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(binding_api::set_collision_radius(
            w,
            body_id as usize,
            radius,
        )),
        None => 0,
    })
}

/// Register a contact material with `friction` and `restitution` (finite, not negative) and
/// return its id, or `u32::MAX` for a null world, a bad value or no free id. A body given the id
/// with [`alice_physics_body_set_material`] meets others with these values instead of its own.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_register_material(
    world: *mut PhysicsWorld,
    friction: f64,
    restitution: f64,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || match writable(world) {
        Some(w) => index_result(binding_api::register_material(w, friction, restitution)),
        None => u32::MAX,
    })
}

/// Lock world axes of a body: `bits` 1, 2, 4 lock the x, y, z position and 8, 16, 32 the x, y, z
/// rotation (0 unlocks). Returns 1 on success, 0 for a null world, an unknown body or a bit above
/// 32.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_axis_lock(
    world: *mut PhysicsWorld,
    body_id: u32,
    bits: u32,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(binding_api::set_body_axis_lock(w, body_id as usize, bits)),
        None => 0,
    })
}

/// The axis-lock bits of a body (see [`alice_physics_body_set_axis_lock`]), `u32::MAX` for a null
/// world or an unknown body.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_axis_lock(
    world: *const PhysicsWorld,
    body_id: u32,
) -> u32 {
    ffi_guard(u32::MAX, || match world.as_ref() {
        Some(w) => binding_api::body_axis_lock(w, body_id as usize).unwrap_or(u32::MAX),
        None => u32::MAX,
    })
}

/// Set a body's material id (0 to 65535). Returns 1 on success, 0 for a null world, an unknown
/// body or an id above 65535. Magnets pull only the bodies of the material they name.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_material(
    world: *mut PhysicsWorld,
    body_id: u32,
    material: u32,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(binding_api::set_body_material(
            w,
            body_id as usize,
            material,
        )),
        None => 0,
    })
}

/// Add a permanent magnet: an ideal dipole at `position` with `moment` (A·m²) and its own
/// `radius`, pulling the bodies of `material`, a soft ferromagnet of effective susceptibility
/// `chi_eff`, saturation magnetisation `saturation` (A/m) and `density` (kg/m³). Returns the
/// force field index, or `u32::MAX` for a null world, a bad value, or a material another magnet
/// names with different properties.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
#[allow(
    clippy::too_many_arguments,
    reason = "C ABI: position, moment, radius and the material's properties are flat arguments"
)]
pub unsafe extern "C" fn alice_physics_world_add_magnet(
    world: *mut PhysicsWorld,
    position: AliceVec3,
    moment: AliceVec3,
    radius: f64,
    material: u32,
    chi_eff: f64,
    saturation: f64,
    density: f64,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let Some(w) = writable(world) else {
            return u32::MAX;
        };
        let (Some(p), Some(m)) = (vec3_arg(&position), vec3_arg(&moment)) else {
            return u32::MAX;
        };
        let mat = binding_api::MagnetMaterial {
            material,
            chi_eff,
            saturation,
            density,
        };
        index_result(binding_api::add_magnet(w, p, m, radius, &mat))
    })
}

/// Add a wind zone: inside the box `min` to `max` a body feels the drag of a wind along
/// `direction` (normalised) of `base_speed` plus `gust_amplitude`·sin(2π·`gust_hz`·t) m/s, with
/// `air_density` (kg/m³), `drag_coefficient` and reference `area` (m²). The zone is part of the
/// world: a world snapshot keeps its clock, and a restore needs the same zones added in the same
/// order. Returns its index, or `u32::MAX` for a null world or a bad value.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
#[allow(
    clippy::too_many_arguments,
    reason = "C ABI: the box, the direction and the wind's values are flat arguments"
)]
pub unsafe extern "C" fn alice_physics_world_add_wind_zone(
    world: *mut PhysicsWorld,
    min: AliceVec3,
    max: AliceVec3,
    direction: AliceVec3,
    base_speed: f64,
    gust_amplitude: f64,
    gust_hz: f64,
    air_density: f64,
    drag_coefficient: f64,
    area: f64,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let Some(w) = writable(world) else {
            return u32::MAX;
        };
        let (Some(min), Some(max), Some(direction)) =
            (vec3_arg(&min), vec3_arg(&max), vec3_arg(&direction))
        else {
            return u32::MAX;
        };
        let args = binding_api::WindZoneArgs {
            min,
            max,
            direction,
            base_speed,
            gust_amplitude,
            gust_hz,
            air_density,
            drag_coefficient,
            area,
        };
        index_result(binding_api::add_wind_zone(w, &args))
    })
}

/// Add a box of fluid (`min` to `max`, surface at `max.y`): a body touching it feels the lift of
/// the volume it displaces, from its collision radius, `density` (kg/m³) and `gravity` (m/s², upward
/// lift), and the drag `drag_linear`·v + `drag_quadratic`·v·|v|. The zone is part of the world: a
/// world snapshot keeps it, and a restore needs the same zones added in the same order. Returns its
/// index, or `u32::MAX` for a null world or a bad value.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_add_buoyancy_zone(
    world: *mut PhysicsWorld,
    min: AliceVec3,
    max: AliceVec3,
    density: f64,
    gravity: f64,
    drag_linear: f64,
    drag_quadratic: f64,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let Some(w) = writable(world) else {
            return u32::MAX;
        };
        let (Some(min), Some(max)) = (vec3_arg(&min), vec3_arg(&max)) else {
            return u32::MAX;
        };
        let args = binding_api::BuoyancyZoneArgs {
            min,
            max,
            density,
            gravity,
            drag_linear,
            drag_quadratic,
        };
        index_result(binding_api::add_buoyancy_zone(w, &args))
    })
}

/// Add a rope from `start` to `end` of `segments` segments and total `mass`, falling under the
/// world's gravity, keeping `damping` of its velocity per frame (1 keeps it all). `start_body` and
/// `end_body` tie an end to a body at `start_local` / `end_local` in the body's frame, `u32::MAX`
/// for an end that is free: the rope then pulls that body and is pulled by it. The rope is part of
/// the world: a world snapshot keeps it, and a restore needs the same ropes added in the same
/// order. Returns its index, or `u32::MAX` for a null world or a bad value.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_add_rope(
    world: *mut PhysicsWorld,
    start: AliceVec3,
    end: AliceVec3,
    segments: u32,
    mass: f64,
    damping: f64,
    start_body: u32,
    start_local: AliceVec3,
    end_body: u32,
    end_local: AliceVec3,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let Some(w) = writable(world) else {
            return u32::MAX;
        };
        let tie = |body: u32, local: &AliceVec3| {
            if body == u32::MAX {
                return Some(None);
            }
            Some(Some(binding_api::RopeTie {
                body: body as usize,
                local: vec3_arg(local)?,
            }))
        };
        let (Some(start), Some(end), Some(start_tie), Some(end_tie)) = (
            vec3_arg(&start),
            vec3_arg(&end),
            tie(start_body, &start_local),
            tie(end_body, &end_local),
        ) else {
            return u32::MAX;
        };
        let args = binding_api::RopeArgs {
            start,
            end,
            segments,
            mass,
            damping,
            start_tie,
            end_tie,
        };
        index_result(binding_api::add_rope(w, &args))
    })
}

/// Write the particles of the rope at participant `index` to `out`, which holds `capacity`
/// positions. Returns how many the rope has (nothing is written when that is above `capacity`),
/// or `u32::MAX` for a null world, a null `out` or a participant that is not a rope.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`, and `out` must be valid for
/// `capacity` writes.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_rope_positions(
    world: *const PhysicsWorld,
    index: u32,
    out: *mut AliceVec3,
    capacity: u32,
) -> u32 {
    ffi_guard(u32::MAX, || {
        if world.is_null() || out.is_null() {
            return u32::MAX;
        }
        // SAFETY: the caller promises a valid world pointer, checked for null above.
        let w = unsafe { &*world };
        let Some(particles) = binding_api::rope_particles(w, index as usize) else {
            return u32::MAX;
        };
        let Ok(count) = u32::try_from(particles.len()) else {
            return u32::MAX;
        };
        if count <= capacity {
            for (i, (p, _)) in particles.iter().enumerate() {
                // SAFETY: `i < count <= capacity`, and the caller promises `capacity` writes.
                unsafe { out.add(i).write(AliceVec3::from_vec3fix(*p)) };
            }
        }
        count
    })
}

/// Drop a body's own collision radius; it falls back to the world default.
/// Returns 1 on success, 0 for a null world or an unknown body.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_clear_collision_radius(
    world: *mut PhysicsWorld,
    body_id: u32,
) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(binding_api::clear_collision_radius(w, body_id as usize)),
        None => 0,
    })
}

/// Add a dynamic body with a collision shape; its mass and inertia come from
/// `density`. Returns the body index, or `u32::MAX` for a null world, an
/// invalid shape, a density that is not finite and positive, or a
/// non-finite position.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_add_shaped(
    world: *mut PhysicsWorld,
    shape: AlicePhysicsShape,
    density: f64,
    position: AliceVec3,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let Some(w) = writable(world) else {
            return u32::MAX;
        };
        let (Some(s), Some(p)) = (shape.to_shape(), vec3_arg(&position)) else {
            return u32::MAX;
        };
        index_result(binding_api::add_shaped_body(w, s, density, p))
    })
}

/// Give an existing body a collision shape (its mass is unchanged). Returns 1
/// on success, 0 for a null world, an unknown body or an invalid shape.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_set_shape(
    world: *mut PhysicsWorld,
    body_id: u32,
    shape: AlicePhysicsShape,
) -> u8 {
    ffi_guard_world(world, 0, || {
        let (Some(w), Some(s)) = (writable(world), shape.to_shape()) else {
            return 0;
        };
        u8::from(binding_api::set_body_shape(w, body_id as usize, s))
    })
}

/// Add the static plane `normal · p = offset` (the normal is normalised).
/// Returns the static collider index, or `u32::MAX` for a null world, a zero
/// or non-finite normal, or a non-finite offset.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_static_add_plane(
    world: *mut PhysicsWorld,
    normal: AliceVec3,
    offset: f64,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let (Some(w), Some(n)) = (writable(world), vec3_arg(&normal)) else {
            return u32::MAX;
        };
        index_result(binding_api::add_static_plane(w, n, offset))
    })
}

/// Add a static height field: `width × depth` heights (row-major, `x`
/// fastest, both at least 2) spaced `spacing` apart from the min corner
/// `origin`. Returns the static collider index, or `u32::MAX` for a null
/// pointer, a size below 2, a non-positive spacing or a non-finite value.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
/// `heights` must point to `width * depth` readable `f64`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_static_add_heightfield(
    world: *mut PhysicsWorld,
    heights: *const f64,
    width: u32,
    depth: u32,
    spacing: f64,
    origin: AliceVec3,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let (Some(w), Some(o)) = (writable(world), vec3_arg(&origin)) else {
            return u32::MAX;
        };
        let Some(count) = (width as usize).checked_mul(depth as usize) else {
            return u32::MAX;
        };
        if heights.is_null() || count == 0 {
            return u32::MAX;
        }
        let hs = std::slice::from_raw_parts(heights, count);
        index_result(binding_api::add_static_heightfield(
            w, hs, width, depth, spacing, o,
        ))
    })
}

/// Add a static triangle mesh: `vertices` holds `vertex_count` `x, y, z`
/// triples, `indices` holds `index_count` vertex indices (three per
/// triangle). Returns the static collider index, or `u32::MAX` for a null
/// pointer, an empty mesh, an index count that is not a multiple of 3, an
/// index past the last vertex or a non-finite coordinate.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
/// `vertices` must point to `3 * vertex_count` readable `f64` and `indices`
/// to `index_count` readable `u32`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_static_add_trimesh(
    world: *mut PhysicsWorld,
    vertices: *const f64,
    vertex_count: u32,
    indices: *const u32,
    index_count: u32,
) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let Some(w) = writable(world) else {
            return u32::MAX;
        };
        if vertices.is_null() || indices.is_null() || vertex_count == 0 || index_count == 0 {
            return u32::MAX;
        }
        let Some(coords) = (vertex_count as usize).checked_mul(3) else {
            return u32::MAX;
        };
        let vs = std::slice::from_raw_parts(vertices, coords);
        let is = std::slice::from_raw_parts(indices, index_count as usize);
        index_result(binding_api::add_static_trimesh(w, vs, is))
    })
}

/// Remove static collider `index`; later colliders shift down by one.
/// Returns 1 on success, 0 for a null world or an unknown index.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_static_remove(world: *mut PhysicsWorld, index: u32) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(binding_api::remove_static_collider(w, index as usize)),
        None => 0,
    })
}

/// Number of static colliders (0 for a null world).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_static_count(world: *const PhysicsWorld) -> u32 {
    ffi_guard(0, || match world.as_ref() {
        Some(w) => u32::try_from(w.static_collider_count()).unwrap_or(u32::MAX),
        None => 0,
    })
}

unsafe fn add_joint_ffi(world: *mut PhysicsWorld, make: impl FnOnce() -> Option<Joint>) -> u32 {
    ffi_guard_world(world, u32::MAX, || {
        let Some(w) = writable(world) else {
            return u32::MAX;
        };
        match make() {
            Some(j) => index_result(binding_api::add_joint(w, j)),
            None => u32::MAX,
        }
    })
}

/// Add a ball-and-socket joint: `anchor_a` on body A meets `anchor_b` on body
/// B (both in body-local coordinates). Returns the joint index, or `u32::MAX`
/// for a null world, an unknown body, `body_a == body_b` or a non-finite
/// anchor.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_joint_add_ball(
    world: *mut PhysicsWorld,
    body_a: u32,
    body_b: u32,
    anchor_a: AliceVec3,
    anchor_b: AliceVec3,
) -> u32 {
    add_joint_ffi(world, || {
        Some(Joint::Ball(BallJoint::new(
            body_a as usize,
            body_b as usize,
            vec3_arg(&anchor_a)?,
            vec3_arg(&anchor_b)?,
        )))
    })
}

/// Add a hinge joint: the anchors meet and `axis_a` (body A local) stays
/// aligned with `axis_b` (body B local). Returns the joint index or
/// `u32::MAX` (see [`alice_physics_joint_add_ball`]; the axes must also be
/// non-zero).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_joint_add_hinge(
    world: *mut PhysicsWorld,
    body_a: u32,
    body_b: u32,
    anchor_a: AliceVec3,
    anchor_b: AliceVec3,
    axis_a: AliceVec3,
    axis_b: AliceVec3,
) -> u32 {
    add_joint_ffi(world, || {
        Some(Joint::Hinge(HingeJoint::new(
            body_a as usize,
            body_b as usize,
            vec3_arg(&anchor_a)?,
            vec3_arg(&anchor_b)?,
            vec3_arg(&axis_a)?.try_normalize()?,
            vec3_arg(&axis_b)?.try_normalize()?,
        )))
    })
}

/// Add a fixed (weld) joint: the anchors meet and body B keeps the rotation
/// `relative_rotation` relative to body A (normalised; must be non-zero).
/// Returns the joint index or `u32::MAX` (see
/// [`alice_physics_joint_add_ball`]).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_joint_add_fixed(
    world: *mut PhysicsWorld,
    body_a: u32,
    body_b: u32,
    anchor_a: AliceVec3,
    anchor_b: AliceVec3,
    relative_rotation: AliceQuat,
) -> u32 {
    add_joint_ffi(world, || {
        let q = &relative_rotation;
        Some(Joint::Fixed(FixedJoint::new(
            body_a as usize,
            body_b as usize,
            vec3_arg(&anchor_a)?,
            vec3_arg(&anchor_b)?,
            binding_api::unit_quat(q.x, q.y, q.z, q.w)?,
        )))
    })
}

/// Add a slider (prismatic) joint along `axis` (body A local, normalised;
/// must be non-zero). Returns the joint index or `u32::MAX` (see
/// [`alice_physics_joint_add_ball`]).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_joint_add_slider(
    world: *mut PhysicsWorld,
    body_a: u32,
    body_b: u32,
    axis: AliceVec3,
    anchor_a: AliceVec3,
    anchor_b: AliceVec3,
) -> u32 {
    add_joint_ffi(world, || {
        Some(Joint::Slider(SliderJoint::new(
            body_a as usize,
            body_b as usize,
            vec3_arg(&axis)?.try_normalize()?,
            vec3_arg(&anchor_a)?,
            vec3_arg(&anchor_b)?,
        )))
    })
}

/// Add a spring between the anchors with rest length `rest_length`,
/// `stiffness` and `damping` (rest length and damping finite and not
/// negative, stiffness finite and positive). Returns the joint index or
/// `u32::MAX` (see [`alice_physics_joint_add_ball`]).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_joint_add_spring(
    world: *mut PhysicsWorld,
    body_a: u32,
    body_b: u32,
    anchor_a: AliceVec3,
    anchor_b: AliceVec3,
    rest_length: f64,
    stiffness: f64,
    damping: f64,
) -> u32 {
    add_joint_ffi(world, || {
        Some(Joint::Spring(SpringJoint::new(
            body_a as usize,
            body_b as usize,
            vec3_arg(&anchor_a)?,
            vec3_arg(&anchor_b)?,
            binding_api::non_negative(rest_length)?,
            binding_api::positive(stiffness)?,
            binding_api::non_negative(damping)?,
        )))
    })
}

/// Remove joint `index`. The last joint moves into `index` (its index
/// changes). Returns 1 on success, 0 for a null world or an unknown index.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_joint_remove(world: *mut PhysicsWorld, index: u32) -> u8 {
    ffi_guard_world(world, 0, || match writable(world) {
        Some(w) => u8::from(binding_api::remove_joint(w, index as usize)),
        None => 0,
    })
}

/// Number of joints (0 for a null world).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_joint_count(world: *const PhysicsWorld) -> u32 {
    ffi_guard(0, || match world.as_ref() {
        Some(w) => u32::try_from(w.joint_count()).unwrap_or(u32::MAX),
        None => 0,
    })
}

// ============================================================================
// World queries and body observation
// ============================================================================

/// `exclude_body` value meaning "exclude no body", and `AliceQueryHit::body`
/// value meaning "the hit belongs to no body".
pub const ALICE_PHYSICS_NO_BODY: u32 = u32::MAX;

/// A hit of a world query against the collided geometry (bodies, their
/// shapes, static colliders, SDF colliders). Every value is the Rust
/// result converted with `Fix128::to_f64`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AliceQueryHit {
    /// Distance along the normalised direction.
    pub t: f64,
    /// World-space hit point (for a shape cast, the contact on the collider).
    pub point: AliceVec3,
    /// Unit surface normal at the hit.
    pub normal: AliceVec3,
    /// 0 body, 1 static collider, 2 SDF collider.
    pub target_kind: u32,
    /// Index of the body / static collider / SDF collider.
    pub target_index: u32,
    /// The body the hit belongs to, or `ALICE_PHYSICS_NO_BODY`.
    pub body: u32,
}

/// One collider found by an overlap query.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliceQueryTarget {
    /// 0 body, 1 static collider, 2 SDF collider.
    pub kind: u32,
    /// Index of the body / static collider / SDF collider.
    pub index: u32,
}

/// Status of a C query: `ALICE_OK` (0) or a negative error code.
pub const ALICE_OK: i32 = 0;
/// A required pointer (the world or an out parameter) is null.
pub const ALICE_ERR_NULL: i32 = -1;
/// A number is not finite (or a vector does not have 3 finite values).
pub const ALICE_ERR_NON_FINITE: i32 = -2;
/// `exclude_body` is neither `ALICE_PHYSICS_NO_BODY` nor a body of the world.
pub const ALICE_ERR_NO_SUCH_BODY: i32 = -3;
/// The query was refused for a walled SDF collider; `out_refusal` (when not
/// null) holds the structured reason and `alice_physics_last_error` the text.
pub const ALICE_ERR_WALLED_REFUSED: i32 = -4;
/// The world holds a recorded fault: the world queries read nothing from it.
pub const ALICE_ERR_FAULTED: i32 = -5;
/// A panic was caught; `alice_physics_last_error` holds its text.
pub const ALICE_ERR_PANIC: i32 = -6;

/// `AliceQueryRefusal::kind`: a shape query (`cast_sphere`, `cast_capsule`,
/// `overlap_sphere`) found an SDF collider with walls that its filter admits.
/// Shape queries refuse every such collider, whatever the radius.
pub const ALICE_REFUSAL_WALLED: u32 = 1;
/// `AliceQueryRefusal::kind`: a query read an SDF collider within a reach
/// (`required`) larger than its positive wall clearance (`available`).
pub const ALICE_REFUSAL_REACH_OVER_CLEARANCE: u32 = 2;
/// `AliceQueryRefusal::kind`: a ray query's march read a step limit of an SDF
/// collider's field that is not positive or not a number, so the march cannot
/// advance by it; `available` is that limit in world units.
pub const ALICE_REFUSAL_STEP_LIMIT: u32 = 3;
/// `AliceQueryRefusal::kind`: a ray query (`cast_ray`) found an SDF collider
/// with walls and no positive clearance (`available`), so the ray cannot be
/// marched.
pub const ALICE_REFUSAL_NO_CLEARANCE: u32 = 4;
/// `AliceQueryRefusal::kind`: a read was made through the check of another SDF
/// collider or at another scale, a bug of the library reported instead of
/// reading (`available` is 0).
pub const ALICE_REFUSAL_TOKEN_MISMATCH: u32 = 5;

/// Why a query was refused (`ALICE_ERR_WALLED_REFUSED`), written by the
/// refused call itself.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AliceQueryRefusal {
    /// `ALICE_REFUSAL_WALLED`, `ALICE_REFUSAL_REACH_OVER_CLEARANCE`,
    /// `ALICE_REFUSAL_STEP_LIMIT`, `ALICE_REFUSAL_NO_CLEARANCE` or
    /// `ALICE_REFUSAL_TOKEN_MISMATCH`.
    pub kind: u32,
    /// Index of the refused SDF collider.
    pub collider: u32,
    /// The body the collider is attached to, or `ALICE_PHYSICS_NO_BODY`.
    pub body: u32,
    /// The reach the query reads the field with (world units): the radius
    /// of a sphere or capsule, 0 for a ray.
    pub required: f64,
    /// The field's wall clearance in world units (clearance × the
    /// collider's scale).
    pub available: f64,
    /// The radius argument of the query (0 for a ray).
    pub radius: f64,
}

/// Observation of one body (see `PhysicsWorld::observe_body`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AliceBodyObservation {
    /// Index of the observed body.
    pub body_index: u32,
    /// Position (centre of mass).
    pub position: AliceVec3,
    /// Linear velocity.
    pub velocity: AliceVec3,
    /// Orientation.
    pub rotation: AliceQuat,
    /// Angular velocity.
    pub angular_velocity: AliceVec3,
    /// 1 if the body is asleep.
    pub sleeping: u8,
    /// 1 if the body has at least one active contact this frame.
    pub in_contact: u8,
}

fn u32_index(i: usize) -> u32 {
    u32::try_from(i).unwrap_or(u32::MAX)
}

fn exclude_arg(exclude_body: u32) -> Option<usize> {
    (exclude_body != ALICE_PHYSICS_NO_BODY).then_some(exclude_body as usize)
}

/// Write `hit` to `out_hit` (when there is one) and 1 / 0 to `out_found`.
fn write_hit(
    hit: Option<binding_api::QueryHit>,
    out_hit: &mut AliceQueryHit,
    out_found: &mut u8,
) -> i32 {
    let Some(h) = hit else {
        *out_found = 0;
        return ALICE_OK;
    };
    let [px, py, pz] = h.point;
    let [nx, ny, nz] = h.normal;
    *out_hit = AliceQueryHit {
        t: h.t,
        point: AliceVec3 {
            x: px,
            y: py,
            z: pz,
        },
        normal: AliceVec3 {
            x: nx,
            y: ny,
            z: nz,
        },
        target_kind: h.target.0,
        target_index: u32_index(h.target.1),
        body: h.body.map_or(ALICE_PHYSICS_NO_BODY, u32_index),
    };
    *out_found = 1;
    ALICE_OK
}

/// `Ok(filter)` for `exclude_body`, else `ALICE_ERR_NO_SUCH_BODY`.
fn filter_arg(w: &PhysicsWorld, exclude_body: u32) -> Result<crate::shape_raycast::RayFilter, i32> {
    binding_api::query_filter(w, exclude_arg(exclude_body)).ok_or_else(|| {
        guard::set_last_error(format!(
            "alice-physics: exclude_body {exclude_body} is not a body of the world"
        ));
        ALICE_ERR_NO_SUCH_BODY
    })
}

/// A finite vector, else `ALICE_ERR_NON_FINITE`.
fn vec3_status(v: &AliceVec3, name: &str) -> Result<Vec3Fix, i32> {
    vec3_arg(v).ok_or_else(|| {
        guard::set_last_error(format!("alice-physics: {name} is not finite"));
        ALICE_ERR_NON_FINITE
    })
}

/// A finite number, else `ALICE_ERR_NON_FINITE`.
fn finite_status(x: f64, name: &str) -> Result<Fix128, i32> {
    binding_api::finite(x).ok_or_else(|| {
        guard::set_last_error(format!("alice-physics: {name} is not finite"));
        ALICE_ERR_NON_FINITE
    })
}

/// `ALICE_ERR_FAULTED` when the world holds a recorded fault (its state is
/// not one a step left normally, so nothing is read from it), with the fault
/// in `alice_physics_last_error`.
fn faulted_status(w: &PhysicsWorld) -> Option<i32> {
    w.fault().map(|f| {
        guard::set_last_error(format!("alice-physics: the world is faulted: {f}"));
        ALICE_ERR_FAULTED
    })
}

/// Record a walled refusal: its text for `alice_physics_last_error`, and the
/// structured reason in `out_refusal` when it is not null. `radius` is the
/// query's radius argument (0 for a ray).
unsafe fn walled_status(
    w: &PhysicsWorld,
    e: crate::world_shape_query::WalledQueryRefusal,
    radius: f64,
    out_refusal: *mut AliceQueryRefusal,
) -> i32 {
    guard::set_last_error(format!("alice-physics: {e}"));
    if let Some(out) = out_refusal.as_mut() {
        let d = binding_api::refusal_detail(w, &e, radius);
        *out = AliceQueryRefusal {
            kind: match d.kind {
                binding_api::RefusalKind::Walled => ALICE_REFUSAL_WALLED,
                binding_api::RefusalKind::ReachOverClearance => ALICE_REFUSAL_REACH_OVER_CLEARANCE,
                binding_api::RefusalKind::StepLimit => ALICE_REFUSAL_STEP_LIMIT,
                binding_api::RefusalKind::NoClearance => ALICE_REFUSAL_NO_CLEARANCE,
                binding_api::RefusalKind::TokenMismatch => ALICE_REFUSAL_TOKEN_MISMATCH,
            },
            collider: u32_index(d.collider),
            body: d.body.map_or(ALICE_PHYSICS_NO_BODY, u32_index),
            required: d.required,
            available: d.available,
            radius: d.radius,
        };
    }
    ALICE_ERR_WALLED_REFUSED
}

/// The nearest hit of a ray with the world's geometry (`PhysicsWorld::cast_ray`
/// with the default filter, excluding `exclude_body` unless it is
/// `ALICE_PHYSICS_NO_BODY`).
///
/// Returns `ALICE_OK` with `*out_found` 1 and `*out_hit` written on a hit, or
/// `*out_found` 0 for no hit (also a zero direction or `max_t <= 0`, as the
/// Rust API; `*out_hit` is then unchanged). Otherwise a negative code, with
/// the text in `alice_physics_last_error`: `ALICE_ERR_NULL` (null world,
/// `out_hit` or `out_found`), `ALICE_ERR_NON_FINITE`, `ALICE_ERR_NO_SUCH_BODY`,
/// `ALICE_ERR_FAULTED` (the world holds a recorded fault; checked first,
/// nothing is read or written), `ALICE_ERR_WALLED_REFUSED` (an SDF collider
/// with walls and no positive clearance: kind
/// `ALICE_REFUSAL_REACH_OVER_CLEARANCE` in `*out_refusal` when it is not null)
/// or `ALICE_ERR_PANIC`.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`, or
/// null; each out pointer must be valid for writes, or null.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_cast_ray(
    world: *const PhysicsWorld,
    origin: AliceVec3,
    direction: AliceVec3,
    max_t: f64,
    exclude_body: u32,
    out_hit: *mut AliceQueryHit,
    out_found: *mut u8,
    out_refusal: *mut AliceQueryRefusal,
) -> i32 {
    ffi_guard(ALICE_ERR_PANIC, || {
        let (Some(w), Some(out_hit), Some(out_found)) =
            (world.as_ref(), out_hit.as_mut(), out_found.as_mut())
        else {
            guard::set_last_error("alice-physics: a required pointer is null");
            return ALICE_ERR_NULL;
        };
        if let Some(code) = faulted_status(w) {
            return code;
        }
        let args = (|| -> Result<_, i32> {
            Ok((
                vec3_status(&origin, "origin")?,
                vec3_status(&direction, "direction")?,
                finite_status(max_t, "max_t")?,
                filter_arg(w, exclude_body)?,
            ))
        })();
        let (o, d, m, f) = match args {
            Ok(a) => a,
            Err(code) => return code,
        };
        match binding_api::cast_ray(w, o, d, m, &f) {
            Ok(hit) => write_hit(hit, out_hit, out_found),
            Err(e) => walled_status(w, e, 0.0, out_refusal),
        }
    })
}

/// The nearest collider a sphere of `radius` touches when its centre moves
/// from `center` along `direction` for at most `max_t`
/// (`PhysicsWorld::cast_sphere`). Status, out parameters and `exclude_body`
/// as in `alice_physics_world_cast_ray`; a negative radius gives `ALICE_OK`
/// with no hit. An SDF collider with walls admitted by the filter is
/// refused whatever the radius: `ALICE_ERR_WALLED_REFUSED` with kind
/// `ALICE_REFUSAL_WALLED`.
///
/// # Safety
/// As `alice_physics_world_cast_ray`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_cast_sphere(
    world: *const PhysicsWorld,
    center: AliceVec3,
    radius: f64,
    direction: AliceVec3,
    max_t: f64,
    exclude_body: u32,
    out_hit: *mut AliceQueryHit,
    out_found: *mut u8,
    out_refusal: *mut AliceQueryRefusal,
) -> i32 {
    ffi_guard(ALICE_ERR_PANIC, || {
        let (Some(w), Some(out_hit), Some(out_found)) =
            (world.as_ref(), out_hit.as_mut(), out_found.as_mut())
        else {
            guard::set_last_error("alice-physics: a required pointer is null");
            return ALICE_ERR_NULL;
        };
        if let Some(code) = faulted_status(w) {
            return code;
        }
        let args = (|| -> Result<_, i32> {
            Ok((
                vec3_status(&center, "center")?,
                finite_status(radius, "radius")?,
                vec3_status(&direction, "direction")?,
                finite_status(max_t, "max_t")?,
                filter_arg(w, exclude_body)?,
            ))
        })();
        let (c, r, d, m, f) = match args {
            Ok(a) => a,
            Err(code) => return code,
        };
        match binding_api::cast_sphere(w, c, r, d, m, &f) {
            Ok(hit) => write_hit(hit, out_hit, out_found),
            Err(e) => walled_status(w, e, radius, out_refusal),
        }
    })
}

/// The nearest collider a capsule (segment `a`-`b` grown by `radius`)
/// touches when it moves along `direction` for at most `max_t`
/// (`PhysicsWorld::cast_capsule`). Status, out parameters, `exclude_body`
/// and the walled refusal as in `alice_physics_world_cast_sphere`.
///
/// # Safety
/// As `alice_physics_world_cast_ray`.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_cast_capsule(
    world: *const PhysicsWorld,
    a: AliceVec3,
    b: AliceVec3,
    radius: f64,
    direction: AliceVec3,
    max_t: f64,
    exclude_body: u32,
    out_hit: *mut AliceQueryHit,
    out_found: *mut u8,
    out_refusal: *mut AliceQueryRefusal,
) -> i32 {
    ffi_guard(ALICE_ERR_PANIC, || {
        let (Some(w), Some(out_hit), Some(out_found)) =
            (world.as_ref(), out_hit.as_mut(), out_found.as_mut())
        else {
            guard::set_last_error("alice-physics: a required pointer is null");
            return ALICE_ERR_NULL;
        };
        if let Some(code) = faulted_status(w) {
            return code;
        }
        let args = (|| -> Result<_, i32> {
            Ok((
                vec3_status(&a, "a")?,
                vec3_status(&b, "b")?,
                finite_status(radius, "radius")?,
                vec3_status(&direction, "direction")?,
                finite_status(max_t, "max_t")?,
                filter_arg(w, exclude_body)?,
            ))
        })();
        let (a, b, r, d, m, f) = match args {
            Ok(v) => v,
            Err(code) => return code,
        };
        match binding_api::cast_capsule(w, a, b, r, d, m, &f) {
            Ok(hit) => write_hit(hit, out_hit, out_found),
            Err(e) => walled_status(w, e, radius, out_refusal),
        }
    })
}

/// Every collider a sphere of `radius` about `center` overlaps
/// (`PhysicsWorld::overlap_sphere`), sorted by kind then index.
///
/// Returns `ALICE_OK`, writes the exact number found to `*out_total` and the
/// first `min(total, capacity)` of them to `out`: when `*out_total` exceeds
/// `capacity`, call again with a larger buffer. `out` may be null when
/// `capacity` is 0 (count only). A negative radius finds nothing. Errors as
/// in `alice_physics_world_cast_sphere` (`ALICE_ERR_NULL` also for a null
/// `out` with `capacity > 0` or a null `out_total`); nothing is written to
/// `out` or `out_total` on an error.
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`, or
/// null; `out` must be valid for `capacity` writes of `AliceQueryTarget`;
/// `out_total` and `out_refusal` must be valid for writes, or null.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_world_overlap_sphere(
    world: *const PhysicsWorld,
    center: AliceVec3,
    radius: f64,
    exclude_body: u32,
    out: *mut AliceQueryTarget,
    capacity: u32,
    out_total: *mut u64,
    out_refusal: *mut AliceQueryRefusal,
) -> i32 {
    ffi_guard(ALICE_ERR_PANIC, || {
        let (Some(w), Some(out_total)) = (world.as_ref(), out_total.as_mut()) else {
            guard::set_last_error("alice-physics: a required pointer is null");
            return ALICE_ERR_NULL;
        };
        if let Some(code) = faulted_status(w) {
            return code;
        }
        if out.is_null() && capacity > 0 {
            guard::set_last_error("alice-physics: out is null with capacity > 0");
            return ALICE_ERR_NULL;
        }
        let args = (|| -> Result<_, i32> {
            Ok((
                vec3_status(&center, "center")?,
                finite_status(radius, "radius")?,
                filter_arg(w, exclude_body)?,
            ))
        })();
        let (c, r, f) = match args {
            Ok(v) => v,
            Err(code) => return code,
        };
        let found = match binding_api::overlap_sphere(w, c, r, &f) {
            Ok(found) => found,
            Err(e) => return walled_status(w, e, radius, out_refusal),
        };
        let n = found.len().min(capacity as usize);
        if n > 0 {
            let buf = std::slice::from_raw_parts_mut(out, n);
            for (slot, &(kind, index)) in buf.iter_mut().zip(&found) {
                *slot = AliceQueryTarget {
                    kind,
                    index: u32_index(index),
                };
            }
        }
        *out_total = found.len() as u64;
        ALICE_OK
    })
}

/// Observe one body (`PhysicsWorld::observe_body`). Returns 1 and writes
/// `out`; 0 for a null world or `out`, or an unknown body (`out` unchanged).
///
/// # Safety
/// `world` must be a valid pointer from `alice_physics_world_create*`, or
/// null; `out` must be valid for writes, or null.
#[no_mangle]
pub unsafe extern "C" fn alice_physics_body_observe(
    world: *const PhysicsWorld,
    body_id: u32,
    out: *mut AliceBodyObservation,
) -> u8 {
    ffi_guard(0, || {
        let (Some(w), Some(out)) = (world.as_ref(), out.as_mut()) else {
            return 0;
        };
        let Some(o) = binding_api::observe_body(w, body_id as usize) else {
            return 0;
        };
        let v = |[x, y, z]: [f64; 3]| AliceVec3 { x, y, z };
        let [qx, qy, qz, qw] = o.rotation;
        *out = AliceBodyObservation {
            body_index: u32_index(o.body_index),
            position: v(o.position),
            velocity: v(o.velocity),
            rotation: AliceQuat {
                x: qx,
                y: qy,
                z: qz,
                w: qw,
            },
            angular_velocity: v(o.angular_velocity),
            sleeping: u8::from(o.sleeping),
            in_contact: u8::from(o.in_contact),
        };
        1
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed joint's rotation goes through the same normalisation as `set_rotation`: at a size
    /// whose squared length wraps in `Fix128` it is accepted and is the unit rotation (the wrong
    /// result before was accepted too)
    #[test]
    fn a_fixed_joint_takes_a_rotation_of_any_size() {
        // SAFETY: the world pointer comes from alice_physics_world_create and is destroyed at the end
        unsafe {
            let c = alice_physics_world_create();
            let o = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            let a = alice_physics_body_add_dynamic(c, o, 1.0);
            let b = alice_physics_body_add_dynamic(c, o, 1.0);
            let q = AliceQuat {
                x: 0.0,
                y: 0.0,
                z: 1e18,
                w: 0.0,
            };
            assert_ne!(alice_physics_joint_add_fixed(c, a, b, o, o, q), u32::MAX);
            let Joint::Fixed(j) = &(&*c).joints[0] else {
                panic!("not the fixed joint");
            };
            assert_eq!(j.relative_rotation.z, Fix128::ONE);
            assert_eq!(j.relative_rotation.w, Fix128::ZERO);
            alice_physics_world_destroy(c);
        }
    }

    /// A world with a box of half size 1/2 at rest and asleep on the floor `y = 0`
    unsafe fn box_asleep_on_a_floor() -> *mut PhysicsWorld {
        let c = alice_physics_world_create();
        let up = AliceVec3 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
        };
        assert_ne!(alice_physics_static_add_plane(c, up, 0.0), u32::MAX);
        let shape = AlicePhysicsShape {
            kind: 0,
            a: 0.5,
            b: 0.5,
            c: 0.5,
        };
        let at = AliceVec3 {
            x: 0.0,
            y: 0.5,
            z: 0.0,
        };
        let b = alice_physics_body_add_shaped(c, shape, 1000.0, at);
        assert_eq!(b, 0);
        for _ in 0..240 {
            assert_eq!(alice_physics_world_step(c, 1.0 / 60.0), 1);
        }
        assert!((&*c).is_sleeping(0), "the scene does not sleep");
        c
    }

    /// oracle: a body set spinning is not at rest, so it turns, and each setter returns 1; a body
    /// that stayed asleep would not move at all. A zero spin leaves it asleep, so a caller that
    /// stops a body every frame still lets it sleep.
    ///
    /// A box set 30 degrees off its face is woken, the overlap the setter made is pushed out
    /// without velocity, and the box topples back onto its face (its centre of mass is not over
    /// the edge it is left on, 30 < 45 degrees): it comes to rest at height 1/2, sunk by the
    /// compliant overlap of its four corners (`tests/analytic_displaced_overlap.rs`).
    #[test]
    fn a_setter_wakes_a_sleeping_body() {
        // SAFETY: the world pointers come from alice_physics_world_create and are destroyed here
        unsafe {
            let c = box_asleep_on_a_floor();
            let before = (&*c).bodies[0].rotation;
            let still = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            assert_eq!(alice_physics_body_set_angular_velocity(c, 0, still), 1);
            assert!((&*c).is_sleeping(0), "a zero spin woke it");
            let about_y = AliceVec3 {
                x: 0.0,
                y: 3.0,
                z: 0.0,
            };
            assert_eq!(alice_physics_body_set_angular_velocity(c, 0, about_y), 1);
            assert!(!(&*c).is_sleeping(0));
            for _ in 0..10 {
                alice_physics_world_step(c, 1.0 / 60.0);
            }
            assert_ne!((&*c).bodies[0].rotation, before, "not turned");
            alice_physics_world_destroy(c);

            // tilted 30 degrees about z: awake again, the lowest edge is pushed out of the floor
            // without velocity, and the box topples back onto its face and rests at height 1/2
            let c = box_asleep_on_a_floor();
            let (s, co) = (0.258_819_045_102_520_74, 0.965_925_826_289_068_3);
            let tilted = AliceQuat {
                x: 0.0,
                y: 0.0,
                z: s,
                w: co,
            };
            assert_eq!(alice_physics_body_set_rotation(c, 0, tilted), 1);
            assert!(!(&*c).is_sleeping(0));
            alice_physics_world_step(c, 1.0 / 60.0);
            let v = (&*c).bodies[0].velocity;
            let (vx, vy, vz) = (v.x.to_f64(), v.y.to_f64(), v.z.to_f64());
            let speed = (vx * vx + vy * vy + vz * vz).sqrt();
            assert!(
                speed <= 10.0 / 60.0,
                "pushed out with {speed} m/s, more than g dt"
            );
            for _ in 0..600 {
                alice_physics_world_step(c, 1.0 / 60.0);
            }
            // 1000 kg on four corners, each side's compliance alpha: (m g / 4) 2 alpha, to the
            // resolution 2^-64 of each alpha
            let alpha = crate::material::DEFAULT_CONTACT_COMPLIANCE.to_f64();
            let resolution = 1.0 / 18_446_744_073_709_551_616.0;
            let sink = 1000.0 * 10.0 / 4.0 * 2.0 * alpha * (1.0 + 2.0 * resolution / alpha);
            let y = (&*c).bodies[0].position.y.to_f64();
            assert!(
                (0.5 - y) >= -1e-12 && (0.5 - y) <= sink,
                "{y} against 0.5 sunk by {sink}"
            );
            alice_physics_world_destroy(c);
        }
    }

    /// oracle: (0.1, 0.2, 0.3, 0.9) has length sqrt 0.95, so each component comes back divided by
    /// it; a swapped or dropped component shows, since all four differ, and likewise (1, 2, 3)
    #[test]
    fn set_rotation_and_angular_velocity_reach_every_component_through_c() {
        // SAFETY: the world pointer comes from alice_physics_world_create and is destroyed at the
        // end; the out pointer is a local.
        unsafe {
            let c = alice_physics_world_create();
            let b = alice_physics_body_add_dynamic(
                c,
                AliceVec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                1.0,
            );
            let q = AliceQuat {
                x: 0.1,
                y: 0.2,
                z: 0.3,
                w: 0.9,
            };
            assert_eq!(alice_physics_body_set_rotation(c, b, q), 1);
            let mut out = AliceQuat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            };
            assert_eq!(alice_physics_body_get_rotation(c, b, &mut out), 1);
            let length = 0.95_f64.sqrt();
            for (got, want) in [
                (out.x, 0.1 / length),
                (out.y, 0.2 / length),
                (out.z, 0.3 / length),
                (out.w, 0.9 / length),
            ] {
                assert!((got - want).abs() < 1e-12, "{got} {want}");
            }
            let omega = AliceVec3 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            };
            assert_eq!(alice_physics_body_set_angular_velocity(c, b, omega), 1);
            let stored = (&*c).bodies[b as usize].angular_velocity;
            assert_eq!(stored, Vec3Fix::from_int(1, 2, 3));

            // refused: an unknown body, the zero quaternion, a component that is not finite
            assert_eq!(alice_physics_body_set_rotation(c, 99, q), 0);
            assert_eq!(alice_physics_body_set_angular_velocity(c, 99, omega), 0);
            let zero = AliceQuat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            };
            assert_eq!(alice_physics_body_set_rotation(c, b, zero), 0);
            let nan = AliceVec3 {
                x: f64::NAN,
                y: 0.0,
                z: 0.0,
            };
            assert_eq!(alice_physics_body_set_angular_velocity(c, b, nan), 0);
            assert_eq!(
                alice_physics_body_set_rotation(core::ptr::null_mut(), b, q),
                0
            );
            alice_physics_world_destroy(c);
        }
    }

    /// The C call builds the fluid the Rust API builds, every argument with its own value, and a
    /// bad value registers nothing.
    #[test]
    fn buoyancy_zone_through_c_equals_the_rust_api() {
        let v = |x: f64, y: f64, z: f64| AliceVec3 { x, y, z };
        let fx = |x: f64, y: f64, z: f64| {
            Vec3Fix::new(
                Fix128::from_f64(x),
                Fix128::from_f64(y),
                Fix128::from_f64(z),
            )
        };
        // SAFETY: the world pointer comes from alice_physics_world_create and is destroyed at
        // the end.
        unsafe {
            let c = alice_physics_world_create();
            // past the range of Fix128, on every argument and on either side
            let call = |p: &[f64; 10]| {
                alice_physics_world_add_buoyancy_zone(
                    c,
                    AliceVec3 {
                        x: p[0],
                        y: p[1],
                        z: p[2],
                    },
                    AliceVec3 {
                        x: p[3],
                        y: p[4],
                        z: p[5],
                    },
                    p[6],
                    p[7],
                    p[8],
                    p[9],
                )
            };
            let good = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5];
            for i in 0..good.len() {
                for value in [1e19, 1e30, f64::MAX, -1e19, -1e30, f64::MIN] {
                    let mut p = good;
                    p[i] = value;
                    assert_eq!(call(&p), u32::MAX, "argument {i} = {value}");
                }
            }
            let b = alice_physics_body_add_dynamic(c, v(0.5, 1.0, -0.25), 2.5);
            let add = |min: AliceVec3, density: f64| {
                alice_physics_world_add_buoyancy_zone(
                    c,
                    min,
                    v(6.0, 7.0, 8.0),
                    density,
                    1.5,
                    0.75,
                    0.3,
                )
            };
            assert_eq!(add(v(9.0, -4.0, -5.0), 1.25), u32::MAX);
            assert_eq!(add(v(-3.0, -4.0, -5.0), 0.0), u32::MAX);
            assert_eq!(add(v(-3.0, -4.0, -5.0), 1.25), 0);
            assert_eq!(
                alice_physics_world_add_buoyancy_zone(
                    core::ptr::null_mut(),
                    v(0.0, 0.0, 0.0),
                    v(1.0, 1.0, 1.0),
                    1.0,
                    1.0,
                    0.0,
                    0.0
                ),
                u32::MAX
            );

            let mut r = PhysicsWorld::new(SolverConfig::default());
            r.add_body(RigidBody::new_dynamic(
                fx(0.5, 1.0, -0.25),
                Fix128::from_f64(2.5),
            ));
            let zone = crate::buoyancy_zone::BuoyancyZone {
                shape: crate::buoyancy_zone::ZoneShape::Aabb {
                    min: fx(-3.0, -4.0, -5.0),
                    max: fx(6.0, 7.0, 8.0),
                },
                density_kg_m3: Fix128::from_f64(1.25),
                gravity: Fix128::from_f64(1.5),
                drag_linear: Fix128::from_f64(0.75),
                drag_quadratic: Fix128::from_f64(0.3),
            };
            r.add_participant(Box::new(
                crate::buoyancy_zone::BuoyancyZoneParticipant::new(zone),
            ))
            .expect("register");
            let world = &mut *c;
            let dt = Fix128::from_ratio(1, 60);
            for _ in 0..240 {
                world.step(dt).expect("nothing in this scene is refused");
                r.step(dt).expect("nothing in this scene is refused");
            }
            assert_eq!(world.bodies[b as usize].position, r.bodies[0].position);
            assert_eq!(world.snapshot_world(), r.snapshot_world());
            alice_physics_world_destroy(c);
        }
    }

    /// The C call builds the zone the Rust API builds, every argument with its own value, and a
    /// bad value registers nothing.
    #[test]
    fn rope_through_c_refuses_bad_values_and_reports_its_particles() {
        let v = |x: f64, y: f64, z: f64| AliceVec3 { x, y, z };
        let free = u32::MAX;
        // SAFETY: the world pointer comes from alice_physics_world_create and is destroyed at
        // the end; `out` holds the capacity it is given.
        unsafe {
            let c = alice_physics_world_create();
            let b = alice_physics_body_add_dynamic(c, v(1.0, 0.0, 0.0), 2.0);
            let (o, x) = (v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
            let add = |s, e, m, d| alice_physics_world_add_rope(c, s, e, 2, m, d, free, o, free, o);
            for value in [1e19, 1e30, f64::MAX, -1e19, -1e30, f64::MIN, f64::NAN] {
                let high = v(value, 0.0, 0.0);
                assert_eq!(add(high, x, 1.0, 1.0), u32::MAX, "start {value}");
                assert_eq!(add(o, high, 1.0, 1.0), u32::MAX, "end {value}");
                assert_eq!(add(o, x, value, 1.0), u32::MAX, "mass {value}");
                assert_eq!(add(o, x, 1.0, value), u32::MAX, "damping {value}");
            }
            assert_eq!(
                alice_physics_world_add_rope(c, o, x, 2, 1.0, 1.0, 9, o, free, o),
                u32::MAX
            );
            assert_eq!(
                alice_physics_world_add_rope(c, o, x, 2, 1.0, 1.0, free, o, b, o),
                0
            );
            let mut out = [v(9.0, 9.0, 9.0); 3];
            assert_eq!(
                alice_physics_world_rope_positions(c, 0, out.as_mut_ptr(), 2),
                3
            );
            assert_eq!(out[0].x, 9.0, "nothing written above capacity");
            assert_eq!(
                alice_physics_world_rope_positions(c, 0, out.as_mut_ptr(), 3),
                3
            );
            assert_eq!(out[2].x, 1.0);
            assert_eq!(
                alice_physics_world_rope_positions(c, 1, out.as_mut_ptr(), 3),
                u32::MAX
            );
            assert_eq!(
                alice_physics_world_rope_positions(c, 0, core::ptr::null_mut(), 3),
                u32::MAX
            );
            alice_physics_world_destroy(c);
        }
    }

    #[test]
    fn wind_zone_through_c_equals_the_rust_api() {
        let v = |x: f64, y: f64, z: f64| AliceVec3 { x, y, z };
        let fx = |x: f64, y: f64, z: f64| {
            Vec3Fix::new(
                Fix128::from_f64(x),
                Fix128::from_f64(y),
                Fix128::from_f64(z),
            )
        };
        // SAFETY: the world pointer comes from alice_physics_world_create and is destroyed at
        // the end.
        unsafe {
            let c = alice_physics_world_create();
            let b = alice_physics_body_add_dynamic(c, v(0.5, 1.0, -0.25), 2.5);
            let add = |min: AliceVec3, dir: AliceVec3, area: f64| {
                alice_physics_world_add_wind_zone(
                    c,
                    min,
                    v(6.0, 7.0, 8.0),
                    dir,
                    4.0,
                    1.5,
                    0.75,
                    1.25,
                    0.8,
                    area,
                )
            };
            assert_eq!(add(v(9.0, -4.0, -5.0), v(1.0, 2.0, -2.0), 0.6), u32::MAX);
            assert_eq!(add(v(-3.0, -4.0, -5.0), v(0.0, 0.0, 0.0), 0.6), u32::MAX);
            assert_eq!(add(v(-3.0, -4.0, -5.0), v(1.0, 2.0, -2.0), 0.0), u32::MAX);
            // past the range of Fix128, on every argument and on either side
            let call = |p: &[f64; 15]| {
                alice_physics_world_add_wind_zone(
                    c,
                    v(p[0], p[1], p[2]),
                    v(p[3], p[4], p[5]),
                    v(p[6], p[7], p[8]),
                    p[9],
                    p[10],
                    p[11],
                    p[12],
                    p[13],
                    p[14],
                )
            };
            let good = [
                -3.0, -4.0, -5.0, 6.0, 7.0, 8.0, 1.0, 2.0, -2.0, 4.0, 1.5, 0.75, 1.25, 0.8, 0.6,
            ];
            for i in 0..good.len() {
                for value in [1e19, 1e30, f64::MAX, -1e19, -1e30, f64::MIN] {
                    let mut p = good;
                    p[i] = value;
                    assert_eq!(call(&p), u32::MAX, "argument {i} = {value}");
                }
            }
            assert_eq!(add(v(-3.0, -4.0, -5.0), v(1.0, 2.0, -2.0), 0.6), 0);
            assert_eq!(
                alice_physics_world_add_wind_zone(
                    core::ptr::null_mut(),
                    v(0.0, 0.0, 0.0),
                    v(1.0, 1.0, 1.0),
                    v(1.0, 0.0, 0.0),
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0
                ),
                u32::MAX
            );

            let mut r = PhysicsWorld::new(SolverConfig::default());
            r.add_body(RigidBody::new_dynamic(
                fx(0.5, 1.0, -0.25),
                Fix128::from_f64(2.5),
            ));
            let zone = crate::wind_zone::WindZone {
                shape: crate::buoyancy_zone::ZoneShape::Aabb {
                    min: fx(-3.0, -4.0, -5.0),
                    max: fx(6.0, 7.0, 8.0),
                },
                air_density_kg_m3: Fix128::from_f64(1.25),
                direction: fx(1.0, 2.0, -2.0).try_normalize().expect("direction"),
                base_speed_m_s: Fix128::from_f64(4.0),
                turbulence_amplitude: Fix128::from_f64(1.5),
                gust_frequency_hz: Fix128::from_f64(0.75),
                drag_coefficient: Fix128::from_f64(0.8),
                reference_area_m2: Fix128::from_f64(0.6),
            };
            r.add_participant(Box::new(crate::wind_zone::WindZoneParticipant::new(zone)))
                .expect("register");
            let world = &mut *c;
            let dt = Fix128::from_ratio(1, 60);
            for _ in 0..240 {
                world.step(dt).expect("nothing in this scene is refused");
                r.step(dt).expect("nothing in this scene is refused");
            }
            assert_eq!(world.bodies[b as usize].position, r.bodies[0].position);
            assert_eq!(world.snapshot_world(), r.snapshot_world());
            alice_physics_world_destroy(c);
        }
    }

    /// The C entry points for materials and magnets build the same world as the Rust API: a
    /// registered material, a body of it hitting a resting body and a magnet, with distinct values
    /// for every argument, stepped 60 times, end bit-equal (a swapped argument would differ, the
    /// hit makes the material's values matter); bad values give the failure value.
    #[test]
    fn magnet_and_material_through_c_equal_the_rust_api() {
        let v = |x: f64, y: f64, z: f64| AliceVec3 { x, y, z };
        // SAFETY: the world pointer comes from alice_physics_world_create and is destroyed at
        // the end; every out pointer is a local.
        unsafe {
            let c = alice_physics_world_create();
            let b = alice_physics_body_add_dynamic(c, v(0.05, 0.3, 0.0), 0.004);
            assert_eq!(alice_physics_body_set_collision_radius(c, b, 0.005), 1);
            // a resting ball in its path: the hit makes the material's friction and
            // restitution matter
            let hit = alice_physics_body_add_dynamic(c, v(0.08, 0.3, 0.0), 0.004);
            assert_eq!(alice_physics_body_set_collision_radius(c, hit, 0.005), 1);
            assert_eq!(alice_physics_body_set_velocity(c, b, v(0.6, 0.0, 0.0)), 1);
            let m = alice_physics_world_register_material(c, 0.35, 0.25);
            assert_eq!(m, 1);
            assert_eq!(alice_physics_body_set_material(c, b, m), 1);
            let f = alice_physics_world_add_magnet(
                c,
                v(0.0, 0.25, 0.01),
                v(0.2, 0.7, 0.1),
                0.02,
                m,
                2.5,
                1.2e6,
                7700.0,
            );
            assert_eq!(f, 0);
            assert_eq!(
                alice_physics_world_add_magnet(
                    c,
                    v(0.0, 0.0, 0.0),
                    v(0.0, 1.0, 0.0),
                    -1.0,
                    m,
                    2.5,
                    1.2e6,
                    7700.0
                ),
                u32::MAX
            );
            assert_eq!(
                alice_physics_world_register_material(c, -0.1, 0.2),
                u32::MAX
            );
            assert_eq!(alice_physics_body_set_material(c, 99, m), 0);
            assert_eq!(alice_physics_body_set_material(c, b, 70_000), 0);

            let mut r = PhysicsWorld::new(SolverConfig::default());
            let rb = r.add_body(RigidBody::new_dynamic(
                v(0.05, 0.3, 0.0).to_vec3fix(),
                Fix128::from_f64(0.004),
            ));
            r.set_body_collision_radius(rb, Fix128::from_f64(0.005));
            let rhit = r.add_body(RigidBody::new_dynamic(
                v(0.08, 0.3, 0.0).to_vec3fix(),
                Fix128::from_f64(0.004),
            ));
            r.set_body_collision_radius(rhit, Fix128::from_f64(0.005));
            r.bodies[rb].velocity = v(0.6, 0.0, 0.0).to_vec3fix();
            let rm = r
                .material_table
                .register(crate::material::PhysicsMaterial::new(
                    0,
                    Fix128::from_f64(0.35),
                    Fix128::from_f64(0.25),
                ));
            r.set_body_material(rb, rm);
            r.add_force_field(crate::force::ForceFieldInstance::new(
                crate::force::ForceField::InducedDipole {
                    position: v(0.0, 0.25, 0.01).to_vec3fix(),
                    moment: v(0.2, 0.7, 0.1).to_vec3fix(),
                    radius: Fix128::from_f64(0.02),
                    material: rm,
                    response: crate::electromagnetic::MagneticResponse {
                        chi_eff: Fix128::from_f64(2.5),
                        saturation_magnetization: Fix128::from_f64(1.2e6),
                    },
                    density: Fix128::from_f64(7700.0),
                },
            ));
            for _ in 0..60 {
                assert_eq!(alice_physics_world_step(c, 1.0 / 120.0), 1);
                r.step(Fix128::from_f64(1.0 / 120.0))
                    .expect("nothing in this scene is refused");
            }
            let cw = &*c;
            assert_eq!(cw.bodies[b as usize].position, r.bodies[rb].position);
            assert_eq!(cw.bodies[b as usize].velocity, r.bodies[rb].velocity);
            assert_eq!(cw.bodies[hit as usize].position, r.bodies[rhit].position);
            assert_eq!(cw.bodies[hit as usize].velocity, r.bodies[rhit].velocity);
            // the hit happened: the resting ball was pushed along +x
            assert!(cw.bodies[hit as usize].velocity.x > Fix128::ZERO);
            alice_physics_world_destroy(c);
        }
    }

    /// The C axis-lock entries set the lock the Rust API sets (bits as in
    /// [`crate::axis_lock::AxisLock`]) and read it back; a null world, an
    /// unknown body and a seventh bit give the failure value.
    #[test]
    fn axis_lock_through_c_equals_the_rust_api() {
        let v = |x: f64, y: f64, z: f64| AliceVec3 { x, y, z };
        // SAFETY: the world pointer comes from alice_physics_world_create and is destroyed at
        // the end; the null pointer is only passed to entries that check it.
        unsafe {
            let c = alice_physics_world_create();
            let b = alice_physics_body_add_dynamic(c, v(0.0, 10.0, 0.0), 1.0);
            assert_eq!(alice_physics_body_axis_lock(c, b), 0);
            assert_eq!(alice_physics_body_set_axis_lock(c, b, 28), 1);
            assert_eq!(alice_physics_body_axis_lock(c, b), 28);
            assert_eq!(
                (*c).body_axis_lock(b as usize),
                Some(
                    crate::axis_lock::AxisLock::LINEAR_Z
                        | crate::axis_lock::AxisLock::ANGULAR_X
                        | crate::axis_lock::AxisLock::ANGULAR_Y
                )
            );
            assert_eq!(alice_physics_body_set_axis_lock(c, b, 64), 0);
            assert_eq!(alice_physics_body_set_axis_lock(c, 99, 4), 0);
            assert_eq!(alice_physics_body_axis_lock(c, 99), u32::MAX);
            assert_eq!(
                alice_physics_body_set_axis_lock(core::ptr::null_mut(), b, 4),
                0
            );
            assert_eq!(alice_physics_body_axis_lock(core::ptr::null(), b), u32::MAX);
            assert_eq!(alice_physics_body_axis_lock(c, b), 28);
            alice_physics_world_destroy(c);
        }
    }

    #[test]
    fn version_string_matches_cargo_pkg_version() {
        // SAFETY: `alice_physics_version` returns a NUL-terminated static
        // string owned by the binary.
        let s = unsafe { std::ffi::CStr::from_ptr(alice_physics_version()) };
        assert_eq!(s.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn test_vec3_conversion_roundtrip() {
        let original = Vec3Fix::new(
            Fix128::from_f64(1.5),
            Fix128::from_f64(-2.25),
            Fix128::from_f64(3.75),
        );
        let c = AliceVec3::from_vec3fix(original);
        let back = c.to_vec3fix();
        assert_eq!(original.x.hi, back.x.hi);
        assert_eq!(original.y.hi, back.y.hi);
        assert_eq!(original.z.hi, back.z.hi);
    }

    #[test]
    fn test_world_create_destroy() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            assert!(!world.is_null());
            assert_eq!(alice_physics_world_body_count(world), 0);
            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_world_destroy_null() {
        // SAFETY: Null pointer is explicitly handled by the C API.
        unsafe {
            alice_physics_world_destroy(std::ptr::null_mut());
        }
    }

    #[test]
    fn test_world_create_with_config() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let config = alice_physics_config_default();
            let world = alice_physics_world_create_with_config(config);
            assert!(!world.is_null());
            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_body_add_and_get() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            let pos = AliceVec3 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            };
            let id = alice_physics_body_add_dynamic(world, pos, 1.0);
            assert_eq!(id, 0);
            assert_eq!(alice_physics_world_body_count(world), 1);

            let mut out = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            let ok = alice_physics_body_get_position(world, id, &mut out);
            assert_eq!(ok, 1);
            assert!((out.x - 1.0).abs() < 1e-10);
            assert!((out.y - 2.0).abs() < 1e-10);
            assert!((out.z - 3.0).abs() < 1e-10);

            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_body_get_invalid_id() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            let mut out = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            let ok = alice_physics_body_get_position(world, 999, &mut out);
            assert_eq!(ok, 0);
            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_null_world_safety() {
        // SAFETY: Null pointers are explicitly handled by the C API.
        unsafe {
            let null: *mut PhysicsWorld = std::ptr::null_mut();
            assert_eq!(alice_physics_world_body_count(null), 0);
            assert_eq!(alice_physics_world_step(null, 0.016), 0);
            assert_eq!(alice_physics_world_step_n(null, 0.016, 10), 0);

            let pos = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            assert_eq!(alice_physics_body_add_dynamic(null, pos, 1.0), u32::MAX);
        }
    }

    #[test]
    fn test_step_and_gravity() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            let pos = AliceVec3 {
                x: 0.0,
                y: 10.0,
                z: 0.0,
            };
            let id = alice_physics_body_add_dynamic(world, pos, 1.0);

            for _ in 0..60 {
                alice_physics_world_step(world, 1.0 / 60.0);
            }

            let mut out = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            alice_physics_body_get_position(world, id, &mut out);
            assert!(out.y < 10.0, "Body should fall under gravity, y={}", out.y);

            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_batch_positions() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            let p1 = AliceVec3 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            };
            let p2 = AliceVec3 {
                x: 4.0,
                y: 5.0,
                z: 6.0,
            };
            alice_physics_body_add_static(world, p1);
            alice_physics_body_add_static(world, p2);

            let mut buf = [0.0f64; 6];
            let ok = alice_physics_world_get_positions_batch(world, buf.as_mut_ptr(), 6);
            assert_eq!(ok, 1);
            assert!((buf[0] - 1.0).abs() < 1e-10);
            assert!((buf[1] - 2.0).abs() < 1e-10);
            assert!((buf[2] - 3.0).abs() < 1e-10);
            assert!((buf[3] - 4.0).abs() < 1e-10);
            assert!((buf[4] - 5.0).abs() < 1e-10);
            assert!((buf[5] - 6.0).abs() < 1e-10);

            // Insufficient capacity
            let fail = alice_physics_world_get_positions_batch(world, buf.as_mut_ptr(), 3);
            assert_eq!(fail, 0);

            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_state_serialization_ffi() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            let pos = AliceVec3 {
                x: 0.0,
                y: 10.0,
                z: 0.0,
            };
            alice_physics_body_add_dynamic(world, pos, 1.0);

            // Serialize
            let mut len: u32 = 0;
            let data = alice_physics_state_serialize(world, &mut len);
            assert!(!data.is_null());
            assert!(len > 0);

            // Deserialize into same world
            let ok = alice_physics_state_deserialize(world, data, len);
            assert_eq!(ok, 1);

            // Free
            alice_physics_state_free(data, len);
            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_impulse_application() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            alice_physics_world_set_gravity(world, 0.0, 0.0, 0.0);
            let pos = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            let id = alice_physics_body_add_dynamic(world, pos, 1.0);

            let impulse = AliceVec3 {
                x: 10.0,
                y: 0.0,
                z: 0.0,
            };
            alice_physics_body_apply_impulse(world, id, impulse);
            alice_physics_world_step(world, 1.0 / 60.0);

            let mut out = AliceVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            alice_physics_body_get_position(world, id, &mut out);
            assert!(out.x > 0.0, "Impulse should move body right, x={}", out.x);

            alice_physics_world_destroy(world);
        }
    }

    #[test]
    fn test_body_info() {
        // SAFETY: All pointers are created/destroyed within this test scope.
        unsafe {
            let world = alice_physics_world_create();
            let pos = AliceVec3 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            };
            let id = alice_physics_body_add_sensor(world, pos);

            let mut info = std::mem::zeroed::<AliceBodyInfo>();
            let ok = alice_physics_body_get_info(world, id, &mut info);
            assert_eq!(ok, 1);
            assert_eq!(info.is_sensor, 1);
            assert!((info.position.x - 1.0).abs() < 1e-10);

            alice_physics_world_destroy(world);
        }
    }

    /// FFI contract test (Phase F 11.3): verifies deterministic
    /// gravity fall through the C ABI so Unity/UE5 host integrations
    /// can be checked against a Rust-side reference.
    ///
    /// The Rust side runs the reference invocation and asserts on
    /// bracketing tolerances that describe the current behaviour;
    /// Unity/UE5 binding tests must reproduce the same
    /// `(x, y, z)` final position to within these brackets. Once
    /// the Fix128 output is pinned in a follow-up, the tolerances
    /// will be replaced with byte-for-byte assertions.
    #[test]
    fn ffi_contract_gravity_fall_deterministic() {
        // SAFETY: All FFI pointers are created and destroyed within
        // this test scope; no aliasing occurs because no other test
        // touches the returned world pointer.
        unsafe {
            let world = alice_physics_world_create();
            let pos = AliceVec3 {
                x: 0.0,
                y: 10.0,
                z: 0.0,
            };
            let mass = 1.0_f64;
            let id = alice_physics_body_add_dynamic(world, pos, mass);

            // 60 steps at 60 Hz = 1 s under default gravity.
            for _ in 0..60 {
                let _ = alice_physics_world_step(world, 1.0 / 60.0);
            }

            let mut info = std::mem::zeroed::<AliceBodyInfo>();
            let ok = alice_physics_body_get_info(world, id, &mut info);
            assert_eq!(ok, 1);

            // Reference contract:
            // - Body must fall (y strictly less than starting height).
            // - No horizontal drift under vertical gravity.
            // - Final y is bounded below by a conservative lower limit
            //   (well within the physically plausible range for 1 s of
            //   uniform gravity ≈ -9.81 m/s² over one-second flight).
            assert!(
                info.position.y < 10.0,
                "body must fall under gravity, got y={}",
                info.position.y
            );
            assert!(
                info.position.y > -20.0,
                "final y out of expected range, got y={}",
                info.position.y
            );
            assert!(
                info.position.x.abs() < 1e-9,
                "no horizontal drift expected, got x={}",
                info.position.x
            );
            assert!(
                info.position.z.abs() < 1e-9,
                "no horizontal drift expected, got z={}",
                info.position.z
            );

            // Phase F 11.3 body: byte-for-byte determinism gate.
            // Read the Fix128 hi/lo raw pair via the dedicated FFI
            // getter and verify that a second identical simulation
            // produces the exact same hi/lo pair — this is the runtime
            // contract that Unity/UE5 host bindings must satisfy.
            let mut raw = std::mem::zeroed::<AliceVec3Fix128Raw>();
            let ok_raw = alice_physics_body_get_position_fix128_raw(world, id, &mut raw);
            assert_eq!(ok_raw, 1, "raw fix128 getter must succeed");

            let world2 = alice_physics_world_create();
            let pos2 = AliceVec3 {
                x: 0.0,
                y: 10.0,
                z: 0.0,
            };
            let id2 = alice_physics_body_add_dynamic(world2, pos2, mass);
            for _ in 0..60 {
                let _ = alice_physics_world_step(world2, 1.0 / 60.0);
            }
            let mut raw2 = std::mem::zeroed::<AliceVec3Fix128Raw>();
            let ok_raw2 = alice_physics_body_get_position_fix128_raw(world2, id2, &mut raw2);
            assert_eq!(
                ok_raw2, 1,
                "raw fix128 getter must succeed on the replay world"
            );
            alice_physics_world_destroy(world2);

            assert_eq!(raw.x.hi, raw2.x.hi, "byte-for-byte determinism (x.hi)");
            assert_eq!(raw.x.lo, raw2.x.lo, "byte-for-byte determinism (x.lo)");
            assert_eq!(raw.y.hi, raw2.y.hi, "byte-for-byte determinism (y.hi)");
            assert_eq!(raw.y.lo, raw2.y.lo, "byte-for-byte determinism (y.lo)");
            assert_eq!(raw.z.hi, raw2.z.hi, "byte-for-byte determinism (z.hi)");
            assert_eq!(raw.z.lo, raw2.z.lo, "byte-for-byte determinism (z.lo)");

            // Golden pin: the exact raw pair produced by this scenario
            // (dynamic body at y=10, mass 1, 60 steps of 1/60 s under default
            // gravity). Unity / UE5 host bindings replay the same scenario and
            // must read back these six values; any solver-side change that
            // moves them is a determinism break and must bump the golden
            // together with a CHANGELOG entry.
            // v1.0.1 pin: (8, 6_631_112_686_738_674_129) = y 8.36 — the
            // per-substep damping bug (terminal velocity ≈ 2 m/s).
            // 1.2.0 pin: y = 10 − 4.1406 = 5.8594, the discrete closed form
            // of frame damping with 8 substeps (`tests/analytic_physics.rs`,
            // `default_config_free_fall_reaches_analytic_within_frame_damping`).
            // y.lo 15_853_912_786_096_156_128 → 15_853_912_786_096_175_825:
            // XPBD derives the velocity as the predicted velocity plus the
            // position correction / h (only the low bits move).
            // Damping a rate per second, default 0: no damping, so y is the
            // discrete free fall of 480 substeps of h = 1/480 s under g = 10:
            // 10 − g h² n(n+1)/2 = 10 − 10 · 481 / 960 = 479/96 = 4.98958…
            // (y.lo 5 / 15_853_912_786_096_175_825 → 4 / 18_254_590_489_608_412_774;
            // 2321 units of 2⁻⁶⁴ above the exact 479/96, the rounding of h = 1/480)
            // The product rounded to nearest, ties to even, instead of floored:
            // y.lo 18_254_590_489_608_412_774 → 18_254_590_489_608_413_018, 2565 units
            // above 479/96 (the 480 products of the fall each round up to half a unit
            // where they floored)
            const GOLDEN: [(i64, u64); 3] = [(0, 0), (4, 18_254_590_489_608_413_018), (0, 0)];
            let y = raw.y.hi as f64 + raw.y.lo as f64 / (1u128 << 64) as f64;
            assert!((y - 479.0 / 96.0).abs() < 1e-9, "FFI free fall y = {y}");
            assert_eq!(
                [
                    (raw.x.hi, raw.x.lo),
                    (raw.y.hi, raw.y.lo),
                    (raw.z.hi, raw.z.lo)
                ],
                GOLDEN,
                "FFI free-fall golden raw Fix128 pair drifted"
            );

            alice_physics_world_destroy(world);
        }
    }

    // ---- panic isolation (1.2.0) ----------------------------------------

    #[test]
    fn ffi_guard_turns_panic_into_sentinel_and_message() {
        guard::clear_last_error();
        let v = ffi_guard(u32::MAX, || {
            if true {
                panic!("boom {}", 42);
            }
            7
        });
        assert_eq!(v, u32::MAX);
        let msg = guard::take_last_error().expect("message recorded");
        assert!(msg.contains("boom 42"), "{msg}");
        assert!(guard::take_last_error().is_none(), "take clears the slot");
        assert_eq!(ffi_guard(0u8, || 1u8), 1);
        assert!(guard::take_last_error().is_none());
    }

    #[test]
    fn last_error_ffi_round_trips_through_c_string() {
        guard::clear_last_error();
        assert!(alice_physics_last_error().is_null());
        guard::set_last_error("alice-physics FFI panic: index 7 out of range");
        let p = alice_physics_last_error();
        assert!(!p.is_null());
        let text = unsafe { std::ffi::CStr::from_ptr(p) }
            .to_str()
            .expect("utf-8")
            .to_owned();
        assert_eq!(text, "alice-physics FFI panic: index 7 out of range");
        unsafe { alice_physics_string_free(p) };
        // take semantics: gone after one read
        assert!(alice_physics_last_error().is_null());
        guard::set_last_error("x");
        alice_physics_clear_last_error();
        assert!(alice_physics_last_error().is_null());
        // null is a no-op for the free
        unsafe { alice_physics_string_free(std::ptr::null_mut()) };
    }

    #[test]
    fn hostile_inputs_return_sentinels_without_unwinding() {
        // null world everywhere → sentinel, never a panic reaching the caller
        let null = std::ptr::null_mut::<PhysicsWorld>();
        unsafe {
            assert_eq!(alice_physics_world_step(null, 1.0 / 60.0), 0);
            assert_eq!(alice_physics_world_step_n(null, 1.0 / 60.0, 5), 0);
            assert_eq!(alice_physics_world_body_count(null), 0);
            assert_eq!(
                alice_physics_body_add_static(
                    null,
                    AliceVec3 {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0
                    }
                ),
                u32::MAX
            );
            alice_physics_world_set_gravity(null, 0.0, -1.0, 0.0);
            alice_physics_world_set_substeps(null, 3);
            alice_physics_world_destroy(null);
        }
        // zero substeps then step: the world must survive (dt / 0 → ZERO → no substep)
        let world = alice_physics_world_create();
        unsafe {
            alice_physics_world_set_substeps(world, 0);
            alice_physics_body_add_dynamic(
                world,
                AliceVec3 {
                    x: 0.0,
                    y: 5.0,
                    z: 0.0,
                },
                1.0,
            );
            assert_eq!(alice_physics_world_step(world, 1.0 / 60.0), 1);
            // NaN / infinite dt is clamped by Fix128::from_f64, not a panic
            assert_eq!(alice_physics_world_step(world, f64::NAN), 1);
            assert_eq!(alice_physics_world_step(world, f64::INFINITY), 1);
            assert_eq!(alice_physics_world_step(world, f64::NEG_INFINITY), 1);
            // garbage state
            let junk = [0xFFu8; 13];
            assert_eq!(alice_physics_state_deserialize(world, junk.as_ptr(), 13), 0);
            alice_physics_world_destroy(world);
        }
    }

    // ---- collision radius, shapes, static colliders, joints ----------

    fn v(x: f64, y: f64, z: f64) -> AliceVec3 {
        AliceVec3 { x, y, z }
    }

    fn fx(x: f64) -> Fix128 {
        Fix128::from_f64(x)
    }

    fn vf(x: f64, y: f64, z: f64) -> Vec3Fix {
        Vec3Fix::new(fx(x), fx(y), fx(z))
    }

    /// Two bodies in a fresh world, and the same world built through the
    /// Rust API, for bit-for-bit comparison.
    unsafe fn twin_worlds() -> (*mut PhysicsWorld, PhysicsWorld) {
        let world = alice_physics_world_create();
        alice_physics_body_add_static(world, v(0.0, 0.0, 0.0));
        alice_physics_body_add_dynamic(world, v(2.0, 0.0, 0.0), 1.0);
        let mut rust = PhysicsWorld::new(SolverConfig::default());
        rust.add_body(RigidBody::new_static(Vec3Fix::ZERO));
        rust.add_body(RigidBody::new_dynamic(vf(2.0, 0.0, 0.0), Fix128::ONE));
        (world, rust)
    }

    fn same_state(a: &PhysicsWorld, b: &PhysicsWorld) {
        assert_eq!(a.bodies.len(), b.bodies.len());
        for (x, y) in a.bodies.iter().zip(&b.bodies) {
            assert_eq!(
                (
                    x.position,
                    x.velocity,
                    x.rotation,
                    x.inv_mass,
                    x.inv_inertia
                ),
                (
                    y.position,
                    y.velocity,
                    y.rotation,
                    y.inv_mass,
                    y.inv_inertia
                )
            );
        }
        assert_eq!(a.joints, b.joints);
        assert_eq!(a.static_collider_count(), b.static_collider_count());
    }

    /// oracle: each binding call does what the Rust API call with the same
    /// values does — the worlds stay bit-identical through 30 steps.
    #[test]
    fn binding_calls_match_the_rust_api_bit_for_bit() {
        unsafe {
            let (world, mut rust) = twin_worlds();
            let w = &mut *world;

            assert_eq!(alice_physics_body_set_collision_radius(world, 1, 0.5), 1);
            rust.set_body_collision_radius(1, fx(0.5));

            let cube = AlicePhysicsShape {
                kind: 0,
                a: 0.5,
                b: 0.5,
                c: 0.5,
            };
            let id = alice_physics_body_add_shaped(world, cube, 2.0, v(5.0, 3.0, 0.0));
            assert_eq!(id, 2);
            let rust_cube = crate::shape::Shape::Box {
                half_extents: vf(0.5, 0.5, 0.5),
            };
            rust.add_shaped_body(&rust_cube, fx(2.0), vf(5.0, 3.0, 0.0))
                .unwrap();

            let cyl = AlicePhysicsShape {
                kind: 1,
                a: 0.25,
                b: 1.0,
                c: 0.0,
            };
            assert_eq!(alice_physics_body_set_shape(world, 1, cyl), 1);
            let rust_cyl = crate::shape::Shape::Cylinder {
                radius: fx(0.25),
                half_height: Fix128::ONE,
            };
            assert!(rust.set_body_shape(1, &rust_cyl));

            assert_eq!(
                alice_physics_static_add_plane(world, v(0.0, 2.0, 0.0), -1.0),
                0
            );
            rust.add_static_collider(crate::static_collider::StaticCollider::Plane(
                crate::plane_collider::PlaneCollider::new(Vec3Fix::UNIT_Y, -Fix128::ONE),
            ));

            assert_eq!(
                alice_physics_joint_add_ball(world, 0, 1, v(0.0, 0.0, 0.0), v(-2.0, 0.0, 0.0)),
                0
            );
            rust.add_joint(Joint::Ball(BallJoint::new(
                0,
                1,
                Vec3Fix::ZERO,
                vf(-2.0, 0.0, 0.0),
            )));
            assert_eq!(
                alice_physics_joint_add_spring(
                    world,
                    1,
                    2,
                    v(0.0, 0.0, 0.0),
                    v(0.0, 0.0, 0.0),
                    3.0,
                    50.0,
                    0.5
                ),
                1
            );
            rust.add_joint(Joint::Spring(SpringJoint::new(
                1,
                2,
                Vec3Fix::ZERO,
                Vec3Fix::ZERO,
                fx(3.0),
                fx(50.0),
                fx(0.5),
            )));
            assert_eq!(alice_physics_joint_count(world), 2);
            assert_eq!(alice_physics_static_count(world), 1);

            let dt = Fix128::from_ratio(1, 60);
            for _ in 0..30 {
                assert_eq!(alice_physics_world_step(world, 1.0 / 60.0), 1);
                rust.step(dt).expect("nothing in this scene is refused");
            }
            same_state(w, &rust);
            alice_physics_world_destroy(world);
        }
    }

    /// oracle: hinge / fixed / slider joints and the mesh colliders reach
    /// the world with the values given (axes normalised, rotation
    /// normalised), and removal shifts or swaps as documented.
    #[test]
    fn joint_and_static_constructors_store_what_was_passed() {
        unsafe {
            let (world, _) = twin_worlds();
            alice_physics_body_add_dynamic(world, v(0.0, 5.0, 0.0), 1.0);
            let h = alice_physics_joint_add_hinge(
                world,
                0,
                1,
                v(0.0, 0.0, 0.0),
                v(1.0, 0.0, 0.0),
                v(0.0, 0.0, 3.0),
                v(0.0, 0.0, 1.0),
            );
            let f = alice_physics_joint_add_fixed(
                world,
                0,
                2,
                v(0.0, 0.0, 0.0),
                v(0.0, 0.0, 0.0),
                AliceQuat {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    w: 2.0,
                },
            );
            let s = alice_physics_joint_add_slider(
                world,
                1,
                2,
                v(2.0, 0.0, 0.0),
                v(0.0, 0.0, 0.0),
                v(0.0, 0.0, 0.0),
            );
            assert_eq!((h, f, s), (0, 1, 2));
            let w = &*world;
            match w.joints[0] {
                Joint::Hinge(j) => {
                    assert_eq!((j.body_a, j.body_b), (0, 1));
                    assert_eq!(j.local_axis_a, Vec3Fix::UNIT_Z);
                    assert_eq!(j.local_anchor_b, vf(1.0, 0.0, 0.0));
                }
                other => panic!("expected a hinge, got {other:?}"),
            }
            match w.joints[1] {
                Joint::Fixed(j) => assert_eq!(j.relative_rotation, QuatFix::IDENTITY),
                other => panic!("expected a fixed joint, got {other:?}"),
            }
            match w.joints[2] {
                Joint::Slider(j) => assert_eq!(j.local_axis, Vec3Fix::UNIT_X),
                other => panic!("expected a slider, got {other:?}"),
            }
            assert_eq!(alice_physics_joint_remove(world, 0), 1);
            assert_eq!(alice_physics_joint_count(world), 2);
            let w = &*world;
            assert!(
                matches!(w.joints[0], Joint::Slider(_)),
                "the last joint moves into the hole"
            );

            let heights = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
            assert_eq!(
                alice_physics_static_add_heightfield(
                    world,
                    heights.as_ptr(),
                    3,
                    2,
                    1.0,
                    v(0.0, 0.0, 0.0)
                ),
                0
            );
            let verts = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
            let idx = [0u32, 1, 2];
            assert_eq!(
                alice_physics_static_add_trimesh(world, verts.as_ptr(), 3, idx.as_ptr(), 3),
                1
            );
            assert_eq!(alice_physics_static_count(world), 2);
            assert_eq!(alice_physics_static_remove(world, 0), 1);
            assert_eq!(alice_physics_static_count(world), 1);
            alice_physics_world_destroy(world);
        }
    }

    /// Every refused argument returns the sentinel and leaves the world as
    /// it was; nothing panics (a panic would have set the error slot).
    #[test]
    fn binding_calls_refuse_bad_arguments_without_touching_the_world() {
        unsafe {
            let (world, _) = twin_worlds();
            alice_physics_clear_last_error();
            let nan = f64::NAN;
            let null: *mut PhysicsWorld = std::ptr::null_mut();
            let unit = AlicePhysicsShape {
                kind: 0,
                a: 1.0,
                b: 1.0,
                c: 1.0,
            };
            let q1 = AliceQuat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 1.0,
            };
            let o = v(0.0, 0.0, 0.0);

            for r in [0.0, -1.0, nan, f64::INFINITY] {
                assert_eq!(
                    alice_physics_body_set_collision_radius(world, 1, r),
                    0,
                    "radius {r}"
                );
            }
            assert_eq!(alice_physics_body_set_collision_radius(world, 9, 1.0), 0);
            assert_eq!(alice_physics_body_set_collision_radius(null, 0, 1.0), 0);
            assert_eq!(alice_physics_body_clear_collision_radius(world, 9), 0);

            let bad_shapes = [
                AlicePhysicsShape { kind: 6, ..unit },
                AlicePhysicsShape { a: 0.0, ..unit },
                AlicePhysicsShape { c: nan, ..unit },
                AlicePhysicsShape {
                    kind: 5,
                    a: 1.0,
                    b: 1.0,
                    c: 0.0,
                },
            ];
            for s in bad_shapes {
                assert_eq!(alice_physics_body_add_shaped(world, s, 1.0, o), u32::MAX);
                assert_eq!(alice_physics_body_set_shape(world, 1, s), 0);
            }
            assert_eq!(alice_physics_body_add_shaped(world, unit, 0.0, o), u32::MAX);
            assert_eq!(
                alice_physics_body_add_shaped(world, unit, 1.0, v(nan, 0.0, 0.0)),
                u32::MAX
            );
            assert_eq!(alice_physics_body_set_shape(world, 9, unit), 0);

            assert_eq!(alice_physics_static_add_plane(world, o, 0.0), u32::MAX);
            assert_eq!(
                alice_physics_static_add_plane(world, v(0.0, 1.0, 0.0), nan),
                u32::MAX
            );
            let hs = [0.0; 4];
            assert_eq!(
                alice_physics_static_add_heightfield(world, hs.as_ptr(), 1, 4, 1.0, o),
                u32::MAX
            );
            assert_eq!(
                alice_physics_static_add_heightfield(world, hs.as_ptr(), 2, 2, 0.0, o),
                u32::MAX
            );
            assert_eq!(
                alice_physics_static_add_heightfield(world, std::ptr::null(), 2, 2, 1.0, o),
                u32::MAX
            );
            let vs = [0.0; 9];
            assert_eq!(
                alice_physics_static_add_trimesh(world, vs.as_ptr(), 3, [0u32, 1, 3].as_ptr(), 3),
                u32::MAX
            );
            assert_eq!(
                alice_physics_static_add_trimesh(world, vs.as_ptr(), 3, [0u32, 1].as_ptr(), 2),
                u32::MAX
            );
            assert_eq!(
                alice_physics_static_add_trimesh(world, vs.as_ptr(), 0, [0u32, 1, 2].as_ptr(), 3),
                u32::MAX
            );
            assert_eq!(alice_physics_static_remove(world, 0), 0);

            assert_eq!(
                alice_physics_joint_add_ball(world, 1, 1, o, o),
                u32::MAX,
                "self joint"
            );
            assert_eq!(
                alice_physics_joint_add_ball(world, 0, 9, o, o),
                u32::MAX,
                "unknown body"
            );
            assert_eq!(
                alice_physics_joint_add_ball(world, 0, 1, v(nan, 0.0, 0.0), o),
                u32::MAX
            );
            assert_eq!(
                alice_physics_joint_add_hinge(world, 0, 1, o, o, o, v(0.0, 0.0, 1.0)),
                u32::MAX,
                "zero axis"
            );
            assert_eq!(
                alice_physics_joint_add_fixed(world, 0, 1, o, o, AliceQuat { w: 0.0, ..q1 }),
                u32::MAX,
                "zero rotation"
            );
            assert_eq!(
                alice_physics_joint_add_slider(world, 0, 1, o, o, o),
                u32::MAX,
                "zero axis"
            );
            assert_eq!(
                alice_physics_joint_add_spring(world, 0, 1, o, o, 1.0, 0.0, 0.0),
                u32::MAX,
                "stiffness 0"
            );
            assert_eq!(
                alice_physics_joint_add_spring(world, 0, 1, o, o, -1.0, 1.0, 0.0),
                u32::MAX,
                "rest < 0"
            );
            assert_eq!(alice_physics_joint_add_ball(null, 0, 1, o, o), u32::MAX);
            assert_eq!(alice_physics_joint_remove(world, 0), 0);
            assert_eq!(alice_physics_joint_count(null), 0);
            assert_eq!(alice_physics_static_count(null), 0);

            let w = &*world;
            assert_eq!(w.bodies.len(), 2);
            assert!(w.joints.is_empty());
            assert_eq!(w.static_collider_count(), 0);
            assert!(
                alice_physics_last_error().is_null(),
                "a refusal must not come from a caught panic"
            );
            alice_physics_world_destroy(world);
        }
    }

    // ------------------------------------------------------------------
    // World queries and body observation
    // ------------------------------------------------------------------

    /// The query scene through the C ABI and the same scene through the Rust
    /// API: a static body of collision radius 1 at (0, 0, 10), a dynamic
    /// body of radius 1 at (0, 0, 20) and the static plane y = -2.
    unsafe fn query_twins() -> (*mut PhysicsWorld, PhysicsWorld) {
        let world = alice_physics_world_create();
        assert_eq!(alice_physics_body_add_static(world, v(0.0, 0.0, 10.0)), 0);
        assert_eq!(
            alice_physics_body_add_dynamic(world, v(0.0, 0.0, 20.0), 1.0),
            1
        );
        assert_eq!(alice_physics_body_set_collision_radius(world, 0, 1.0), 1);
        assert_eq!(alice_physics_body_set_collision_radius(world, 1, 1.0), 1);
        assert_eq!(
            alice_physics_static_add_plane(world, v(0.0, 1.0, 0.0), -2.0),
            0
        );
        let mut rust = PhysicsWorld::new(SolverConfig::default());
        rust.add_body(RigidBody::new_static(vf(0.0, 0.0, 10.0)));
        rust.add_body(RigidBody::new_dynamic(vf(0.0, 0.0, 20.0), Fix128::ONE));
        rust.set_body_collision_radius(0, Fix128::ONE);
        rust.set_body_collision_radius(1, Fix128::ONE);
        rust.add_static_collider(crate::static_collider::StaticCollider::Plane(
            crate::plane_collider::PlaneCollider::new(Vec3Fix::UNIT_Y, fx(-2.0)),
        ));
        (world, rust)
    }

    fn no_hit() -> AliceQueryHit {
        AliceQueryHit {
            t: -1.0,
            point: v(0.0, 0.0, 0.0),
            normal: v(0.0, 0.0, 0.0),
            target_kind: 7,
            target_index: 7,
            body: 7,
        }
    }

    /// The C ray query as `(status, found)`, with no refusal out.
    unsafe fn cr(
        w: *const PhysicsWorld,
        o: AliceVec3,
        d: AliceVec3,
        m: f64,
        e: u32,
        hit: *mut AliceQueryHit,
    ) -> (i32, u8) {
        let mut found = 7u8;
        let code =
            alice_physics_world_cast_ray(w, o, d, m, e, hit, &mut found, std::ptr::null_mut());
        (code, found)
    }

    /// The C sphere cast as `(status, found)`, with no refusal out.
    unsafe fn cs(
        w: *const PhysicsWorld,
        c: AliceVec3,
        r: f64,
        d: AliceVec3,
        m: f64,
        e: u32,
        hit: *mut AliceQueryHit,
    ) -> (i32, u8) {
        let mut found = 7u8;
        let code = alice_physics_world_cast_sphere(
            w,
            c,
            r,
            d,
            m,
            e,
            hit,
            &mut found,
            std::ptr::null_mut(),
        );
        (code, found)
    }

    /// The C capsule cast as `(status, found)`, with no refusal out.
    #[allow(
        clippy::too_many_arguments,
        reason = "test helper mirroring the C capsule cast, which takes each point, radius and limit separately"
    )]
    unsafe fn cc(
        w: *const PhysicsWorld,
        a: AliceVec3,
        b: AliceVec3,
        r: f64,
        d: AliceVec3,
        m: f64,
        e: u32,
        hit: *mut AliceQueryHit,
    ) -> (i32, u8) {
        let mut found = 7u8;
        let code = alice_physics_world_cast_capsule(
            w,
            a,
            b,
            r,
            d,
            m,
            e,
            hit,
            &mut found,
            std::ptr::null_mut(),
        );
        (code, found)
    }

    /// The C overlap query as `(status, total)`, with no refusal out
    /// (`total` stays 77 when the call writes nothing).
    unsafe fn ov(
        w: *const PhysicsWorld,
        c: AliceVec3,
        r: f64,
        e: u32,
        out: *mut AliceQueryTarget,
        capacity: u32,
    ) -> (i32, u64) {
        let mut total = 77u64;
        let code = alice_physics_world_overlap_sphere(
            w,
            c,
            r,
            e,
            out,
            capacity,
            &mut total,
            std::ptr::null_mut(),
        );
        (code, total)
    }

    /// The binding hit is the Rust hit with every Fix128 converted by
    /// `Fix128::to_f64` (bit-equal f64, no further tolerance), and the
    /// target as (kind, index, body).
    fn same_hit(c: &AliceQueryHit, t: Fix128, p: Vec3Fix, n: Vec3Fix, target: (u32, u32, u32)) {
        assert_eq!(c.t.to_bits(), t.to_f64().to_bits(), "t");
        assert_eq!(c.point, AliceVec3::from_vec3fix(p), "point");
        assert_eq!(c.normal, AliceVec3::from_vec3fix(n), "normal");
        assert_eq!((c.target_kind, c.target_index, c.body), target, "target");
    }

    fn close(c: AliceVec3, x: f64, y: f64, z: f64) {
        let d = (c.x - x).abs().max((c.y - y).abs()).max((c.z - z).abs());
        assert!(d < 1e-12, "{c:?} vs ({x}, {y}, {z})");
    }

    /// oracle: cast_ray / cast_sphere / cast_capsule / overlap_sphere through
    /// the C ABI return the Rust API's answer on the same scene, and the
    /// answers are the closed form (ray to a sphere of radius 1 at distance
    /// 10: t = 9; a sphere or capsule of radius 0.5: t = 8.5; the plane
    /// y = -2 from the origin straight down: t = 2).
    // covers: COV-ENGINE-058
    #[test]
    fn query_calls_match_the_rust_api_and_the_closed_form() {
        unsafe {
            let (world, rust) = query_twins();
            let f = crate::shape_raycast::RayFilter::default();
            let o = v(0.0, 0.0, 0.0);
            let pz = v(0.0, 0.0, 1.0);
            let none = ALICE_PHYSICS_NO_BODY;

            // ray +z: the static body 0 at t = 9
            let mut hit = no_hit();
            assert_eq!(cr(world, o, pz, 100.0, none, &mut hit), (ALICE_OK, 1));
            let r = rust
                .cast_ray(Vec3Fix::ZERO, Vec3Fix::UNIT_Z, fx(100.0), &f)
                .expect("no SDF collider in this world has walls")
                .unwrap();
            same_hit(&hit, r.t, r.point, r.normal, (0, 0, 0));
            assert!((hit.t - 9.0).abs() < 1e-12, "t = {}", hit.t);
            close(hit.point, 0.0, 0.0, 9.0);
            close(hit.normal, 0.0, 0.0, -1.0);

            // off-axis ray from (0.25, 0.5, 0): the lateral offset is
            // d^2 = 0.3125, so t = 10 - sqrt(1 - d^2), normal = hit - centre
            let off = v(0.25, 0.5, 0.0);
            assert_eq!(cr(world, off, pz, 100.0, none, &mut hit), (ALICE_OK, 1));
            let r = rust
                .cast_ray(vf(0.25, 0.5, 0.0), Vec3Fix::UNIT_Z, fx(100.0), &f)
                .expect("no SDF collider in this world has walls")
                .unwrap();
            same_hit(&hit, r.t, r.point, r.normal, (0, 0, 0));
            let tc = 10.0 - 0.6875f64.sqrt();
            assert!((hit.t - tc).abs() < 1e-12, "t = {}", hit.t);
            close(hit.point, 0.25, 0.5, tc);
            close(hit.normal, 0.25, 0.5, tc - 10.0);

            // excluding body 0: body 1 at t = 19
            assert_eq!(cr(world, o, pz, 100.0, 0, &mut hit), (ALICE_OK, 1));
            let r = rust
                .cast_ray(
                    Vec3Fix::ZERO,
                    Vec3Fix::UNIT_Z,
                    fx(100.0),
                    &f.excluding_body(0),
                )
                .expect("no SDF collider in this world has walls")
                .unwrap();
            same_hit(&hit, r.t, r.point, r.normal, (0, 1, 1));
            assert!((hit.t - 19.0).abs() < 1e-12, "t = {}", hit.t);

            // ray straight down (unnormalised direction): the plane at t = 2
            assert_eq!(
                cr(world, o, v(0.0, -3.0, 0.0), 10.0, none, &mut hit),
                (ALICE_OK, 1)
            );
            let r = rust
                .cast_ray(Vec3Fix::ZERO, vf(0.0, -3.0, 0.0), fx(10.0), &f)
                .expect("no SDF collider in this world has walls")
                .unwrap();
            same_hit(&hit, r.t, r.point, r.normal, (1, 0, none));
            assert!((hit.t - 2.0).abs() < 1e-12, "t = {}", hit.t);
            close(hit.point, 0.0, -2.0, 0.0);
            close(hit.normal, 0.0, 1.0, 0.0);

            // a miss leaves the output untouched
            let mut miss = no_hit();
            assert_eq!(
                cr(world, o, v(1.0, 0.0, 0.0), 100.0, none, &mut miss),
                (ALICE_OK, 0)
            );
            assert!(rust
                .cast_ray(Vec3Fix::ZERO, Vec3Fix::UNIT_X, fx(100.0), &f)
                .expect("no SDF collider in this world has walls")
                .is_none());
            assert_eq!(miss.target_kind, 7);

            // sphere cast radius 0.5: t = 8.5, contact (0, 0, 9)
            assert_eq!(cs(world, o, 0.5, pz, 100.0, none, &mut hit), (ALICE_OK, 1));
            let r = rust
                .cast_sphere(Vec3Fix::ZERO, fx(0.5), Vec3Fix::UNIT_Z, fx(100.0), &f)
                .expect("no SDF collider in this world has walls")
                .unwrap();
            same_hit(&hit, r.t, r.point, r.normal, (0, 0, 0));
            assert!((hit.t - 8.5).abs() < 1e-12, "t = {}", hit.t);
            close(hit.point, 0.0, 0.0, 9.0);
            close(hit.normal, 0.0, 0.0, -1.0);

            // capsule (-1,0,0)-(1,0,0) radius 0.5 along +z: t = 8.5
            let (a, b) = (v(-1.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
            assert_eq!(
                cc(world, a, b, 0.5, pz, 100.0, none, &mut hit),
                (ALICE_OK, 1)
            );
            let r = rust
                .cast_capsule(
                    vf(-1.0, 0.0, 0.0),
                    vf(1.0, 0.0, 0.0),
                    fx(0.5),
                    Vec3Fix::UNIT_Z,
                    fx(100.0),
                    &f,
                )
                .expect("no SDF collider in this world has walls")
                .unwrap();
            same_hit(&hit, r.t, r.point, r.normal, (0, 0, 0));
            assert!((hit.t - 8.5).abs() < 1e-12, "t = {}", hit.t);
            close(hit.point, 0.0, 0.0, 9.0);

            // overlap: centre (0, -1.2, 10), radius 1 meets body 0 (distance
            // 1.2 < 2) and the plane (distance 0.8 < 1), not body 1
            let mut out = [AliceQueryTarget { kind: 7, index: 7 }; 4];
            let n = ov(world, v(0.0, -1.2, 10.0), 1.0, none, out.as_mut_ptr(), 4);
            let r = rust
                .overlap_sphere(vf(0.0, -1.2, 10.0), Fix128::ONE, &f)
                .expect("no SDF collider in this world has walls");
            use crate::shape_raycast::RayTarget;
            assert_eq!(r, vec![RayTarget::Body(0), RayTarget::StaticCollider(0)]);
            assert_eq!(n, (ALICE_OK, 2));
            assert_eq!(
                out,
                [
                    AliceQueryTarget { kind: 0, index: 0 },
                    AliceQueryTarget { kind: 1, index: 0 },
                    AliceQueryTarget { kind: 7, index: 7 },
                    AliceQueryTarget { kind: 7, index: 7 },
                ]
            );
            // excluding body 0 leaves the plane
            let n = ov(world, v(0.0, -1.2, 10.0), 1.0, 0, out.as_mut_ptr(), 4);
            assert_eq!(n, (ALICE_OK, 1));
            assert_eq!(out[0], AliceQueryTarget { kind: 1, index: 0 });
            alice_physics_world_destroy(world);
        }
    }

    /// oracle: the query structs have the C layout the headers declare
    /// (sizes and the last field offsets measured from include/alice_physics.h
    /// with a C compiler: 72 / 8 / 120 bytes, `body` at 64, `in_contact` at 113).
    #[test]
    fn query_structs_have_the_header_layout() {
        assert_eq!(std::mem::size_of::<AliceQueryHit>(), 72);
        assert_eq!(std::mem::offset_of!(AliceQueryHit, body), 64);
        assert_eq!(std::mem::size_of::<AliceQueryTarget>(), 8);
        // three u32 (12 bytes) padded to 16 for the f64s, then three f64
        assert_eq!(std::mem::size_of::<AliceQueryRefusal>(), 40);
        assert_eq!(std::mem::offset_of!(AliceQueryRefusal, required), 16);
        assert_eq!(std::mem::offset_of!(AliceQueryRefusal, radius), 32);
        assert_eq!(std::mem::size_of::<AliceBodyObservation>(), 120);
        assert_eq!(std::mem::offset_of!(AliceBodyObservation, in_contact), 113);
    }

    /// oracle: a buffer smaller than the result is filled up to its capacity
    /// and the full count is still returned; capacity 0 with a null buffer
    /// asks for the count only.
    #[test]
    fn overlap_sphere_counts_past_a_small_buffer() {
        unsafe {
            let (world, _) = query_twins();
            let c = v(0.0, -1.2, 10.0);
            let none = ALICE_PHYSICS_NO_BODY;
            let mut out = [AliceQueryTarget { kind: 7, index: 7 }; 2];
            assert_eq!(ov(world, c, 1.0, none, out.as_mut_ptr(), 1), (ALICE_OK, 2));
            assert_eq!(out[0], AliceQueryTarget { kind: 0, index: 0 });
            assert_eq!(
                out[1],
                AliceQueryTarget { kind: 7, index: 7 },
                "past capacity"
            );
            assert_eq!(
                ov(world, c, 1.0, none, std::ptr::null_mut(), 0),
                (ALICE_OK, 2)
            );
            alice_physics_world_destroy(world);
        }
    }

    /// oracle: observe_body through the C ABI is the Rust observation
    /// converted with `to_f64`, before and after a step (velocity set to
    /// (1, 2, 3) reads back exactly; identity rotation; no contact).
    #[test]
    fn observe_body_matches_the_rust_api() {
        unsafe {
            let (world, mut rust) = query_twins();
            assert_eq!(
                alice_physics_body_set_velocity(world, 1, v(1.0, 2.0, 3.0)),
                1
            );
            rust.bodies[1].velocity = vf(1.0, 2.0, 3.0);
            let mut o = std::mem::zeroed::<AliceBodyObservation>();
            assert_eq!(alice_physics_body_observe(world, 1, &mut o), 1);
            assert_eq!(o.body_index, 1);
            assert_eq!(o.position, v(0.0, 0.0, 20.0));
            assert_eq!(o.velocity, v(1.0, 2.0, 3.0));
            assert_eq!(
                (o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w),
                (0.0, 0.0, 0.0, 1.0)
            );
            assert_eq!(o.angular_velocity, v(0.0, 0.0, 0.0));
            assert_eq!((o.sleeping, o.in_contact), (0, 0));

            assert_eq!(alice_physics_world_step(world, 1.0 / 60.0), 1);
            rust.step(fx(1.0 / 60.0))
                .expect("nothing in this scene is refused");
            for i in 0..2u32 {
                assert_eq!(alice_physics_body_observe(world, i, &mut o), 1);
                let r = rust.observe_body(i as usize).unwrap();
                assert_eq!(o.body_index, i);
                assert_eq!(o.position, AliceVec3::from_vec3fix(r.position));
                assert_eq!(o.velocity, AliceVec3::from_vec3fix(r.velocity));
                assert_eq!(o.rotation, AliceQuat::from_quatfix(r.rotation));
                assert_eq!(
                    o.angular_velocity,
                    AliceVec3::from_vec3fix(r.angular_velocity)
                );
                assert_eq!(
                    (o.sleeping != 0, o.in_contact != 0),
                    (r.sleeping, r.in_contact)
                );
            }
            alice_physics_world_destroy(world);
        }
    }

    /// A plane `y = -50` that declares walls with clearance `clearance`
    /// (local units, f32 bits). The test keeps the other end and may change it
    /// after the collider was built: `SdfField` answers through `&self`, so the
    /// queries read the clearance when they run.
    struct WalledPlate {
        clearance: std::sync::Arc<std::sync::atomic::AtomicU32>,
    }

    impl crate::sdf_collider::SdfField for WalledPlate {
        fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
            y + 50.0
        }
        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (0.0, 1.0, 0.0)
        }
        fn wall_clearance(&self) -> f32 {
            f32::from_bits(self.clearance.load(std::sync::atomic::Ordering::SeqCst))
        }
    }

    /// The query scene with one static walled plate added at scale 2. The
    /// collider is built and added with clearance 1, then the plate's clearance
    /// is set to `clearance`, so a clearance the constructor refuses still
    /// reaches a query (through the public API: the field changed its answer).
    unsafe fn walled_scene(clearance: f32) -> *mut PhysicsWorld {
        let (world, _) = query_twins();
        let shared = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(1.0_f32.to_bits()));
        let collider = crate::sdf_collider::SdfCollider::new_static(
            Box::new(WalledPlate {
                clearance: std::sync::Arc::clone(&shared),
            }),
            Vec3Fix::ZERO,
            crate::math::QuatFix::IDENTITY,
        )
        .expect("a positive clearance is accepted")
        .with_scale(Fix128::from_int(2));
        assert_eq!(
            (*world)
                .add_sdf_collider(collider)
                .expect("no body reads a walled collider beyond its clearance"),
            0
        );
        shared.store(clearance.to_bits(), std::sync::atomic::Ordering::SeqCst);
        world
    }

    fn no_refusal() -> AliceQueryRefusal {
        AliceQueryRefusal {
            kind: 7,
            collider: 7,
            body: 7,
            required: -1.0,
            available: -1.0,
            radius: -1.0,
        }
    }

    /// oracle: a world faulted through the C API is refused by every world
    /// query with `ALICE_ERR_FAULTED`, checked before anything is read: no
    /// hit, found, total, target or refusal is written. The fault: a wind zone
    /// of 1e6 m/s on air of density 1e6 kg/m³ over 1e6 m² around the dynamic
    /// body stages a drag of ½·ρ·C_d·A·v² = 5e23 N, past the range of the
    /// fixed point (2⁶³ ≈ 9.2e18), so the step records a participant fault.
    #[test]
    fn every_world_query_refuses_a_faulted_world_and_writes_nothing() {
        unsafe {
            let (world, _) = query_twins();
            let big = v(50.0, 50.0, 50.0);
            assert_eq!(
                alice_physics_world_add_wind_zone(
                    world,
                    v(-50.0, -50.0, -50.0),
                    big,
                    v(1.0, 0.0, 0.0),
                    1e6,
                    0.0,
                    0.0,
                    1e6,
                    1.0,
                    1e6
                ),
                0
            );
            assert_eq!(alice_physics_world_step(world, 1.0 / 60.0), 0);
            assert_ne!(alice_physics_world_fault(world), 0, "the step faulted");
            let none = ALICE_PHYSICS_NO_BODY;
            let o = v(0.0, 0.0, 0.0);
            let pz = v(0.0, 0.0, 1.0);
            let mut hit = no_hit();
            let mut found = 7u8;
            let mut why = no_refusal();
            assert_eq!(
                alice_physics_world_cast_ray(
                    world, o, pz, 100.0, none, &mut hit, &mut found, &mut why
                ),
                ALICE_ERR_FAULTED
            );
            assert_eq!(
                (hit, found, why),
                (no_hit(), 7, no_refusal()),
                "ray wrote nothing"
            );
            assert_eq!(
                alice_physics_world_cast_sphere(
                    world, o, 0.5, pz, 100.0, none, &mut hit, &mut found, &mut why
                ),
                ALICE_ERR_FAULTED
            );
            assert_eq!(
                (hit, found, why),
                (no_hit(), 7, no_refusal()),
                "sphere wrote nothing"
            );
            let (a, b) = (v(-1.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
            assert_eq!(
                alice_physics_world_cast_capsule(
                    world, a, b, 0.5, pz, 100.0, none, &mut hit, &mut found, &mut why
                ),
                ALICE_ERR_FAULTED
            );
            assert_eq!(
                (hit, found, why),
                (no_hit(), 7, no_refusal()),
                "capsule wrote nothing"
            );
            let mut out = [AliceQueryTarget { kind: 7, index: 7 }; 4];
            let mut total = 77u64;
            assert_eq!(
                alice_physics_world_overlap_sphere(
                    world,
                    v(0.0, 0.0, 20.0),
                    100.0,
                    none,
                    out.as_mut_ptr(),
                    4,
                    &mut total,
                    &mut why
                ),
                ALICE_ERR_FAULTED
            );
            assert_eq!(total, 77, "overlap wrote no total");
            assert!(
                out.iter().all(|t| (t.kind, t.index) == (7, 7)),
                "overlap wrote no target"
            );
            assert_eq!(why, no_refusal());
            alice_physics_world_destroy(world);
        }
    }

    /// oracle: a shape query refuses an admitted walled SDF collider whatever
    /// the radius (ROOT-4): clearance 0.25 at scale 2 is 0.5 in world units,
    /// and a sphere of radius 0.3 < 0.5 is still refused with
    /// `ALICE_ERR_WALLED_REFUSED`, the refusal written by the call: kind
    /// `ALICE_REFUSAL_WALLED`, collider 0, no body, required = radius = 0.3,
    /// available = f64(0.25f32) × f64(2.0f32) = 0.5 (both exact in binary),
    /// and no hit or found value written. The capsule and the overlap give
    /// the same refusal with their radius; the overlap writes no total. A ray
    /// is not refused by a positive clearance (it marches with the step
    /// limit) and misses the plane, so it is `ALICE_OK` with found 0.
    #[test]
    fn walled_shape_queries_are_refused_with_the_reason_written() {
        unsafe {
            let world = walled_scene(0.25);
            let none = ALICE_PHYSICS_NO_BODY;
            let o = v(0.0, 0.0, 0.0);
            let pz = v(0.0, 0.0, 1.0);
            let mut hit = no_hit();
            let mut found = 7u8;
            let mut why = no_refusal();
            assert_eq!(
                alice_physics_world_cast_sphere(
                    world, o, 0.3, pz, 100.0, none, &mut hit, &mut found, &mut why
                ),
                ALICE_ERR_WALLED_REFUSED
            );
            let walled = |radius: f64| AliceQueryRefusal {
                kind: ALICE_REFUSAL_WALLED,
                collider: 0,
                body: none,
                required: radius,
                available: 0.5,
                radius,
            };
            assert_eq!(why, walled(0.3));
            assert_eq!((hit.target_kind, found), (7, 7), "nothing else written");

            let mut why = no_refusal();
            let (a, b) = (v(-1.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
            assert_eq!(
                alice_physics_world_cast_capsule(
                    world, a, b, 0.4, pz, 100.0, none, &mut hit, &mut found, &mut why
                ),
                ALICE_ERR_WALLED_REFUSED
            );
            assert_eq!(why, walled(0.4));

            let mut why = no_refusal();
            let mut out = [AliceQueryTarget { kind: 7, index: 7 }; 2];
            let mut total = 77u64;
            assert_eq!(
                alice_physics_world_overlap_sphere(
                    world,
                    o,
                    1.0,
                    none,
                    out.as_mut_ptr(),
                    2,
                    &mut total,
                    &mut why
                ),
                ALICE_ERR_WALLED_REFUSED
            );
            assert_eq!(why, walled(1.0));
            assert_eq!((total, out[0].kind), (77, 7), "nothing else written");

            // a null out_refusal is allowed: the code and the text still say why
            alice_physics_clear_last_error();
            assert_eq!(
                cs(world, o, 0.3, pz, 100.0, none, &mut hit),
                (ALICE_ERR_WALLED_REFUSED, 7)
            );
            let msg = guard::take_last_error().expect("the refusal recorded its text");
            assert!(msg.contains("SDF collider 0"), "{msg}");

            // the ray marches a walled field with a positive clearance
            assert_eq!(
                cr(world, o, v(1.0, 0.0, 0.0), 10.0, none, &mut hit),
                (ALICE_OK, 0)
            );
            alice_physics_world_destroy(world);
        }
    }

    /// oracle: a ray is refused by a walled field with no positive clearance
    /// (it cannot be marched): `ALICE_ERR_WALLED_REFUSED`, kind
    /// `ALICE_REFUSAL_NO_CLEARANCE`, collider 0, required = the ray's radius 0,
    /// available = 0 × 2 = 0, radius 0. A miss on the same world without that
    /// collider is `ALICE_OK` with found 0, so the refusal is not a miss.
    #[test]
    fn a_ray_is_refused_by_a_walled_field_without_clearance() {
        unsafe {
            let world = walled_scene(0.0);
            let none = ALICE_PHYSICS_NO_BODY;
            let o = v(0.0, 0.0, 0.0);
            let mut hit = no_hit();
            let mut found = 7u8;
            let mut why = no_refusal();
            assert_eq!(
                alice_physics_world_cast_ray(
                    world,
                    o,
                    v(1.0, 0.0, 0.0),
                    10.0,
                    none,
                    &mut hit,
                    &mut found,
                    &mut why
                ),
                ALICE_ERR_WALLED_REFUSED
            );
            assert_eq!(
                why,
                AliceQueryRefusal {
                    kind: ALICE_REFUSAL_NO_CLEARANCE,
                    collider: 0,
                    body: none,
                    required: 0.0,
                    available: 0.0,
                    radius: 0.0,
                }
            );
            assert_eq!(found, 7, "nothing else written");
            alice_physics_world_destroy(world);
            let (plain, _) = query_twins();
            assert_eq!(
                cr(plain, o, v(1.0, 0.0, 0.0), 10.0, none, &mut hit),
                (ALICE_OK, 0)
            );
            alice_physics_world_destroy(plain);
        }
    }

    /// oracle: degenerate queries give `ALICE_OK` with no hit (zero
    /// direction, negative radius, max_t <= 0, as the Rust API), and each
    /// refusal its own code, never `ALICE_OK`: `ALICE_ERR_NULL` (null world or
    /// out parameter), `ALICE_ERR_NON_FINITE`, `ALICE_ERR_NO_SUCH_BODY`; an
    /// unknown body to observe gives 0. Outputs are untouched and no panic
    /// is caught.
    #[test]
    fn query_calls_refuse_degenerate_arguments() {
        unsafe {
            let (world, _) = query_twins();
            alice_physics_clear_last_error();
            let null: *const PhysicsWorld = std::ptr::null();
            let none = ALICE_PHYSICS_NO_BODY;
            let o = v(0.0, 0.0, 0.0);
            let pz = v(0.0, 0.0, 1.0);
            let zero = v(0.0, 0.0, 0.0);
            let nan = f64::NAN;
            let ok_miss = (ALICE_OK, 0);
            let mut hit = no_hit();
            // no hit, as the Rust API: OK with found 0
            assert_eq!(
                cr(world, o, zero, 100.0, none, &mut hit),
                ok_miss,
                "zero dir"
            );
            assert_eq!(cr(world, o, pz, 0.0, none, &mut hit), ok_miss, "max_t 0");
            assert_eq!(cr(world, o, pz, -1.0, none, &mut hit), ok_miss, "max_t < 0");
            // errors: each its own code, found left as it was (7)
            let nf = (ALICE_ERR_NON_FINITE, 7);
            let nb = (ALICE_ERR_NO_SUCH_BODY, 7);
            let nl = (ALICE_ERR_NULL, 7);
            assert_eq!(cr(world, o, pz, nan, none, &mut hit), nf, "max_t nan");
            assert_eq!(cr(world, v(nan, 0.0, 0.0), pz, 100.0, none, &mut hit), nf);
            assert_eq!(cr(world, o, pz, 100.0, 2, &mut hit), nb, "exclude 2");
            assert_eq!(cr(null, o, pz, 100.0, none, &mut hit), nl, "null world");
            assert_eq!(cr(world, o, pz, 100.0, none, std::ptr::null_mut()), nl);
            assert_eq!(
                alice_physics_world_cast_ray(
                    world,
                    o,
                    pz,
                    100.0,
                    none,
                    &mut hit,
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                ALICE_ERR_NULL,
                "null out_found"
            );
            assert_eq!(
                cs(world, o, -0.5, pz, 100.0, none, &mut hit),
                ok_miss,
                "r < 0"
            );
            assert_eq!(cs(world, o, nan, pz, 100.0, none, &mut hit), nf);
            assert_eq!(cs(world, o, 0.5, zero, 100.0, none, &mut hit), ok_miss);
            assert_eq!(cs(null, o, 0.5, pz, 100.0, none, &mut hit), nl);
            let (a, b) = (v(-1.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
            assert_eq!(cc(world, a, b, -0.5, pz, 100.0, none, &mut hit), ok_miss);
            assert_eq!(cc(world, a, b, 0.5, zero, 100.0, none, &mut hit), ok_miss);
            assert_eq!(cc(world, a, b, 0.5, pz, 100.0, 9, &mut hit), nb);
            assert_eq!(cc(null, a, b, 0.5, pz, 100.0, none, &mut hit), nl);
            assert_eq!(hit.target_kind, 7, "output untouched");

            let mut out = [AliceQueryTarget { kind: 7, index: 7 }; 2];
            let c = v(0.0, -1.2, 10.0);
            let p = out.as_mut_ptr();
            assert_eq!(ov(world, c, -1.0, none, p, 2), (ALICE_OK, 0), "r < 0");
            assert_eq!(ov(world, c, nan, none, p, 2), (ALICE_ERR_NON_FINITE, 77));
            assert_eq!(ov(world, c, 1.0, 5, p, 2), (ALICE_ERR_NO_SUCH_BODY, 77));
            assert_eq!(ov(null, c, 1.0, none, p, 2), (ALICE_ERR_NULL, 77));
            assert_eq!(
                ov(world, c, 1.0, none, std::ptr::null_mut(), 2),
                (ALICE_ERR_NULL, 77)
            );
            assert_eq!(
                alice_physics_world_overlap_sphere(
                    world,
                    c,
                    1.0,
                    none,
                    p,
                    2,
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                ALICE_ERR_NULL,
                "null out_total"
            );
            assert_eq!(out[0].kind, 7, "output untouched");

            let mut obs = std::mem::zeroed::<AliceBodyObservation>();
            obs.body_index = 7;
            assert_eq!(alice_physics_body_observe(world, 2, &mut obs), 0);
            assert_eq!(alice_physics_body_observe(null, 0, &mut obs), 0);
            assert_eq!(
                alice_physics_body_observe(world, 0, std::ptr::null_mut()),
                0
            );
            assert_eq!(obs.body_index, 7, "output untouched");

            // an empty world: no hit, no overlap, nothing to observe
            let empty = alice_physics_world_create();
            assert_eq!(cr(empty, o, pz, 100.0, none, &mut hit), ok_miss);
            assert_eq!(ov(empty, o, 1.0, none, out.as_mut_ptr(), 2), (ALICE_OK, 0));
            assert_eq!(alice_physics_body_observe(empty, 0, &mut obs), 0);
            assert_eq!(
                cr(empty, o, pz, 100.0, 0, &mut hit),
                (ALICE_ERR_NO_SUCH_BODY, 7),
                "exclude in empty"
            );
            alice_physics_world_destroy(empty);

            // each refusal recorded its own text; none came from a caught panic
            let msg = guard::take_last_error().expect("the last refusal recorded its text");
            assert!(msg.contains("exclude_body 0"), "{msg}");
            assert!(!msg.contains("panic"), "{msg}");
            alice_physics_world_destroy(world);
        }
    }
}
