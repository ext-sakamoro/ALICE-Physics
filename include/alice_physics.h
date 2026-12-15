/**
 * ALICE-Physics: Deterministic 128-bit Fixed-Point Physics Engine
 *
 * C API header, generated from src/ffi.rs: do not edit by hand.
 *
 * Author: Moroya Sakamoto
 * License: LicenseRef-Proprietary
 *
 * Panic isolation: every function catches Rust panics inside the call and
 * returns its documented error value instead of aborting the host. The world
 * queries return an int32_t status (ALICE_OK = 0 or a negative ALICE_ERR_*);
 * the other calls return the sentinel their documentation names (0,
 * UINT32_MAX or NULL). The text of the last error is kept per thread:
 * alice_physics_last_error.
 */

#ifndef ALICE_PHYSICS_H
#define ALICE_PHYSICS_H

#pragma once

#include <stdint.h>
#include <stddef.h>
typedef struct AlicePhysicsWorld AlicePhysicsWorld;

/**
 * `exclude_body` value meaning "exclude no body", and `AliceQueryHit::body`
 * value meaning "the hit belongs to no body".
 */
#define ALICE_PHYSICS_NO_BODY UINT32_MAX

/**
 * Status of a C query: `ALICE_OK` (0) or a negative error code.
 */
#define ALICE_OK 0

/**
 * A required pointer (the world or an out parameter) is null.
 */
#define ALICE_ERR_NULL -1

/**
 * A number is not finite (or a vector does not have 3 finite values).
 */
#define ALICE_ERR_NON_FINITE -2

/**
 * `exclude_body` is neither `ALICE_PHYSICS_NO_BODY` nor a body of the world.
 */
#define ALICE_ERR_NO_SUCH_BODY -3

/**
 * The query was refused for a walled SDF collider; `out_refusal` (when not
 * null) holds the structured reason and `alice_physics_last_error` the text.
 */
#define ALICE_ERR_WALLED_REFUSED -4

/**
 * The world holds a recorded fault: the world queries read nothing from it.
 */
#define ALICE_ERR_FAULTED -5

/**
 * A panic was caught; `alice_physics_last_error` holds its text.
 */
#define ALICE_ERR_PANIC -6

/**
 * `AliceQueryRefusal::kind`: a shape query (`cast_sphere`, `cast_capsule`,
 * `overlap_sphere`) found an SDF collider with walls that its filter admits.
 * Shape queries refuse every such collider, whatever the radius.
 */
#define ALICE_REFUSAL_WALLED 1

/**
 * `AliceQueryRefusal::kind`: a query read an SDF collider within a reach
 * (`required`) larger than its positive wall clearance (`available`).
 */
#define ALICE_REFUSAL_REACH_OVER_CLEARANCE 2

/**
 * `AliceQueryRefusal::kind`: a ray query's march read a step limit of an SDF
 * collider's field that is not positive or not a number, so the march cannot
 * advance by it; `available` is that limit in world units.
 */
#define ALICE_REFUSAL_STEP_LIMIT 3

/**
 * `AliceQueryRefusal::kind`: a ray query (`cast_ray`) found an SDF collider
 * with walls and no positive clearance (`available`), so the ray cannot be
 * marched.
 */
#define ALICE_REFUSAL_NO_CLEARANCE 4

/**
 * `AliceQueryRefusal::kind`: a read was made through the check of another SDF
 * collider or at another scale, a bug of the library reported instead of
 * reading (`available` is 0).
 */
#define ALICE_REFUSAL_TOKEN_MISMATCH 5

/**
 * C-compatible physics config
 */
typedef struct {
  /**
   * Number of substeps per step
   */
  uint32_t substeps;
  /**
   * Number of solver iterations per substep
   */
  uint32_t iterations;
  /**
   * Gravity X component (m/s^2)
   */
  double gravity_x;
  /**
   * Gravity Y component (m/s^2)
   */
  double gravity_y;
  /**
   * Gravity Z component (m/s^2)
   */
  double gravity_z;
  /**
   * World damping rate in 1/s (0 = none): velocities are multiplied by
   * `exp(−damping_rate·dt)` once per step. (Was `damping`, a retention factor
   * per step; renamed so that a caller that set a factor fails to compile
   * instead of passing it as a rate.)
   */
  double damping_rate;
} AlicePhysicsConfig;

/**
 * C-compatible 3D vector (f64 for FFI boundary, converted to Fix128 internally)
 */
typedef struct {
  /**
   * X component
   */
  double x;
  /**
   * Y component
   */
  double y;
  /**
   * Z component
   */
  double z;
} AliceVec3;

/**
 * C-compatible quaternion
 */
typedef struct {
  /**
   * X component (imaginary i)
   */
  double x;
  /**
   * Y component (imaginary j)
   */
  double y;
  /**
   * Z component (imaginary k)
   */
  double z;
  /**
   * W component (scalar/real part)
   */
  double w;
} AliceQuat;

/**
 * C-compatible body info (read-only snapshot)
 */
typedef struct {
  /**
   * Body position in world space
   */
  AliceVec3 position;
  /**
   * Linear velocity (m/s)
   */
  AliceVec3 velocity;
  /**
   * Angular velocity (rad/s)
   */
  AliceVec3 angular_velocity;
  /**
   * Orientation quaternion
   */
  AliceQuat rotation;
  /**
   * Inverse mass (0 for static bodies)
   */
  double inv_mass;
  /**
   * 1 if static body, 0 otherwise
   */
  uint8_t is_static;
  /**
   * 1 if sensor/trigger body, 0 otherwise
   */
  uint8_t is_sensor;
} AliceBodyInfo;

/**
 * Raw Fix128 pair (hi:i64, lo:u64) exposed across the C ABI so
 * Unity/UE5 hosts can pin down determinism to the exact bit-pattern
 * used by the Rust solver (Phase F 11.3 byte-for-byte contract).
 */
typedef struct {
  /**
   * High 64 bits (integer part).
   */
  int64_t hi;
  /**
   * Low 64 bits (fractional part).
   */
  uint64_t lo;
} AliceFix128Raw;

/**
 * Raw Fix128 3-tuple exposed for byte-for-byte determinism contracts.
 */
typedef struct {
  /**
   * X component (raw Fix128 hi/lo pair).
   */
  AliceFix128Raw x;
  /**
   * Y component (raw Fix128 hi/lo pair).
   */
  AliceFix128Raw y;
  /**
   * Z component (raw Fix128 hi/lo pair).
   */
  AliceFix128Raw z;
} AliceVec3Fix128Raw;

/**
 * A collision shape for [`alice_physics_body_add_shaped`] /
 * [`alice_physics_body_set_shape`]. `kind` picks the shape and `a`, `b`, `c`
 * its sizes (unused sizes are ignored):
 *
 * | kind | shape     | a            | b           | c          |
 * |------|-----------|--------------|-------------|------------|
 * | 0    | box       | half x       | half y      | half z     |
 * | 1    | cylinder  | radius       | half height |            |
 * | 2    | cone      | radius       | half height |            |
 * | 3    | ellipsoid | radius x     | radius y    | radius z   |
 * | 4    | wedge     | width        | height      | depth      |
 * | 5    | torus     | major radius | minor radius|            |
 *
 * Every used size must be finite and positive; a torus needs
 * `minor < major`.
 */
typedef struct {
  /**
   * Shape kind (0 box … 5 torus, see the table above).
   */
  uint32_t kind;
  /**
   * First size.
   */
  double a;
  /**
   * Second size.
   */
  double b;
  /**
   * Third size.
   */
  double c;
} AlicePhysicsShape;

/**
 * A hit of a world query against the collided geometry (bodies, their
 * shapes, static colliders, SDF colliders). Every value is the Rust
 * result converted with `Fix128::to_f64`.
 */
typedef struct {
  /**
   * Distance along the normalised direction.
   */
  double t;
  /**
   * World-space hit point (for a shape cast, the contact on the collider).
   */
  AliceVec3 point;
  /**
   * Unit surface normal at the hit.
   */
  AliceVec3 normal;
  /**
   * 0 body, 1 static collider, 2 SDF collider.
   */
  uint32_t target_kind;
  /**
   * Index of the body / static collider / SDF collider.
   */
  uint32_t target_index;
  /**
   * The body the hit belongs to, or `ALICE_PHYSICS_NO_BODY`.
   */
  uint32_t body;
} AliceQueryHit;

/**
 * Why a query was refused (`ALICE_ERR_WALLED_REFUSED`), written by the
 * refused call itself.
 */
typedef struct {
  /**
   * `ALICE_REFUSAL_WALLED`, `ALICE_REFUSAL_REACH_OVER_CLEARANCE`,
   * `ALICE_REFUSAL_STEP_LIMIT`, `ALICE_REFUSAL_NO_CLEARANCE` or
   * `ALICE_REFUSAL_TOKEN_MISMATCH`.
   */
  uint32_t kind;
  /**
   * Index of the refused SDF collider.
   */
  uint32_t collider;
  /**
   * The body the collider is attached to, or `ALICE_PHYSICS_NO_BODY`.
   */
  uint32_t body;
  /**
   * The reach the query reads the field with (world units): the radius
   * of a sphere or capsule, 0 for a ray.
   */
  double required;
  /**
   * The field's wall clearance in world units (clearance × the
   * collider's scale).
   */
  double available;
  /**
   * The radius argument of the query (0 for a ray).
   */
  double radius;
} AliceQueryRefusal;

/**
 * One collider found by an overlap query.
 */
typedef struct {
  /**
   * 0 body, 1 static collider, 2 SDF collider.
   */
  uint32_t kind;
  /**
   * Index of the body / static collider / SDF collider.
   */
  uint32_t index;
} AliceQueryTarget;

/**
 * Observation of one body (see `PhysicsWorld::observe_body`).
 */
typedef struct {
  /**
   * Index of the observed body.
   */
  uint32_t body_index;
  /**
   * Position (centre of mass).
   */
  AliceVec3 position;
  /**
   * Linear velocity.
   */
  AliceVec3 velocity;
  /**
   * Orientation.
   */
  AliceQuat rotation;
  /**
   * Angular velocity.
   */
  AliceVec3 angular_velocity;
  /**
   * 1 if the body is asleep.
   */
  uint8_t sleeping;
  /**
   * 1 if the body has at least one active contact this frame.
   */
  uint8_t in_contact;
} AliceBodyObservation;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Most recent panic message caught at the FFI boundary on this thread, as a
 * heap-allocated C string, or null when there is none. Free it with
 * [`alice_physics_string_free`]. Reading takes the message (a second call
 * returns null until the next error).
 */
char *alice_physics_last_error(void);

/**
 * Discard the most recent FFI panic message on this thread.
 */
void alice_physics_clear_last_error(void);

/**
 * Free a string returned by [`alice_physics_last_error`].
 *
 * # Safety
 * `s` must be null or a pointer returned by `alice_physics_last_error` that
 * has not been freed yet.
 */
void alice_physics_string_free(char *s);

/**
 * Create a new physics world with default config.
 * Returns an opaque pointer. Must be freed with `alice_physics_world_destroy`.
 */
AlicePhysicsWorld *alice_physics_world_create(void);

/**
 * Create a physics world with custom config.
 */
AlicePhysicsWorld *alice_physics_world_create_with_config(AlicePhysicsConfig config);

/**
 * Destroy a physics world.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
void alice_physics_world_destroy(AlicePhysicsWorld *world);

/**
 * Step the simulation by dt seconds (as f64, converted to Fix128).
 *
 * Returns 1 when the step ran without a fault, 0 otherwise: a null pointer,
 * a world already faulted (the step is refused and changes nothing), a fault
 * raised during the step (a participant failed; the step ran to its end), or
 * a panic (the world is then faulted). `alice_physics_last_error` says which,
 * and `alice_physics_world_fault` gives the world's fault.
 *
 * # Safety
 * `world` must be a valid pointer.
 */
uint8_t alice_physics_world_step(AlicePhysicsWorld *world, double dt);

/**
 * Step the simulation N times with fixed dt (batch stepping).
 *
 * Amortizes FFI overhead — ideal for training loops and rollback re-simulation.
 * Returns 1 on success, 0 on failure.
 *
 * # Safety
 * `world` must be a valid pointer.
 */
uint8_t alice_physics_world_step_n(AlicePhysicsWorld *world, double dt, uint32_t steps);

/**
 * The world's recorded fault, as the code the snapshot uses: 0 none, 1 a
 * participant failed (its own fault, or it panicked), 2 the rigid
 * integration left the range of Fix128, 3 a participant force left the
 * range, 4 a field commit left the range, 5 a panic left a call on the world
 * part way through. 255 for a null world.
 *
 * Call this first after any call returned its failure value. While it is not
 * 0, every call that changes the world is refused and changes nothing; the
 * reading calls (positions, velocities, observations, casts, counts,
 * `alice_physics_state_serialize`) still answer, from a state that may be
 * half-updated. Read what is needed, then destroy the world.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`, or null.
 */
uint8_t alice_physics_world_fault(const AlicePhysicsWorld *world);

/**
 * Get the number of bodies.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`, or null.
 */
uint32_t alice_physics_world_body_count(const AlicePhysicsWorld *world);

/**
 * Get all body positions as a flat [x,y,z, x,y,z, ...] f64 array (zero-copy write).
 *
 * Caller provides a buffer of `body_count * 3` f64 values.
 * Returns 1 on success, 0 on failure.
 *
 * # Safety
 * `out` must point to at least `body_count * 3` f64 values.
 */
uint8_t alice_physics_world_get_positions_batch(const AlicePhysicsWorld *world,
                                                double *out,
                                                uint32_t out_capacity);

/**
 * Get all body velocities as a flat [vx,vy,vz, ...] f64 array (zero-copy write).
 *
 * # Safety
 * `out` must point to at least `body_count * 3` f64 values.
 */
uint8_t alice_physics_world_get_velocities_batch(const AlicePhysicsWorld *world,
                                                 double *out,
                                                 uint32_t out_capacity);

/**
 * Set all body velocities from a flat [vx,vy,vz, ...] f64 array (batch update).
 *
 * # Safety
 * `data` must point to at least `body_count * 3` f64 values.
 */
uint8_t alice_physics_world_set_velocities_batch(AlicePhysicsWorld *world,
                                                 const double *data,
                                                 uint32_t count);

/**
 * Apply impulses to multiple bodies in batch.
 *
 * `data` is a flat array of [body_id_as_f64, ix, iy, iz, ...] with `count/4` impulses.
 *
 * # Safety
 * `data` must point to at least `count` f64 values, with `count` divisible by 4.
 */
uint8_t alice_physics_body_apply_impulses_batch(AlicePhysicsWorld *world,
                                                const double *data,
                                                uint32_t count);

/**
 * Add a dynamic body. Returns body index.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_body_add_dynamic(AlicePhysicsWorld *world, AliceVec3 position, double mass);

/**
 * Add a static body. Returns body index.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_body_add_static(AlicePhysicsWorld *world, AliceVec3 position);

/**
 * Add a sensor (trigger) body. Returns body index.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_body_add_sensor(AlicePhysicsWorld *world, AliceVec3 position);

/**
 * Get body info (read-only snapshot).
 *
 * # Safety
 * `world` must be a valid pointer. `out` must point to a valid `AliceBodyInfo`.
 */
uint8_t alice_physics_body_get_info(const AlicePhysicsWorld *world,
                                    uint32_t body_id,
                                    AliceBodyInfo *out);

/**
 * Get body position.
 *
 * # Safety
 * `world` must be a valid pointer. `out` must point to a valid `AliceVec3`.
 */
uint8_t alice_physics_body_get_position(const AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        AliceVec3 *out);

/**
 * Get body position as the raw Fix128 hi/lo pair (Phase F 11.3
 * byte-for-byte determinism contract). Unity/UE5 hosts assert on
 * the exact `(hi, lo)` pair to guarantee that every solver step
 * produces identical state on every platform.
 *
 * Returns 1 on success, 0 on invalid pointer or body index.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 * `out` must be a valid pointer to writable `AliceVec3Fix128Raw`.
 */
uint8_t alice_physics_body_get_position_fix128_raw(const AlicePhysicsWorld *world,
                                                   uint32_t body_id,
                                                   AliceVec3Fix128Raw *out);

/**
 * Set body position.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_position(AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        AliceVec3 position);

/**
 * Get body velocity.
 *
 * # Safety
 * `world` must be a valid pointer. `out` must point to a valid `AliceVec3`.
 */
uint8_t alice_physics_body_get_velocity(const AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        AliceVec3 *out);

/**
 * Set body velocity.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_velocity(AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        AliceVec3 velocity);

/**
 * Set a body's orientation (normalised in `Fix128`). Returns 1, or 0 for an
 * unknown body, a non-finite component or the zero quaternion.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_rotation(AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        AliceQuat rotation);

/**
 * Set a body's angular velocity (world frame, radians per second). Returns 1,
 * or 0 for an unknown body or a non-finite component.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_angular_velocity(AlicePhysicsWorld *world,
                                                uint32_t body_id,
                                                AliceVec3 angular_velocity);

/**
 * Get body rotation as quaternion.
 *
 * # Safety
 * `world` must be a valid pointer. `out` must point to a valid `AliceQuat`.
 */
uint8_t alice_physics_body_get_rotation(const AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        AliceQuat *out);

/**
 * Set body restitution (bounciness, 0.0-1.0).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_restitution(AlicePhysicsWorld *world,
                                           uint32_t body_id,
                                           double restitution);

/**
 * Set body friction coefficient.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_friction(AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        double friction);

/**
 * Apply impulse at center of mass.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_apply_impulse(AlicePhysicsWorld *world,
                                         uint32_t body_id,
                                         AliceVec3 impulse);

/**
 * Apply impulse at a world-space point.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_apply_impulse_at(AlicePhysicsWorld *world,
                                            uint32_t body_id,
                                            AliceVec3 impulse,
                                            AliceVec3 point);

/**
 * Get default physics config.
 */
AlicePhysicsConfig alice_physics_config_default(void);

/**
 * Set gravity on an existing world.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
void alice_physics_world_set_gravity(AlicePhysicsWorld *world, double x, double y, double z);

/**
 * Set substeps on an existing world.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
void alice_physics_world_set_substeps(AlicePhysicsWorld *world, uint32_t substeps);

/**
 * Serialize world state. Caller must free with `alice_physics_state_free`.
 * Returns data pointer and writes length to `out_len`.
 *
 * # Safety
 * `world` must be a valid pointer. `out_len` must point to a valid `u32`.
 */
uint8_t *alice_physics_state_serialize(const AlicePhysicsWorld *world, uint32_t *out_len);

/**
 * Deserialize world state (restores from serialized snapshot).
 * Returns 1 on success, 0 on failure.
 *
 * # Safety
 * `world` must be a valid pointer. `data` must point to `len` valid bytes.
 */
uint8_t alice_physics_state_deserialize(AlicePhysicsWorld *world,
                                        const uint8_t *data,
                                        uint32_t len);

/**
 * Free a serialized state buffer.
 *
 * # Safety
 * `data` must be a pointer returned by `alice_physics_state_serialize` with matching `len`.
 */
void alice_physics_state_free(uint8_t *data, uint32_t len);

/**
 * The whole world as bytes (`PhysicsWorld::snapshot_world`: bodies, joints,
 * constraints, static colliders, materials, under the header's semantics and
 * law identifiers). Returns the buffer and writes its length to `out_len`;
 * free it with `alice_physics_state_free`. A null `world` returns null and
 * length 0.
 *
 * # Safety
 * `world` must be a valid pointer. `out_len` must point to a valid `u32`.
 */
uint8_t *alice_physics_world_snapshot(const AlicePhysicsWorld *world, uint32_t *out_len);

/**
 * Restore the whole world from `alice_physics_world_snapshot`'s bytes.
 * Returns 0 on success; a refused blob returns `WorldSnapshotError::code`
 * (1 to 17, e.g. 15 = SemanticsMismatch, 7 = ChecksumMismatch) and leaves the
 * world unchanged; 255 for a null pointer or a zero length.
 *
 * # Safety
 * `world` must be a valid pointer. `data` must point to `len` valid bytes.
 */
uint32_t alice_physics_world_restore(AlicePhysicsWorld *world, const uint8_t *data, uint32_t len);

/**
 * Write `PhysicsWorld::state_digest` (32 bytes, SHA-256 of the world snapshot)
 * to `out`. Returns 1, or 0 when a pointer is null.
 *
 * # Safety
 * `world` must be a valid pointer. `out` must point to 32 writable bytes.
 */
uint8_t alice_physics_state_digest(const AlicePhysicsWorld *world, uint8_t *out);

/**
 * Write the world's law identifier under this build's semantics
 * (`PhysicsWorld::law_id(&PHYSICS_SEMANTICS_ID)`, 32 bytes) to `out`.
 * Returns 1, or 0 when a pointer is null.
 *
 * # Safety
 * `world` must be a valid pointer. `out` must point to 32 writable bytes.
 */
uint8_t alice_physics_law_id(const AlicePhysicsWorld *world, uint8_t *out);

/**
 * Get library version string. Returns a static null-terminated string.
 *
 * Always equals `CARGO_PKG_VERSION` of the built crate (v1.0.1 fix: the
 * string was a hardcoded `"0.6.0"` before).
 */
const char *alice_physics_version(void);

/**
 * Set a body's collision sphere radius. Returns 1 on success, 0 for a null
 * world, an unknown body or a radius that is not finite and positive.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_collision_radius(AlicePhysicsWorld *world,
                                                uint32_t body_id,
                                                double radius);

/**
 * Register a contact material with `friction` and `restitution` (finite, not negative) and
 * return its id, or `u32::MAX` for a null world, a bad value or no free id. A body given the id
 * with [`alice_physics_body_set_material`] meets others with these values instead of its own.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_world_register_material(AlicePhysicsWorld *world,
                                               double friction,
                                               double restitution);

/**
 * Lock world axes of a body: `bits` 1, 2, 4 lock the x, y, z position and 8, 16, 32 the x, y, z
 * rotation (0 unlocks). Returns 1 on success, 0 for a null world, an unknown body or a bit above
 * 32.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_axis_lock(AlicePhysicsWorld *world, uint32_t body_id, uint32_t bits);

/**
 * The axis-lock bits of a body (see [`alice_physics_body_set_axis_lock`]), `u32::MAX` for a null
 * world or an unknown body.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_body_axis_lock(const AlicePhysicsWorld *world, uint32_t body_id);

/**
 * Set a body's material id (0 to 65535). Returns 1 on success, 0 for a null world, an unknown
 * body or an id above 65535. Magnets pull only the bodies of the material they name.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_material(AlicePhysicsWorld *world,
                                        uint32_t body_id,
                                        uint32_t material);

/**
 * Add a permanent magnet: an ideal dipole at `position` with `moment` (A·m²) and its own
 * `radius`, pulling the bodies of `material`, a soft ferromagnet of effective susceptibility
 * `chi_eff`, saturation magnetisation `saturation` (A/m) and `density` (kg/m³). Returns the
 * force field index, or `u32::MAX` for a null world, a bad value, or a material another magnet
 * names with different properties.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_world_add_magnet(AlicePhysicsWorld *world,
                                        AliceVec3 position,
                                        AliceVec3 moment,
                                        double radius,
                                        uint32_t material,
                                        double chi_eff,
                                        double saturation,
                                        double density);

/**
 * Add a wind zone: inside the box `min` to `max` a body feels the drag of a wind along
 * `direction` (normalised) of `base_speed` plus `gust_amplitude`·sin(2π·`gust_hz`·t) m/s, with
 * `air_density` (kg/m³), `drag_coefficient` and reference `area` (m²). The zone is part of the
 * world: a world snapshot keeps its clock, and a restore needs the same zones added in the same
 * order. Returns its index, or `u32::MAX` for a null world or a bad value.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_world_add_wind_zone(AlicePhysicsWorld *world,
                                           AliceVec3 min,
                                           AliceVec3 max,
                                           AliceVec3 direction,
                                           double base_speed,
                                           double gust_amplitude,
                                           double gust_hz,
                                           double air_density,
                                           double drag_coefficient,
                                           double area);

/**
 * Add a box of fluid (`min` to `max`, surface at `max.y`): a body touching it feels the lift of
 * the volume it displaces, from its collision radius, `density` (kg/m³) and `gravity` (m/s², upward
 * lift), and the drag `drag_linear`·v + `drag_quadratic`·v·|v|. The zone is part of the world: a
 * world snapshot keeps it, and a restore needs the same zones added in the same order. Returns its
 * index, or `u32::MAX` for a null world or a bad value.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_world_add_buoyancy_zone(AlicePhysicsWorld *world,
                                               AliceVec3 min,
                                               AliceVec3 max,
                                               double density,
                                               double gravity,
                                               double drag_linear,
                                               double drag_quadratic);

/**
 * Add a rope from `start` to `end` of `segments` segments and total `mass`, falling under the
 * world's gravity, keeping `damping` of its velocity per frame (1 keeps it all). `start_body` and
 * `end_body` tie an end to a body at `start_local` / `end_local` in the body's frame, `u32::MAX`
 * for an end that is free: the rope then pulls that body and is pulled by it. The rope is part of
 * the world: a world snapshot keeps it, and a restore needs the same ropes added in the same
 * order. Returns its index, or `u32::MAX` for a null world or a bad value.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_world_add_rope(AlicePhysicsWorld *world,
                                      AliceVec3 start,
                                      AliceVec3 end,
                                      uint32_t segments,
                                      double mass,
                                      double damping,
                                      uint32_t start_body,
                                      AliceVec3 start_local,
                                      uint32_t end_body,
                                      AliceVec3 end_local);

/**
 * Write the particles of the rope at participant `index` to `out`, which holds `capacity`
 * positions. Returns how many the rope has (nothing is written when that is above `capacity`),
 * or `u32::MAX` for a null world, a null `out` or a participant that is not a rope.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`, and `out` must be valid for
 * `capacity` writes.
 */
uint32_t alice_physics_world_rope_positions(const AlicePhysicsWorld *world,
                                            uint32_t index,
                                            AliceVec3 *out,
                                            uint32_t capacity);

/**
 * Drop a body's own collision radius; it falls back to the world default.
 * Returns 1 on success, 0 for a null world or an unknown body.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_clear_collision_radius(AlicePhysicsWorld *world, uint32_t body_id);

/**
 * Add a dynamic body with a collision shape; its mass and inertia come from
 * `density`. Returns the body index, or `u32::MAX` for a null world, an
 * invalid shape, a density that is not finite and positive, or a
 * non-finite position.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_body_add_shaped(AlicePhysicsWorld *world,
                                       AlicePhysicsShape shape,
                                       double density,
                                       AliceVec3 position);

/**
 * Give an existing body a collision shape (its mass is unchanged). Returns 1
 * on success, 0 for a null world, an unknown body or an invalid shape.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_body_set_shape(AlicePhysicsWorld *world,
                                     uint32_t body_id,
                                     AlicePhysicsShape shape);

/**
 * Add the static plane `normal · p = offset` (the normal is normalised).
 * Returns the static collider index, or `u32::MAX` for a null world, a zero
 * or non-finite normal, or a non-finite offset.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_static_add_plane(AlicePhysicsWorld *world, AliceVec3 normal, double offset);

/**
 * Add a static height field: `width × depth` heights (row-major, `x`
 * fastest, both at least 2) spaced `spacing` apart from the min corner
 * `origin`. Returns the static collider index, or `u32::MAX` for a null
 * pointer, a size below 2, a non-positive spacing or a non-finite value.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 * `heights` must point to `width * depth` readable `f64`.
 */
uint32_t alice_physics_static_add_heightfield(AlicePhysicsWorld *world,
                                              const double *heights,
                                              uint32_t width,
                                              uint32_t depth,
                                              double spacing,
                                              AliceVec3 origin);

/**
 * Add a static triangle mesh: `vertices` holds `vertex_count` `x, y, z`
 * triples, `indices` holds `index_count` vertex indices (three per
 * triangle). Returns the static collider index, or `u32::MAX` for a null
 * pointer, an empty mesh, an index count that is not a multiple of 3, an
 * index past the last vertex or a non-finite coordinate.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 * `vertices` must point to `3 * vertex_count` readable `f64` and `indices`
 * to `index_count` readable `u32`.
 */
uint32_t alice_physics_static_add_trimesh(AlicePhysicsWorld *world,
                                          const double *vertices,
                                          uint32_t vertex_count,
                                          const uint32_t *indices,
                                          uint32_t index_count);

/**
 * Remove static collider `index`; later colliders shift down by one.
 * Returns 1 on success, 0 for a null world or an unknown index.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_static_remove(AlicePhysicsWorld *world, uint32_t index);

/**
 * Number of static colliders (0 for a null world).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_static_count(const AlicePhysicsWorld *world);

/**
 * Add a ball-and-socket joint: `anchor_a` on body A meets `anchor_b` on body
 * B (both in body-local coordinates). Returns the joint index, or `u32::MAX`
 * for a null world, an unknown body, `body_a == body_b` or a non-finite
 * anchor.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_joint_add_ball(AlicePhysicsWorld *world,
                                      uint32_t body_a,
                                      uint32_t body_b,
                                      AliceVec3 anchor_a,
                                      AliceVec3 anchor_b);

/**
 * Add a hinge joint: the anchors meet and `axis_a` (body A local) stays
 * aligned with `axis_b` (body B local). Returns the joint index or
 * `u32::MAX` (see [`alice_physics_joint_add_ball`]; the axes must also be
 * non-zero).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_joint_add_hinge(AlicePhysicsWorld *world,
                                       uint32_t body_a,
                                       uint32_t body_b,
                                       AliceVec3 anchor_a,
                                       AliceVec3 anchor_b,
                                       AliceVec3 axis_a,
                                       AliceVec3 axis_b);

/**
 * Add a fixed (weld) joint: the anchors meet and body B keeps the rotation
 * `relative_rotation` relative to body A (normalised; must be non-zero).
 * Returns the joint index or `u32::MAX` (see
 * [`alice_physics_joint_add_ball`]).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_joint_add_fixed(AlicePhysicsWorld *world,
                                       uint32_t body_a,
                                       uint32_t body_b,
                                       AliceVec3 anchor_a,
                                       AliceVec3 anchor_b,
                                       AliceQuat relative_rotation);

/**
 * Add a slider (prismatic) joint along `axis` (body A local, normalised;
 * must be non-zero). Returns the joint index or `u32::MAX` (see
 * [`alice_physics_joint_add_ball`]).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_joint_add_slider(AlicePhysicsWorld *world,
                                        uint32_t body_a,
                                        uint32_t body_b,
                                        AliceVec3 axis,
                                        AliceVec3 anchor_a,
                                        AliceVec3 anchor_b);

/**
 * Add a spring between the anchors with rest length `rest_length`,
 * `stiffness` and `damping` (rest length and damping finite and not
 * negative, stiffness finite and positive). Returns the joint index or
 * `u32::MAX` (see [`alice_physics_joint_add_ball`]).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_joint_add_spring(AlicePhysicsWorld *world,
                                        uint32_t body_a,
                                        uint32_t body_b,
                                        AliceVec3 anchor_a,
                                        AliceVec3 anchor_b,
                                        double rest_length,
                                        double stiffness,
                                        double damping);

/**
 * Remove joint `index`. The last joint moves into `index` (its index
 * changes). Returns 1 on success, 0 for a null world or an unknown index.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint8_t alice_physics_joint_remove(AlicePhysicsWorld *world, uint32_t index);

/**
 * Number of joints (0 for a null world).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`.
 */
uint32_t alice_physics_joint_count(const AlicePhysicsWorld *world);

/**
 * The nearest hit of a ray with the world's geometry (`PhysicsWorld::cast_ray`
 * with the default filter, excluding `exclude_body` unless it is
 * `ALICE_PHYSICS_NO_BODY`).
 *
 * Returns `ALICE_OK` with `*out_found` 1 and `*out_hit` written on a hit, or
 * `*out_found` 0 for no hit (also a zero direction or `max_t <= 0`, as the
 * Rust API; `*out_hit` is then unchanged). Otherwise a negative code, with
 * the text in `alice_physics_last_error`: `ALICE_ERR_NULL` (null world,
 * `out_hit` or `out_found`), `ALICE_ERR_NON_FINITE`, `ALICE_ERR_NO_SUCH_BODY`,
 * `ALICE_ERR_FAULTED` (the world holds a recorded fault; checked first,
 * nothing is read or written), `ALICE_ERR_WALLED_REFUSED` (an SDF collider
 * with walls and no positive clearance: kind
 * `ALICE_REFUSAL_REACH_OVER_CLEARANCE` in `*out_refusal` when it is not null)
 * or `ALICE_ERR_PANIC`.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`, or
 * null; each out pointer must be valid for writes, or null.
 */
int32_t alice_physics_world_cast_ray(const AlicePhysicsWorld *world,
                                     AliceVec3 origin,
                                     AliceVec3 direction,
                                     double max_t,
                                     uint32_t exclude_body,
                                     AliceQueryHit *out_hit,
                                     uint8_t *out_found,
                                     AliceQueryRefusal *out_refusal);

/**
 * The nearest collider a sphere of `radius` touches when its centre moves
 * from `center` along `direction` for at most `max_t`
 * (`PhysicsWorld::cast_sphere`). Status, out parameters and `exclude_body`
 * as in `alice_physics_world_cast_ray`; a negative radius gives `ALICE_OK`
 * with no hit. An SDF collider with walls admitted by the filter is
 * refused whatever the radius: `ALICE_ERR_WALLED_REFUSED` with kind
 * `ALICE_REFUSAL_WALLED`.
 *
 * # Safety
 * As `alice_physics_world_cast_ray`.
 */
int32_t alice_physics_world_cast_sphere(const AlicePhysicsWorld *world,
                                        AliceVec3 center,
                                        double radius,
                                        AliceVec3 direction,
                                        double max_t,
                                        uint32_t exclude_body,
                                        AliceQueryHit *out_hit,
                                        uint8_t *out_found,
                                        AliceQueryRefusal *out_refusal);

/**
 * The nearest collider a capsule (segment `a`-`b` grown by `radius`)
 * touches when it moves along `direction` for at most `max_t`
 * (`PhysicsWorld::cast_capsule`). Status, out parameters, `exclude_body`
 * and the walled refusal as in `alice_physics_world_cast_sphere`.
 *
 * # Safety
 * As `alice_physics_world_cast_ray`.
 */
int32_t alice_physics_world_cast_capsule(const AlicePhysicsWorld *world,
                                         AliceVec3 a,
                                         AliceVec3 b,
                                         double radius,
                                         AliceVec3 direction,
                                         double max_t,
                                         uint32_t exclude_body,
                                         AliceQueryHit *out_hit,
                                         uint8_t *out_found,
                                         AliceQueryRefusal *out_refusal);

/**
 * Every collider a sphere of `radius` about `center` overlaps
 * (`PhysicsWorld::overlap_sphere`), sorted by kind then index.
 *
 * Returns `ALICE_OK`, writes the exact number found to `*out_total` and the
 * first `min(total, capacity)` of them to `out`: when `*out_total` exceeds
 * `capacity`, call again with a larger buffer. `out` may be null when
 * `capacity` is 0 (count only). A negative radius finds nothing. Errors as
 * in `alice_physics_world_cast_sphere` (`ALICE_ERR_NULL` also for a null
 * `out` with `capacity > 0` or a null `out_total`); nothing is written to
 * `out` or `out_total` on an error.
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`, or
 * null; `out` must be valid for `capacity` writes of `AliceQueryTarget`;
 * `out_total` and `out_refusal` must be valid for writes, or null.
 */
int32_t alice_physics_world_overlap_sphere(const AlicePhysicsWorld *world,
                                           AliceVec3 center,
                                           double radius,
                                           uint32_t exclude_body,
                                           AliceQueryTarget *out,
                                           uint32_t capacity,
                                           uint64_t *out_total,
                                           AliceQueryRefusal *out_refusal);

/**
 * Observe one body (`PhysicsWorld::observe_body`). Returns 1 and writes
 * `out`; 0 for a null world or `out`, or an unknown body (`out` unchanged).
 *
 * # Safety
 * `world` must be a valid pointer from `alice_physics_world_create*`, or
 * null; `out` must be valid for writes, or null.
 */
uint8_t alice_physics_body_observe(const AlicePhysicsWorld *world,
                                   uint32_t body_id,
                                   AliceBodyObservation *out);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* ALICE_PHYSICS_H */
