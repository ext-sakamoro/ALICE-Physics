// ALICE-Physics UE5 C++ Header
// 30 FFI functions for deterministic 128-bit fixed-point physics
//
// Author: Moroya Sakamoto

#pragma once

#include <cstdint>
#include <cstring>
#include <utility>

// ============================================================================
// C API
// ============================================================================

extern "C" {

// Opaque handle
typedef void* AlicePhysicsWorldHandle;

// C-compatible 3D vector (f64 for FFI boundary)
struct AliceVec3 {
    double x;
    double y;
    double z;
};

// Raw Fix128 bits (integer part hi, fraction lo) for byte-for-byte checks
struct AliceFix128Raw {
    int64_t hi;
    uint64_t lo;
};

struct AliceVec3Fix128Raw {
    AliceFix128Raw x;
    AliceFix128Raw y;
    AliceFix128Raw z;
};

// C-compatible quaternion
struct AliceQuat {
    double x;
    double y;
    double z;
    double w;
};

// C-compatible physics config
struct AlicePhysicsConfig {
    uint32_t substeps;
    uint32_t iterations;
    double gravity_x;
    double gravity_y;
    double gravity_z;
    double damping_rate; /* 1/s, 0 = none: velocity *= exp(-damping_rate*dt) per step */
};

// C-compatible body info (read-only snapshot)
struct AliceBodyInfo {
    AliceVec3 position;
    AliceVec3 velocity;
    AliceVec3 angular_velocity;
    AliceQuat rotation;
    double inv_mass;
    uint8_t is_static;
    uint8_t is_sensor;
};

// --- World lifecycle ---
AlicePhysicsWorldHandle alice_physics_world_create();
AlicePhysicsWorldHandle alice_physics_world_create_with_config(AlicePhysicsConfig config);
void     alice_physics_world_destroy(AlicePhysicsWorldHandle world);

// --- Simulation ---
uint8_t  alice_physics_world_step(AlicePhysicsWorldHandle world, double dt);
uint8_t  alice_physics_world_step_n(AlicePhysicsWorldHandle world, double dt, uint32_t steps);
uint32_t alice_physics_world_body_count(const AlicePhysicsWorldHandle world);
/* 0 none, 1 participant, 2 rigid overflow, 3 force out of range, 4 field out of range,
 * 5 a panic left a call part way through, 255 null; while not 0, changing calls are refused */
uint8_t  alice_physics_world_fault(const AlicePhysicsWorldHandle world);

// --- Batch accessors ---
uint8_t  alice_physics_world_get_positions_batch(const AlicePhysicsWorldHandle world, double* out, uint32_t out_capacity);
uint8_t  alice_physics_world_get_velocities_batch(const AlicePhysicsWorldHandle world, double* out, uint32_t out_capacity);
uint8_t  alice_physics_world_set_velocities_batch(AlicePhysicsWorldHandle world, const double* data, uint32_t count);
uint8_t  alice_physics_body_apply_impulses_batch(AlicePhysicsWorldHandle world, const double* data, uint32_t count);

// --- Body management ---
uint32_t alice_physics_body_add_dynamic(AlicePhysicsWorldHandle world, AliceVec3 position, double mass);
uint32_t alice_physics_body_add_static(AlicePhysicsWorldHandle world, AliceVec3 position);
uint32_t alice_physics_body_add_sensor(AlicePhysicsWorldHandle world, AliceVec3 position);

// --- Body accessors ---
uint8_t  alice_physics_body_get_info(const AlicePhysicsWorldHandle world, uint32_t body_id, AliceBodyInfo* out);
uint8_t  alice_physics_body_get_position(const AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3* out);
uint8_t  alice_physics_body_set_position(AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3 position);
uint8_t  alice_physics_body_get_velocity(const AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3* out);
uint8_t  alice_physics_body_set_velocity(AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3 velocity);
uint8_t  alice_physics_body_get_rotation(const AlicePhysicsWorldHandle world, uint32_t body_id, AliceQuat* out);
uint8_t  alice_physics_body_set_rotation(AlicePhysicsWorldHandle world, uint32_t body_id, AliceQuat rotation);
uint8_t  alice_physics_body_set_angular_velocity(AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3 angular_velocity);
uint8_t  alice_physics_body_set_restitution(AlicePhysicsWorldHandle world, uint32_t body_id, double restitution);
uint8_t  alice_physics_body_set_friction(AlicePhysicsWorldHandle world, uint32_t body_id, double friction);
uint8_t  alice_physics_body_get_position_fix128_raw(const AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3Fix128Raw* out);

// --- Impulses ---
uint8_t  alice_physics_body_apply_impulse(AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3 impulse);
uint8_t  alice_physics_body_apply_impulse_at(AlicePhysicsWorldHandle world, uint32_t body_id, AliceVec3 impulse, AliceVec3 point);

// --- Config ---
AlicePhysicsConfig alice_physics_config_default();
void     alice_physics_world_set_gravity(AlicePhysicsWorldHandle world, double x, double y, double z);
void     alice_physics_world_set_substeps(AlicePhysicsWorldHandle world, uint32_t substeps);

// --- State serialization (rollback netcode) ---
uint8_t* alice_physics_state_serialize(const AlicePhysicsWorldHandle world, uint32_t* out_len);
uint8_t  alice_physics_state_deserialize(AlicePhysicsWorldHandle world, const uint8_t* data, uint32_t len);
void     alice_physics_state_free(uint8_t* data, uint32_t len);
uint8_t* alice_physics_world_snapshot(const AlicePhysicsWorldHandle world, uint32_t* out_len);
uint32_t alice_physics_world_restore(AlicePhysicsWorldHandle world, const uint8_t* data, uint32_t len);
uint8_t  alice_physics_state_digest(const AlicePhysicsWorldHandle world, uint8_t* out);
uint8_t  alice_physics_law_id(const AlicePhysicsWorldHandle world, uint8_t* out);

// --- Collision radius, shapes, static colliders, joints ---
// kind: 0 box (a,b,c half extents), 1 cylinder (a radius, b half height),
// 2 cone (a radius, b half height), 3 ellipsoid (a,b,c radii),
// 4 wedge (a width, b height, c depth), 5 torus (a major, b minor < a)
struct AlicePhysicsShape {
    uint32_t kind;
    double a;
    double b;
    double c;
};

uint8_t  alice_physics_body_set_collision_radius(AlicePhysicsWorldHandle world, uint32_t body_id, double radius);
uint32_t alice_physics_world_register_material(AlicePhysicsWorldHandle world, double friction, double restitution);
uint8_t  alice_physics_body_set_material(AlicePhysicsWorldHandle world, uint32_t body_id, uint32_t material);
uint8_t  alice_physics_body_set_axis_lock(AlicePhysicsWorldHandle world, uint32_t body_id, uint32_t bits);
uint32_t alice_physics_body_axis_lock(AlicePhysicsWorldHandle world, uint32_t body_id);
uint32_t alice_physics_world_add_magnet(AlicePhysicsWorldHandle world, AliceVec3 position, AliceVec3 moment, double radius, uint32_t material, double chi_eff, double saturation, double density);
uint32_t alice_physics_world_add_wind_zone(AlicePhysicsWorldHandle world, AliceVec3 min, AliceVec3 max, AliceVec3 direction, double base_speed, double gust_amplitude, double gust_hz, double air_density, double drag_coefficient, double area);
uint32_t alice_physics_world_add_buoyancy_zone(AlicePhysicsWorldHandle world, AliceVec3 min, AliceVec3 max, double density, double gravity, double drag_linear, double drag_quadratic);
uint32_t alice_physics_world_add_rope(AlicePhysicsWorldHandle world, AliceVec3 start, AliceVec3 end, uint32_t segments, double mass, double damping, uint32_t start_body, AliceVec3 start_local, uint32_t end_body, AliceVec3 end_local);
uint32_t alice_physics_world_rope_positions(const AlicePhysicsWorldHandle world, uint32_t index, AliceVec3* out, uint32_t capacity);
uint8_t  alice_physics_body_clear_collision_radius(AlicePhysicsWorldHandle world, uint32_t body_id);
uint32_t alice_physics_body_add_shaped(AlicePhysicsWorldHandle world, AlicePhysicsShape shape, double density, AliceVec3 position);
uint8_t  alice_physics_body_set_shape(AlicePhysicsWorldHandle world, uint32_t body_id, AlicePhysicsShape shape);
uint32_t alice_physics_static_add_plane(AlicePhysicsWorldHandle world, AliceVec3 normal, double offset);
uint32_t alice_physics_static_add_heightfield(AlicePhysicsWorldHandle world, const double* heights, uint32_t width, uint32_t depth, double spacing, AliceVec3 origin);
uint32_t alice_physics_static_add_trimesh(AlicePhysicsWorldHandle world, const double* vertices, uint32_t vertex_count, const uint32_t* indices, uint32_t index_count);
uint8_t  alice_physics_static_remove(AlicePhysicsWorldHandle world, uint32_t index);
uint32_t alice_physics_static_count(const AlicePhysicsWorldHandle world);
uint32_t alice_physics_joint_add_ball(AlicePhysicsWorldHandle world, uint32_t body_a, uint32_t body_b, AliceVec3 anchor_a, AliceVec3 anchor_b);
uint32_t alice_physics_joint_add_hinge(AlicePhysicsWorldHandle world, uint32_t body_a, uint32_t body_b, AliceVec3 anchor_a, AliceVec3 anchor_b, AliceVec3 axis_a, AliceVec3 axis_b);
uint32_t alice_physics_joint_add_fixed(AlicePhysicsWorldHandle world, uint32_t body_a, uint32_t body_b, AliceVec3 anchor_a, AliceVec3 anchor_b, AliceQuat relative_rotation);
uint32_t alice_physics_joint_add_slider(AlicePhysicsWorldHandle world, uint32_t body_a, uint32_t body_b, AliceVec3 axis, AliceVec3 anchor_a, AliceVec3 anchor_b);
uint32_t alice_physics_joint_add_spring(AlicePhysicsWorldHandle world, uint32_t body_a, uint32_t body_b, AliceVec3 anchor_a, AliceVec3 anchor_b, double rest_length, double stiffness, double damping);
uint8_t  alice_physics_joint_remove(AlicePhysicsWorldHandle world, uint32_t index);
uint32_t alice_physics_joint_count(const AlicePhysicsWorldHandle world);

// --- World queries and body observation ---
// target_kind / kind: 0 body, 1 static collider, 2 SDF collider
// exclude_body / body: UINT32_MAX means no body
struct AliceQueryHit {
    double t;
    AliceVec3 point;
    AliceVec3 normal;
    uint32_t target_kind;
    uint32_t target_index;
    uint32_t body;
};

struct AliceQueryTarget {
    uint32_t kind;
    uint32_t index;
};

// Status of a world query: ALICE_OK or a negative error code
#define ALICE_OK 0
#define ALICE_ERR_NULL -1
#define ALICE_ERR_NON_FINITE -2
#define ALICE_ERR_NO_SUCH_BODY -3
#define ALICE_ERR_WALLED_REFUSED -4
#define ALICE_ERR_FAULTED -5
#define ALICE_ERR_PANIC -6
// AliceQueryRefusal.kind: a shape query and an admitted walled SDF collider
// (any radius); a reach over a positive clearance
#define ALICE_REFUSAL_WALLED 1
#define ALICE_REFUSAL_REACH_OVER_CLEARANCE 2
// AliceQueryRefusal.kind: a ray's march read a step limit that is not
// positive or not a number (available = that limit in world units)
#define ALICE_REFUSAL_STEP_LIMIT 3
// AliceQueryRefusal.kind: a ray and a walled field with no positive clearance
#define ALICE_REFUSAL_NO_CLEARANCE 4
// AliceQueryRefusal.kind: a read through the check of another collider or at
// another scale (a bug of the library; available = 0)
#define ALICE_REFUSAL_TOKEN_MISMATCH 5

// Why a query was refused (ALICE_ERR_WALLED_REFUSED), written by the call
struct AliceQueryRefusal {
    uint32_t kind;
    uint32_t collider;
    uint32_t body;
    double required;
    double available;
    double radius;
};

struct AliceBodyObservation {
    uint32_t body_index;
    AliceVec3 position;
    AliceVec3 velocity;
    AliceQuat rotation;
    AliceVec3 angular_velocity;
    uint8_t sleeping;
    uint8_t in_contact;
};

// queries: ALICE_OK with *out_found 1 (hit written) or 0 (no hit), or a negative error code;
// out_refusal may be null and is written on ALICE_ERR_WALLED_REFUSED
int32_t  alice_physics_world_cast_ray(const AlicePhysicsWorldHandle world, AliceVec3 origin, AliceVec3 direction, double max_t, uint32_t exclude_body, AliceQueryHit* out_hit, uint8_t* out_found, AliceQueryRefusal* out_refusal);
int32_t  alice_physics_world_cast_sphere(const AlicePhysicsWorldHandle world, AliceVec3 center, double radius, AliceVec3 direction, double max_t, uint32_t exclude_body, AliceQueryHit* out_hit, uint8_t* out_found, AliceQueryRefusal* out_refusal);
int32_t  alice_physics_world_cast_capsule(const AlicePhysicsWorldHandle world, AliceVec3 a, AliceVec3 b, double radius, AliceVec3 direction, double max_t, uint32_t exclude_body, AliceQueryHit* out_hit, uint8_t* out_found, AliceQueryRefusal* out_refusal);
// writes min(total, capacity) entries and the exact total
int32_t  alice_physics_world_overlap_sphere(const AlicePhysicsWorldHandle world, AliceVec3 center, double radius, uint32_t exclude_body, AliceQueryTarget* out, uint32_t capacity, uint64_t* out_total, AliceQueryRefusal* out_refusal);
uint8_t  alice_physics_body_observe(const AlicePhysicsWorldHandle world, uint32_t body_id, AliceBodyObservation* out);

// --- Version ---
const char* alice_physics_version();

// --- Panic isolation: most recent caught panic message (take semantics) ---
char*    alice_physics_last_error(void);
void     alice_physics_clear_last_error(void);
void     alice_physics_string_free(char* s);

} // extern "C"

// ============================================================================
// RAII C++ Wrapper
// ============================================================================

namespace AlicePhysics {

/// RAII wrapper for the deterministic physics world
class FPhysicsWorld {
public:
    FPhysicsWorld()
        : Handle(alice_physics_world_create()) {}

    explicit FPhysicsWorld(AlicePhysicsConfig Config)
        : Handle(alice_physics_world_create_with_config(Config)) {}

    ~FPhysicsWorld() {
        if (Handle) alice_physics_world_destroy(Handle);
    }

    // Move only
    FPhysicsWorld(FPhysicsWorld&& Other) noexcept : Handle(Other.Handle) { Other.Handle = nullptr; }
    FPhysicsWorld& operator=(FPhysicsWorld&& Other) noexcept {
        if (this != &Other) {
            if (Handle) alice_physics_world_destroy(Handle);
            Handle = Other.Handle;
            Other.Handle = nullptr;
        }
        return *this;
    }
    FPhysicsWorld(const FPhysicsWorld&) = delete;
    FPhysicsWorld& operator=(const FPhysicsWorld&) = delete;

    // Simulation
    bool Step(double Dt) { return alice_physics_world_step(Handle, Dt) != 0; }
    bool StepN(double Dt, uint32_t Steps) { return alice_physics_world_step_n(Handle, Dt, Steps) != 0; }
    uint32_t BodyCount() const { return alice_physics_world_body_count(Handle); }
    uint8_t Fault() const { return alice_physics_world_fault(Handle); }

    // Body management
    uint32_t AddDynamic(AliceVec3 Pos, double Mass) { return alice_physics_body_add_dynamic(Handle, Pos, Mass); }
    uint32_t AddStatic(AliceVec3 Pos) { return alice_physics_body_add_static(Handle, Pos); }
    uint32_t AddSensor(AliceVec3 Pos) { return alice_physics_body_add_sensor(Handle, Pos); }

    // Body accessors
    bool GetBodyInfo(uint32_t Id, AliceBodyInfo& Out) const { return alice_physics_body_get_info(Handle, Id, &Out) != 0; }
    bool GetPosition(uint32_t Id, AliceVec3& Out) const { return alice_physics_body_get_position(Handle, Id, &Out) != 0; }
    bool SetPosition(uint32_t Id, AliceVec3 Pos) { return alice_physics_body_set_position(Handle, Id, Pos) != 0; }
    bool GetVelocity(uint32_t Id, AliceVec3& Out) const { return alice_physics_body_get_velocity(Handle, Id, &Out) != 0; }
    bool SetVelocity(uint32_t Id, AliceVec3 Vel) { return alice_physics_body_set_velocity(Handle, Id, Vel) != 0; }
    bool GetRotation(uint32_t Id, AliceQuat& Out) const { return alice_physics_body_get_rotation(Handle, Id, &Out) != 0; }
    bool SetRotation(uint32_t Id, AliceQuat Rot) { return alice_physics_body_set_rotation(Handle, Id, Rot) != 0; }
    bool SetAngularVelocity(uint32_t Id, AliceVec3 W) { return alice_physics_body_set_angular_velocity(Handle, Id, W) != 0; }
    bool SetRestitution(uint32_t Id, double R) { return alice_physics_body_set_restitution(Handle, Id, R) != 0; }
    bool SetFriction(uint32_t Id, double F) { return alice_physics_body_set_friction(Handle, Id, F) != 0; }

    // Impulses
    bool ApplyImpulse(uint32_t Id, AliceVec3 Imp) { return alice_physics_body_apply_impulse(Handle, Id, Imp) != 0; }
    bool ApplyImpulseAt(uint32_t Id, AliceVec3 Imp, AliceVec3 Pt) { return alice_physics_body_apply_impulse_at(Handle, Id, Imp, Pt) != 0; }

    // Batch
    bool GetPositionsBatch(double* Out, uint32_t Cap) const { return alice_physics_world_get_positions_batch(Handle, Out, Cap) != 0; }
    bool GetVelocitiesBatch(double* Out, uint32_t Cap) const { return alice_physics_world_get_velocities_batch(Handle, Out, Cap) != 0; }
    bool SetVelocitiesBatch(const double* Data, uint32_t Count) { return alice_physics_world_set_velocities_batch(Handle, Data, Count) != 0; }
    bool ApplyImpulsesBatch(const double* Data, uint32_t Count) { return alice_physics_body_apply_impulses_batch(Handle, Data, Count) != 0; }

    // World queries (ExcludeBody UINT32_MAX: none) and body observation
    // Each query returns ALICE_OK or a negative ALICE_ERR_* code; Found is set only on ALICE_OK,
    // Refusal (optional) is written on ALICE_ERR_WALLED_REFUSED.
    int32_t CastRay(AliceVec3 Origin, AliceVec3 Dir, double MaxT, AliceQueryHit& Out, bool& Found, uint32_t ExcludeBody = UINT32_MAX, AliceQueryRefusal* Refusal = nullptr) const { uint8_t F = 0; int32_t S = alice_physics_world_cast_ray(Handle, Origin, Dir, MaxT, ExcludeBody, &Out, &F, Refusal); Found = S == ALICE_OK && F != 0; return S; }
    int32_t CastSphere(AliceVec3 Center, double Radius, AliceVec3 Dir, double MaxT, AliceQueryHit& Out, bool& Found, uint32_t ExcludeBody = UINT32_MAX, AliceQueryRefusal* Refusal = nullptr) const { uint8_t F = 0; int32_t S = alice_physics_world_cast_sphere(Handle, Center, Radius, Dir, MaxT, ExcludeBody, &Out, &F, Refusal); Found = S == ALICE_OK && F != 0; return S; }
    int32_t CastCapsule(AliceVec3 A, AliceVec3 B, double Radius, AliceVec3 Dir, double MaxT, AliceQueryHit& Out, bool& Found, uint32_t ExcludeBody = UINT32_MAX, AliceQueryRefusal* Refusal = nullptr) const { uint8_t F = 0; int32_t S = alice_physics_world_cast_capsule(Handle, A, B, Radius, Dir, MaxT, ExcludeBody, &Out, &F, Refusal); Found = S == ALICE_OK && F != 0; return S; }
    // Writes min(Total, Capacity) entries; Total is the exact number found.
    int32_t OverlapSphere(AliceVec3 Center, double Radius, AliceQueryTarget* Out, uint32_t Capacity, uint64_t& Total, uint32_t ExcludeBody = UINT32_MAX, AliceQueryRefusal* Refusal = nullptr) const { return alice_physics_world_overlap_sphere(Handle, Center, Radius, ExcludeBody, Out, Capacity, &Total, Refusal); }
    bool ObserveBody(uint32_t Id, AliceBodyObservation& Out) const { return alice_physics_body_observe(Handle, Id, &Out) != 0; }

    // Config
    void SetGravity(double X, double Y, double Z) { alice_physics_world_set_gravity(Handle, X, Y, Z); }
    void SetSubsteps(uint32_t N) { alice_physics_world_set_substeps(Handle, N); }

    // State serialization
    struct SerializedState {
        uint8_t* Data = nullptr;
        uint32_t Len = 0;
        ~SerializedState() { if (Data) alice_physics_state_free(Data, Len); }
        SerializedState() = default;
        SerializedState(SerializedState&& O) noexcept : Data(O.Data), Len(O.Len) { O.Data = nullptr; O.Len = 0; }
        SerializedState& operator=(SerializedState&& O) noexcept {
            if (this != &O) { if (Data) alice_physics_state_free(Data, Len); Data = O.Data; Len = O.Len; O.Data = nullptr; O.Len = 0; }
            return *this;
        }
        SerializedState(const SerializedState&) = delete;
        SerializedState& operator=(const SerializedState&) = delete;
    };

    SerializedState Serialize() const {
        SerializedState S;
        S.Data = alice_physics_state_serialize(Handle, &S.Len);
        return S;
    }

    bool Deserialize(const uint8_t* Data, uint32_t Len) {
        return alice_physics_state_deserialize(Handle, Data, Len) != 0;
    }

    bool IsValid() const { return Handle != nullptr; }

private:
    AlicePhysicsWorldHandle Handle = nullptr;
};

} // namespace AlicePhysics
