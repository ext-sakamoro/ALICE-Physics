// ALICE-Physics: Deterministic 128-bit Fixed-Point Physics Engine
// Unity C# Bindings (P/Invoke)
//
// Author: Moroya Sakamoto
// License: LicenseRef-Proprietary
//
// Usage:
//   var world = new AlicePhysicsWorld();
//   uint bodyId = world.AddDynamicBody(new Vector3(0, 10, 0), 1.0);
//   world.Step(1.0 / 60.0);
//   Vector3 pos = world.GetBodyPosition(bodyId);
//   world.Dispose();
//
// Vector3 holds float: a value float cannot represent (0.6) reaches the engine as
// its nearest float, so it gives other bits than a caller passing the double 0.6.

using System;
using System.Runtime.InteropServices;
using UnityEngine;

namespace AlicePhysics
{
    // ========================================================================
    // Native Types (must match alice_physics.h)
    // ========================================================================

    [StructLayout(LayoutKind.Sequential)]
    public struct AliceVec3
    {
        public double x;
        public double y;
        public double z;

        public AliceVec3(double x, double y, double z)
        {
            this.x = x;
            this.y = y;
            this.z = z;
        }

        public static AliceVec3 FromVector3(Vector3 v)
        {
            return new AliceVec3(v.x, v.y, v.z);
        }

        public Vector3 ToVector3()
        {
            return new Vector3((float)x, (float)y, (float)z);
        }

        public static readonly AliceVec3 Zero = new AliceVec3(0, 0, 0);
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct AliceQuat
    {
        public double x;
        public double y;
        public double z;
        public double w;

        public AliceQuat(double x, double y, double z, double w)
        {
            this.x = x;
            this.y = y;
            this.z = z;
            this.w = w;
        }

        public Quaternion ToQuaternion()
        {
            return new Quaternion((float)x, (float)y, (float)z, (float)w);
        }

        public static readonly AliceQuat Identity = new AliceQuat(0, 0, 0, 1);
    }

    /// <summary>Raw Fix128 bits (integer part hi, fraction lo) for byte-for-byte checks.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AliceFix128Raw
    {
        public long hi;
        public ulong lo;
    }

    /// <summary>Raw Fix128 3-vector.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AliceVec3Fix128Raw
    {
        public AliceFix128Raw x;
        public AliceFix128Raw y;
        public AliceFix128Raw z;
    }

    /// <summary>
    /// Collision shape. kind: 0 box (half extents a, b, c), 1 cylinder (radius a,
    /// half height b), 2 cone (radius a, half height b), 3 ellipsoid (radii a, b, c),
    /// 4 wedge (width a, height b, depth c), 5 torus (major radius a, minor radius b &lt; a).
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AlicePhysicsShape
    {
        public uint kind;
        public double a;
        public double b;
        public double c;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct AlicePhysicsConfig
    {
        public uint substeps;
        public uint iterations;
        public double gravityX;
        public double gravityY;
        public double gravityZ;
        public double damping_rate; // 1/s, 0 = none: velocity *= exp(-damping_rate*dt) per step
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct AliceBodyInfo
    {
        public AliceVec3 position;
        public AliceVec3 velocity;
        public AliceVec3 angularVelocity;
        public AliceQuat rotation;
        public double invMass;
        public byte isStatic;
        public byte isSensor;
    }

    /// <summary>
    /// Hit of a world query against the collided geometry. targetKind: 0 body,
    /// 1 static collider, 2 SDF collider; body is AlicePhysicsWorld.NoBody when
    /// the hit belongs to no body.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AliceQueryHit
    {
        public double t;
        public AliceVec3 point;
        public AliceVec3 normal;
        public uint targetKind;
        public uint targetIndex;
        public uint body;
    }

    /// <summary>One collider found by an overlap query (kind as AliceQueryHit.targetKind).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AliceQueryTarget
    {
        public uint kind;
        public uint index;
    }

    /// <summary>
    /// Why a world query was refused (status AliceStatus.WalledRefused), written by the
    /// refused call: kind (AliceQueryRefusal.Walled: a shape query and an admitted walled
    /// SDF collider, any radius; ReachOverClearance: a reach over a positive clearance;
    /// StepLimit: a march read a step limit that is not positive; NoClearance: a ray
    /// and a walled field with no positive clearance), the collider, its body (NoBody for a static one), the reach
    /// the query reads the field with, the clearance in world units, and the radius.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AliceQueryRefusal
    {
        public uint kind;
        public uint collider;
        public uint body;
        public double required;
        public double available;
        public double radius;

        public const uint Walled = 1;
        public const uint ReachOverClearance = 2;
        public const uint StepLimit = 3;
        public const uint NoClearance = 4;
        // a read through the check of another collider or at another scale (a bug of the library; available = 0)
        public const uint TokenMismatch = 5;
    }

    /// <summary>Status codes of the world queries (ALICE_OK / ALICE_ERR_* in the C header).</summary>
    public static class AliceStatus
    {
        public const int Ok = 0;
        public const int Null = -1;
        public const int NonFinite = -2;
        public const int NoSuchBody = -3;
        public const int WalledRefused = -4;
        public const int Faulted = -5;
        public const int Panic = -6;
    }

    /// <summary>A world query returned an error code; Refusal is set for WalledRefused.</summary>
    public class AlicePhysicsQueryException : Exception
    {
        public int Status { get; }
        public AliceQueryRefusal? Refusal { get; }

        public AlicePhysicsQueryException(int status, AliceQueryRefusal? refusal, string message)
            : base(message)
        {
            Status = status;
            Refusal = refusal;
        }
    }

    /// <summary>Observation of one body.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct AliceBodyObservation
    {
        public uint bodyIndex;
        public AliceVec3 position;
        public AliceVec3 velocity;
        public AliceQuat rotation;
        public AliceVec3 angularVelocity;
        public byte sleeping;
        public byte inContact;
    }

    // ========================================================================
    // P/Invoke Declarations
    // ========================================================================

    internal static class Native
    {
#if UNITY_IOS && !UNITY_EDITOR
        private const string DLL = "__Internal";
#else
        private const string DLL = "alice_physics";
#endif

        // World lifecycle
        [DllImport(DLL)] public static extern IntPtr alice_physics_world_create();
        [DllImport(DLL)] public static extern IntPtr alice_physics_world_create_with_config(AlicePhysicsConfig config);
        [DllImport(DLL)] public static extern void alice_physics_world_destroy(IntPtr world);
        [DllImport(DLL)] public static extern byte alice_physics_world_step(IntPtr world, double dt);
        [DllImport(DLL)] public static extern byte alice_physics_world_fault(IntPtr world);
        [DllImport(DLL)] public static extern uint alice_physics_world_body_count(IntPtr world);

        // Body management
        [DllImport(DLL)] public static extern uint alice_physics_body_add_dynamic(IntPtr world, AliceVec3 position, double mass);
        [DllImport(DLL)] public static extern uint alice_physics_body_add_static(IntPtr world, AliceVec3 position);
        [DllImport(DLL)] public static extern uint alice_physics_body_add_sensor(IntPtr world, AliceVec3 position);
        [DllImport(DLL)] public static extern byte alice_physics_body_get_info(IntPtr world, uint bodyId, out AliceBodyInfo info);
        [DllImport(DLL)] public static extern byte alice_physics_body_get_position(IntPtr world, uint bodyId, out AliceVec3 position);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_position(IntPtr world, uint bodyId, AliceVec3 position);
        [DllImport(DLL)] public static extern byte alice_physics_body_get_velocity(IntPtr world, uint bodyId, out AliceVec3 velocity);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_velocity(IntPtr world, uint bodyId, AliceVec3 velocity);
        [DllImport(DLL)] public static extern byte alice_physics_body_get_rotation(IntPtr world, uint bodyId, out AliceQuat rotation);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_rotation(IntPtr world, uint bodyId, AliceQuat rotation);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_angular_velocity(IntPtr world, uint bodyId, AliceVec3 angularVelocity);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_restitution(IntPtr world, uint bodyId, double restitution);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_friction(IntPtr world, uint bodyId, double friction);
        [DllImport(DLL)] public static extern byte alice_physics_body_get_position_fix128_raw(IntPtr world, uint bodyId, out AliceVec3Fix128Raw position);
        [DllImport(DLL)] public static extern byte alice_physics_world_step_n(IntPtr world, double dt, uint steps);
        [DllImport(DLL)] public static extern byte alice_physics_world_get_positions_batch(IntPtr world, double[] output, uint outCapacity);
        [DllImport(DLL)] public static extern byte alice_physics_world_get_velocities_batch(IntPtr world, double[] output, uint outCapacity);
        [DllImport(DLL)] public static extern byte alice_physics_world_set_velocities_batch(IntPtr world, double[] data, uint count);
        [DllImport(DLL)] public static extern byte alice_physics_body_apply_impulses_batch(IntPtr world, double[] data, uint count);
        [DllImport(DLL)] public static extern byte alice_physics_body_apply_impulse(IntPtr world, uint bodyId, AliceVec3 impulse);
        [DllImport(DLL)] public static extern byte alice_physics_body_apply_impulse_at(IntPtr world, uint bodyId, AliceVec3 impulse, AliceVec3 point);

        // Config
        [DllImport(DLL)] public static extern AlicePhysicsConfig alice_physics_config_default();
        [DllImport(DLL)] public static extern void alice_physics_world_set_gravity(IntPtr world, double x, double y, double z);
        [DllImport(DLL)] public static extern void alice_physics_world_set_substeps(IntPtr world, uint substeps);

        // State serialization
        [DllImport(DLL)] public static extern IntPtr alice_physics_state_serialize(IntPtr world, out uint len);
        [DllImport(DLL)] public static extern byte alice_physics_state_deserialize(IntPtr world, IntPtr data, uint len);
        [DllImport(DLL)] public static extern void alice_physics_state_free(IntPtr data, uint len);
        [DllImport(DLL)] public static extern IntPtr alice_physics_world_snapshot(IntPtr world, out uint len);
        [DllImport(DLL)] public static extern uint alice_physics_world_restore(IntPtr world, IntPtr data, uint len);
        [DllImport(DLL)] public static extern byte alice_physics_state_digest(IntPtr world, byte[] out32);
        [DllImport(DLL)] public static extern byte alice_physics_law_id(IntPtr world, byte[] out32);

        // Collision radius, shapes, static colliders, joints
        [DllImport(DLL)] public static extern byte alice_physics_body_set_collision_radius(IntPtr world, uint bodyId, double radius);
        [DllImport(DLL)] public static extern uint alice_physics_world_register_material(IntPtr world, double friction, double restitution);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_material(IntPtr world, uint bodyId, uint material);
        [DllImport(DLL)] public static extern uint alice_physics_world_add_wind_zone(IntPtr world, AliceVec3 min, AliceVec3 max, AliceVec3 direction, double baseSpeed, double gustAmplitude, double gustHz, double airDensity, double dragCoefficient, double area);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_axis_lock(IntPtr world, uint bodyId, uint bits);
        [DllImport(DLL)] public static extern uint alice_physics_body_axis_lock(IntPtr world, uint bodyId);
        [DllImport(DLL)] public static extern uint alice_physics_world_add_magnet(IntPtr world, AliceVec3 position, AliceVec3 moment, double radius, uint material, double chiEff, double saturation, double density);
        [DllImport(DLL)] public static extern uint alice_physics_world_add_buoyancy_zone(IntPtr world, AliceVec3 min, AliceVec3 max, double density, double gravity, double dragLinear, double dragQuadratic);
        [DllImport(DLL)] public static extern uint alice_physics_world_add_rope(IntPtr world, AliceVec3 start, AliceVec3 end, uint segments, double mass, double damping, uint startBody, AliceVec3 startLocal, uint endBody, AliceVec3 endLocal);
        [DllImport(DLL)] public static extern uint alice_physics_world_rope_positions(IntPtr world, uint index, [Out] AliceVec3[] positions, uint capacity);
        [DllImport(DLL)] public static extern byte alice_physics_body_clear_collision_radius(IntPtr world, uint bodyId);
        [DllImport(DLL)] public static extern uint alice_physics_body_add_shaped(IntPtr world, AlicePhysicsShape shape, double density, AliceVec3 position);
        [DllImport(DLL)] public static extern byte alice_physics_body_set_shape(IntPtr world, uint bodyId, AlicePhysicsShape shape);
        [DllImport(DLL)] public static extern uint alice_physics_static_add_plane(IntPtr world, AliceVec3 normal, double offset);
        [DllImport(DLL)] public static extern uint alice_physics_static_add_heightfield(IntPtr world, double[] heights, uint width, uint depth, double spacing, AliceVec3 origin);
        [DllImport(DLL)] public static extern uint alice_physics_static_add_trimesh(IntPtr world, double[] vertices, uint vertexCount, uint[] indices, uint indexCount);
        [DllImport(DLL)] public static extern byte alice_physics_static_remove(IntPtr world, uint index);
        [DllImport(DLL)] public static extern uint alice_physics_static_count(IntPtr world);
        [DllImport(DLL)] public static extern uint alice_physics_joint_add_ball(IntPtr world, uint bodyA, uint bodyB, AliceVec3 anchorA, AliceVec3 anchorB);
        [DllImport(DLL)] public static extern uint alice_physics_joint_add_hinge(IntPtr world, uint bodyA, uint bodyB, AliceVec3 anchorA, AliceVec3 anchorB, AliceVec3 axisA, AliceVec3 axisB);
        [DllImport(DLL)] public static extern uint alice_physics_joint_add_fixed(IntPtr world, uint bodyA, uint bodyB, AliceVec3 anchorA, AliceVec3 anchorB, AliceQuat relativeRotation);
        [DllImport(DLL)] public static extern uint alice_physics_joint_add_slider(IntPtr world, uint bodyA, uint bodyB, AliceVec3 axis, AliceVec3 anchorA, AliceVec3 anchorB);
        [DllImport(DLL)] public static extern uint alice_physics_joint_add_spring(IntPtr world, uint bodyA, uint bodyB, AliceVec3 anchorA, AliceVec3 anchorB, double restLength, double stiffness, double damping);
        [DllImport(DLL)] public static extern byte alice_physics_joint_remove(IntPtr world, uint index);
        [DllImport(DLL)] public static extern uint alice_physics_joint_count(IntPtr world);

        // World queries and body observation
        [DllImport(DLL)] public static extern int alice_physics_world_cast_ray(IntPtr world, AliceVec3 origin, AliceVec3 direction, double maxT, uint excludeBody, out AliceQueryHit hit, out byte found, out AliceQueryRefusal refusal);
        [DllImport(DLL)] public static extern int alice_physics_world_cast_sphere(IntPtr world, AliceVec3 center, double radius, AliceVec3 direction, double maxT, uint excludeBody, out AliceQueryHit hit, out byte found, out AliceQueryRefusal refusal);
        [DllImport(DLL)] public static extern int alice_physics_world_cast_capsule(IntPtr world, AliceVec3 a, AliceVec3 b, double radius, AliceVec3 direction, double maxT, uint excludeBody, out AliceQueryHit hit, out byte found, out AliceQueryRefusal refusal);
        [DllImport(DLL)] public static extern int alice_physics_world_overlap_sphere(IntPtr world, AliceVec3 center, double radius, uint excludeBody, [Out] AliceQueryTarget[] output, uint capacity, out ulong total, out AliceQueryRefusal refusal);
        [DllImport(DLL)] public static extern byte alice_physics_body_observe(IntPtr world, uint bodyId, out AliceBodyObservation observation);

        // Version
        [DllImport(DLL)] public static extern IntPtr alice_physics_version();
        // Panic isolation (1.2.0): sentinel return + per-thread message
        [DllImport(DLL)] public static extern IntPtr alice_physics_last_error();
        [DllImport(DLL)] public static extern void alice_physics_clear_last_error();
        [DllImport(DLL)] public static extern void alice_physics_string_free(IntPtr s);
    }

    // ========================================================================
    // High-Level API
    // ========================================================================

    /// <summary>
    /// Deterministic physics world. Uses 128-bit fixed-point internally.
    /// Implements IDisposable for safe native memory management.
    /// </summary>
    public class AlicePhysicsWorld : IDisposable
    {
        private IntPtr _ptr;
        private bool _disposed;

        /// <summary>Create a world with default config (gravity=-10, substeps=8).</summary>
        public AlicePhysicsWorld()
        {
            _ptr = Native.alice_physics_world_create();
        }

        /// <summary>Create a world with custom config.</summary>
        public AlicePhysicsWorld(AlicePhysicsConfig config)
        {
            _ptr = Native.alice_physics_world_create_with_config(config);
        }

        ~AlicePhysicsWorld()
        {
            Dispose(false);
        }

        public void Dispose()
        {
            Dispose(true);
            GC.SuppressFinalize(this);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (!_disposed && _ptr != IntPtr.Zero)
            {
                Native.alice_physics_world_destroy(_ptr);
                _ptr = IntPtr.Zero;
                _disposed = true;
            }
        }

        private void ThrowIfDisposed()
        {
            if (_disposed) throw new ObjectDisposedException(nameof(AlicePhysicsWorld));
        }

        /// <summary>Native pointer (for advanced use).</summary>
        public IntPtr NativePtr => _ptr;

        // -- Simulation --

        /// <summary>Step simulation by dt seconds.</summary>
        public void Step(double dt)
        {
            ThrowIfDisposed();
            Native.alice_physics_world_step(_ptr, dt);
        }

        /// <summary>Number of bodies.</summary>
        public uint BodyCount
        {
            get { ThrowIfDisposed(); return Native.alice_physics_world_body_count(_ptr); }
        }

        /// <summary>
        /// The world's recorded fault: 0 none, 1 participant, 2 rigid overflow,
        /// 3 participant force out of range, 4 field commit out of range,
        /// 5 a panic left a call part way through. While it is not 0, every call
        /// that changes the world is refused; reads still answer from a state
        /// that may be half-updated. Read what is needed, then dispose the world.
        /// </summary>
        public byte Fault
        {
            get { ThrowIfDisposed(); return Native.alice_physics_world_fault(_ptr); }
        }

        // -- Body creation --

        /// <summary>Add a dynamic body.</summary>
        public uint AddDynamicBody(Vector3 position, double mass)
        {
            ThrowIfDisposed();
            return Native.alice_physics_body_add_dynamic(_ptr, AliceVec3.FromVector3(position), mass);
        }

        /// <summary>Add a static (immovable) body.</summary>
        public uint AddStaticBody(Vector3 position)
        {
            ThrowIfDisposed();
            return Native.alice_physics_body_add_static(_ptr, AliceVec3.FromVector3(position));
        }

        /// <summary>Add a sensor (trigger) body.</summary>
        public uint AddSensorBody(Vector3 position)
        {
            ThrowIfDisposed();
            return Native.alice_physics_body_add_sensor(_ptr, AliceVec3.FromVector3(position));
        }

        // -- Body state --

        /// <summary>Get full body info snapshot.</summary>
        public AliceBodyInfo GetBodyInfo(uint bodyId)
        {
            ThrowIfDisposed();
            AliceBodyInfo info;
            Native.alice_physics_body_get_info(_ptr, bodyId, out info);
            return info;
        }

        /// <summary>Get body position as Vector3.</summary>
        public Vector3 GetBodyPosition(uint bodyId)
        {
            ThrowIfDisposed();
            AliceVec3 pos;
            Native.alice_physics_body_get_position(_ptr, bodyId, out pos);
            return pos.ToVector3();
        }

        /// <summary>Add a wind zone over a box: drag of a wind along direction (normalised), baseSpeed + gustAmplitude*sin(2*pi*gustHz*t) m/s. Part of the world's state. Returns its index, or uint.MaxValue for a bad value. min, max and direction are Unity Vector3 (float): the zone is built from float-rounded corners, so a scene built here is bit-identical to the same scene built in C# but not to one built from doubles through wasm, C or Python.</summary>
        public uint AddWindZone(Vector3 min, Vector3 max, Vector3 direction, double baseSpeed, double gustAmplitude, double gustHz, double airDensity, double dragCoefficient, double area)
        {
            ThrowIfDisposed();
            return Native.alice_physics_world_add_wind_zone(_ptr, AliceVec3.FromVector3(min), AliceVec3.FromVector3(max), AliceVec3.FromVector3(direction), baseSpeed, gustAmplitude, gustHz, airDensity, dragCoefficient, area);
        }

        /// <summary>Add a box of fluid, surface at the top: lift of the volume a body displaces (from its collision radius, density, gravity) and drag dragLinear*v + dragQuadratic*v*|v|. Part of the world: a snapshot keeps it, a restore needs the same zones in the same order. Returns its index, uint.MaxValue for a bad value.</summary>
        public uint AddBuoyancyZone(Vector3 min, Vector3 max, double density, double gravity, double dragLinear, double dragQuadratic)
        {
            ThrowIfDisposed();
            return Native.alice_physics_world_add_buoyancy_zone(_ptr, AliceVec3.FromVector3(min), AliceVec3.FromVector3(max), density, gravity, dragLinear, dragQuadratic);
        }

        /// <summary>Add a rope from start to end, falling under the world's gravity. startBody / endBody (uint.MaxValue = free) tie an end to a body at a local anchor. Part of the world snapshot. Returns its index or uint.MaxValue.</summary>
        public uint AddRope(Vector3 start, Vector3 end, uint segments, double mass, double damping, uint startBody, Vector3 startLocal, uint endBody, Vector3 endLocal)
        {
            ThrowIfDisposed();
            return Native.alice_physics_world_add_rope(_ptr, AliceVec3.FromVector3(start), AliceVec3.FromVector3(end), segments, mass, damping, startBody, AliceVec3.FromVector3(startLocal), endBody, AliceVec3.FromVector3(endLocal));
        }

        /// <summary>The particles of the rope at participant index, or null when that participant is not a rope.</summary>
        public Vector3[] GetRopePositions(uint index)
        {
            ThrowIfDisposed();
            uint count = Native.alice_physics_world_rope_positions(_ptr, index, new AliceVec3[1], 1);
            if (count == uint.MaxValue) return null;
            var raw = new AliceVec3[count];
            Native.alice_physics_world_rope_positions(_ptr, index, raw, count);
            var result = new Vector3[count];
            for (uint i = 0; i < count; i++) result[i] = raw[i].ToVector3();
            return result;
        }

        /// <summary>Set body position.</summary>
        public void SetBodyPosition(uint bodyId, Vector3 position)
        {
            ThrowIfDisposed();
            Native.alice_physics_body_set_position(_ptr, bodyId, AliceVec3.FromVector3(position));
        }

        /// <summary>Get body velocity as Vector3.</summary>
        public Vector3 GetBodyVelocity(uint bodyId)
        {
            ThrowIfDisposed();
            AliceVec3 vel;
            Native.alice_physics_body_get_velocity(_ptr, bodyId, out vel);
            return vel.ToVector3();
        }

        /// <summary>Set body velocity.</summary>
        public void SetBodyVelocity(uint bodyId, Vector3 velocity)
        {
            ThrowIfDisposed();
            Native.alice_physics_body_set_velocity(_ptr, bodyId, AliceVec3.FromVector3(velocity));
        }

        /// <summary>Get body rotation as Quaternion.</summary>
        public Quaternion GetBodyRotation(uint bodyId)
        {
            ThrowIfDisposed();
            AliceQuat rot;
            Native.alice_physics_body_get_rotation(_ptr, bodyId, out rot);
            return rot.ToQuaternion();
        }

        /// <summary>Set body orientation (normalised). False for an unknown body, a component that is not finite, or the zero quaternion.</summary>
        public bool SetBodyRotation(uint bodyId, AliceQuat rotation)
        {
            ThrowIfDisposed();
            return Native.alice_physics_body_set_rotation(_ptr, bodyId, rotation) != 0;
        }

        /// <summary>Set body angular velocity (world frame, rad/s). False for an unknown body or a component that is not finite.</summary>
        public bool SetBodyAngularVelocity(uint bodyId, Vector3 angularVelocity)
        {
            ThrowIfDisposed();
            return Native.alice_physics_body_set_angular_velocity(_ptr, bodyId, AliceVec3.FromVector3(angularVelocity)) != 0;
        }

        /// <summary>Set body restitution (bounciness).</summary>
        public void SetBodyRestitution(uint bodyId, double restitution)
        {
            ThrowIfDisposed();
            Native.alice_physics_body_set_restitution(_ptr, bodyId, restitution);
        }

        /// <summary>Set body friction.</summary>
        public void SetBodyFriction(uint bodyId, double friction)
        {
            ThrowIfDisposed();
            Native.alice_physics_body_set_friction(_ptr, bodyId, friction);
        }

        /// <summary>Apply impulse at center of mass.</summary>
        public void ApplyImpulse(uint bodyId, Vector3 impulse)
        {
            ThrowIfDisposed();
            Native.alice_physics_body_apply_impulse(_ptr, bodyId, AliceVec3.FromVector3(impulse));
        }

        /// <summary>Apply impulse at a world-space point.</summary>
        public void ApplyImpulseAt(uint bodyId, Vector3 impulse, Vector3 point)
        {
            ThrowIfDisposed();
            Native.alice_physics_body_apply_impulse_at(_ptr, bodyId, AliceVec3.FromVector3(impulse), AliceVec3.FromVector3(point));
        }

        // -- World queries and body observation --

        /// <summary>excludeBody value meaning "exclude no body".</summary>
        public const uint NoBody = uint.MaxValue;

        /// <summary>The error of a query that did not return AliceStatus.Ok, with the native text.</summary>
        private static AlicePhysicsQueryException QueryError(int status, AliceQueryRefusal refusal)
        {
            string text = "alice-physics: query failed with status " + status;
            IntPtr p = Native.alice_physics_last_error();
            if (p != IntPtr.Zero)
            {
                text = Marshal.PtrToStringAnsi(p) ?? text;
                Native.alice_physics_string_free(p);
            }
            return new AlicePhysicsQueryException(status, status == AliceStatus.WalledRefused ? refusal : (AliceQueryRefusal?)null, text);
        }

        /// <summary>Nearest ray hit against the collided geometry; false for no hit.
        /// Throws AlicePhysicsQueryException for a refused argument or a refused world.</summary>
        public bool CastRay(Vector3 origin, Vector3 direction, double maxT, out AliceQueryHit hit, uint excludeBody = NoBody)
        {
            ThrowIfDisposed();
            int s = Native.alice_physics_world_cast_ray(_ptr, AliceVec3.FromVector3(origin), AliceVec3.FromVector3(direction), maxT, excludeBody, out hit, out byte found, out AliceQueryRefusal refusal);
            if (s != AliceStatus.Ok) throw QueryError(s, refusal);
            return found != 0;
        }

        /// <summary>Nearest hit of a sphere moving along direction; false for no hit. Throws as CastRay.</summary>
        public bool CastSphere(Vector3 center, double radius, Vector3 direction, double maxT, out AliceQueryHit hit, uint excludeBody = NoBody)
        {
            ThrowIfDisposed();
            int s = Native.alice_physics_world_cast_sphere(_ptr, AliceVec3.FromVector3(center), radius, AliceVec3.FromVector3(direction), maxT, excludeBody, out hit, out byte found, out AliceQueryRefusal refusal);
            if (s != AliceStatus.Ok) throw QueryError(s, refusal);
            return found != 0;
        }

        /// <summary>Nearest hit of a capsule (segment a-b grown by radius) moving along direction; false for no hit. Throws as CastRay.</summary>
        public bool CastCapsule(Vector3 a, Vector3 b, double radius, Vector3 direction, double maxT, out AliceQueryHit hit, uint excludeBody = NoBody)
        {
            ThrowIfDisposed();
            int s = Native.alice_physics_world_cast_capsule(_ptr, AliceVec3.FromVector3(a), AliceVec3.FromVector3(b), radius, AliceVec3.FromVector3(direction), maxT, excludeBody, out hit, out byte found, out AliceQueryRefusal refusal);
            if (s != AliceStatus.Ok) throw QueryError(s, refusal);
            return found != 0;
        }

        /// <summary>Colliders a sphere overlaps, sorted by kind then index. Throws as CastRay.</summary>
        public AliceQueryTarget[] OverlapSphere(Vector3 center, double radius, uint excludeBody = NoBody)
        {
            ThrowIfDisposed();
            AliceVec3 c = AliceVec3.FromVector3(center);
            int s = Native.alice_physics_world_overlap_sphere(_ptr, c, radius, excludeBody, null, 0, out ulong total, out AliceQueryRefusal refusal);
            if (s != AliceStatus.Ok) throw QueryError(s, refusal);
            if (total == 0) return Array.Empty<AliceQueryTarget>();
            var result = new AliceQueryTarget[checked((int)total)];
            s = Native.alice_physics_world_overlap_sphere(_ptr, c, radius, excludeBody, result, checked((uint)total), out ulong again, out refusal);
            if (s != AliceStatus.Ok) throw QueryError(s, refusal);
            if (again != total) throw new InvalidOperationException("the overlap changed between two calls on one world");
            return result;
        }

        /// <summary>Observe one body; false for an unknown body.</summary>
        public bool ObserveBody(uint bodyId, out AliceBodyObservation observation)
        {
            ThrowIfDisposed();
            return Native.alice_physics_body_observe(_ptr, bodyId, out observation) != 0;
        }

        // -- Config --

        /// <summary>Set gravity.</summary>
        public void SetGravity(Vector3 gravity)
        {
            ThrowIfDisposed();
            Native.alice_physics_world_set_gravity(_ptr, gravity.x, gravity.y, gravity.z);
        }

        /// <summary>Set substeps per frame.</summary>
        public void SetSubsteps(uint substeps)
        {
            ThrowIfDisposed();
            Native.alice_physics_world_set_substeps(_ptr, substeps);
        }

        // -- State serialization (rollback netcode) --

        /// <summary>Serialize world state to byte array.</summary>
        public byte[] SerializeState()
        {
            ThrowIfDisposed();
            uint len;
            IntPtr data = Native.alice_physics_state_serialize(_ptr, out len);
            if (data == IntPtr.Zero || len == 0) return Array.Empty<byte>();

            byte[] result = new byte[len];
            Marshal.Copy(data, result, 0, (int)len);
            Native.alice_physics_state_free(data, len);
            return result;
        }

        /// <summary>Deserialize (restore) world state from byte array.</summary>
        public bool DeserializeState(byte[] data)
        {
            ThrowIfDisposed();
            if (data == null || data.Length == 0) return false;

            IntPtr buf = Marshal.AllocHGlobal(data.Length);
            try
            {
                Marshal.Copy(data, 0, buf, data.Length);
                return Native.alice_physics_state_deserialize(_ptr, buf, (uint)data.Length) != 0;
            }
            finally
            {
                Marshal.FreeHGlobal(buf);
            }
        }

        /// <summary>The whole world as bytes (bodies, joints, constraints, static colliders, materials).</summary>
        public byte[] SnapshotWorld()
        {
            ThrowIfDisposed();
            uint len;
            IntPtr data = Native.alice_physics_world_snapshot(_ptr, out len);
            if (data == IntPtr.Zero || len == 0) return Array.Empty<byte>();

            byte[] result = new byte[len];
            Marshal.Copy(data, result, 0, (int)len);
            Native.alice_physics_state_free(data, len);
            return result;
        }

        /// <summary>Restore the whole world from SnapshotWorld's bytes. Returns 0 on success, else the
        /// WorldSnapshotError code (15 = SemanticsMismatch, 7 = ChecksumMismatch, ...; 255 = no data);
        /// a refused blob leaves the world unchanged.</summary>
        public uint RestoreWorld(byte[] data)
        {
            ThrowIfDisposed();
            if (data == null || data.Length == 0) return 255;

            IntPtr buf = Marshal.AllocHGlobal(data.Length);
            try
            {
                Marshal.Copy(data, 0, buf, data.Length);
                return Native.alice_physics_world_restore(_ptr, buf, (uint)data.Length);
            }
            finally
            {
                Marshal.FreeHGlobal(buf);
            }
        }

        /// <summary>SHA-256 of the world snapshot (32 bytes).</summary>
        public byte[] StateDigest()
        {
            ThrowIfDisposed();
            var out32 = new byte[32];
            Native.alice_physics_state_digest(_ptr, out32);
            return out32;
        }

        /// <summary>The world's law identifier under this build's semantics (32 bytes).</summary>
        public byte[] LawId()
        {
            ThrowIfDisposed();
            var out32 = new byte[32];
            Native.alice_physics_law_id(_ptr, out32);
            return out32;
        }

        // -- Version --

        /// <summary>Get native library version string.</summary>
        public static string Version
        {
            get
            {
                IntPtr ptr = Native.alice_physics_version();
                return Marshal.PtrToStringAnsi(ptr) ?? "unknown";
            }
        }
    }
}
