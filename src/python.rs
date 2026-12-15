//! Python Bindings for ALICE-Physics (PyO3 + NumPy Zero-Copy)
//!
//! # Optimization Layers
//!
//! | Layer | Technique | Effect |
//! |-------|-----------|--------|
//! | L1 | GIL Release (`py.detach`) | Parallel physics stepping |
//! | L2 | Zero-Copy NumPy (`into_pyarray`) | No memcpy for bulk data |
//! | L3 | Batch API (positions/velocities) | FFI amortization |
//! | L4 | FrameInput wire form (102 bytes, `FrameInput::to_wire`) | Byte buffer |

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};

/// A step that did not run normally, as a Python `RuntimeError` whose message
/// says what was refused and whether the world was written
/// ([`crate::world_participant::StepError::wrote_world`]).
fn step_error(e: crate::world_participant::StepError) -> PyErr {
    PyRuntimeError::new_err(format!(
        "step did not run normally: {e} (world written: {})",
        e.wrote_world()
    ))
}
use pyo3::prelude::*;

use crate::binding_api;
use crate::joint::{BallJoint, FixedJoint, HingeJoint, Joint, SliderJoint, SpringJoint};
use crate::math::{Fix128, Vec3Fix};
use crate::netcode::{
    DefaultInputApplicator, DeterministicSimulation, FrameInput, NetcodeConfig, SimulationChecksum,
};
use crate::solver::{PhysicsConfig, PhysicsWorld, RigidBody};

// CPython allocates every object (and the pyclass contents inside it) on a 16-byte boundary; a pyclass
// whose contents need a larger alignment is undefined behaviour (debug builds abort with a misaligned
// pointer dereference, release builds run silently on a misaligned address). Hold such data in a Box.
const _: () = assert!(core::mem::align_of::<PyPhysicsWorld>() <= 16);
const _: () = assert!(core::mem::align_of::<PyDeterministicSimulation>() <= 16);

// ============================================================================
// PyPhysicsWorld — Core physics world
// ============================================================================

/// Deterministic 128-bit fixed-point physics world.
///
/// All operations are bit-exact across platforms (no floating-point).
#[pyclass(name = "PhysicsWorld")]
pub struct PyPhysicsWorld {
    inner: PhysicsWorld,
}

#[pymethods]
impl PyPhysicsWorld {
    /// Create a new physics world with default configuration.
    #[new]
    fn new() -> Self {
        Self {
            inner: PhysicsWorld::new(PhysicsConfig::default()),
        }
    }

    /// Add a dynamic rigid body at position (x, y, z) with given mass.
    ///
    /// Returns the body index.
    fn add_dynamic_body(&mut self, x: f64, y: f64, z: f64, mass: f64) -> usize {
        let body = RigidBody::new_dynamic(
            Vec3Fix::from_f32(x as f32, y as f32, z as f32),
            Fix128::from_f64(mass),
        );
        self.inner.add_body(body)
    }

    /// Add a static (immovable) body at position (x, y, z).
    ///
    /// Returns the body index.
    fn add_static_body(&mut self, x: f64, y: f64, z: f64) -> usize {
        let body = RigidBody::new_static(Vec3Fix::from_f32(x as f32, y as f32, z as f32));
        self.inner.add_body(body)
    }

    /// Step the simulation by dt seconds.
    ///
    /// GIL is released during the physics computation for full parallelism.
    ///
    /// Raises:
    ///     RuntimeError: the step was refused or a fault arose during it (the
    ///         message names which, and whether the world was written).
    fn step(&mut self, py: Python<'_>, dt: f64) -> PyResult<()> {
        let dt_fix = Fix128::from_f64(dt);
        py.detach(|| self.inner.step(dt_fix)).map_err(step_error)
    }

    /// Step the simulation N times with fixed dt (batch stepping).
    ///
    /// GIL released for the entire batch — ideal for training loops.
    ///
    /// Raises:
    ///     RuntimeError: as `step`, for the first step that did not run
    ///         normally; the steps after it do not run.
    fn step_n(&mut self, py: Python<'_>, dt: f64, steps: usize) -> PyResult<()> {
        let dt_fix = Fix128::from_f64(dt);
        py.detach(|| self.inner.step_n(steps, dt_fix))
            .map_err(step_error)
    }

    /// Get all body positions as a NumPy (N, 3) float64 array.
    ///
    /// Pre-allocated flat buffer with direct indexing, then zero-copy
    /// ownership transfer via `into_pyarray`.
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.bodies.len();
        let mut data = vec![0.0f64; n * 3];
        for (i, body) in self.inner.bodies.iter().enumerate() {
            let (x, y, z) = body.position.to_f32();
            let base = i * 3;
            data[base] = x as f64;
            data[base + 1] = y as f64;
            data[base + 2] = z as f64;
        }
        data.into_pyarray(py)
            .reshape([n, 3])
            .expect("buffer length is n*3")
    }

    /// Get all body velocities as a NumPy (N, 3) float64 array.
    fn velocities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.bodies.len();
        let mut data = vec![0.0f64; n * 3];
        for (i, body) in self.inner.bodies.iter().enumerate() {
            let (x, y, z) = body.velocity.to_f32();
            let base = i * 3;
            data[base] = x as f64;
            data[base + 1] = y as f64;
            data[base + 2] = z as f64;
        }
        data.into_pyarray(py)
            .reshape([n, 3])
            .expect("buffer length is n*3")
    }

    /// Get a single body's position as (x, y, z) tuple.
    fn get_position(&self, body_id: usize) -> PyResult<(f64, f64, f64)> {
        if body_id >= self.inner.bodies.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "body_id out of range",
            ));
        }
        let (x, y, z) = self.inner.bodies[body_id].position.to_f32();
        Ok((x as f64, y as f64, z as f64))
    }

    /// Set a body's velocity.
    fn set_velocity(&mut self, body_id: usize, vx: f64, vy: f64, vz: f64) -> PyResult<()> {
        if body_id >= self.inner.bodies.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "body_id out of range",
            ));
        }
        self.inner.bodies[body_id].velocity = Vec3Fix::from_f32(vx as f32, vy as f32, vz as f32);
        Ok(())
    }

    /// Set a body's orientation to the quaternion (qx, qy, qz, qw), normalised.
    /// IndexError for an unknown body, ValueError for a non-finite component or
    /// the zero quaternion.
    fn set_rotation(&mut self, body_id: usize, qx: f64, qy: f64, qz: f64, qw: f64) -> PyResult<()> {
        if body_id >= self.inner.bodies.len() {
            return Err(PyIndexError::new_err("body_id out of range"));
        }
        if crate::binding_api::set_rotation(&mut self.inner, body_id, qx, qy, qz, qw) {
            Ok(())
        } else {
            Err(PyValueError::new_err(
                "the rotation must be a finite, non-zero quaternion",
            ))
        }
    }

    /// Set a body's angular velocity (world frame, radians per second).
    /// IndexError for an unknown body, ValueError for a non-finite component.
    fn set_angular_velocity(&mut self, body_id: usize, wx: f64, wy: f64, wz: f64) -> PyResult<()> {
        if body_id >= self.inner.bodies.len() {
            return Err(PyIndexError::new_err("body_id out of range"));
        }
        if crate::binding_api::set_angular_velocity(&mut self.inner, body_id, wx, wy, wz) {
            Ok(())
        } else {
            Err(PyValueError::new_err("the angular velocity must be finite"))
        }
    }

    /// Set positions for all bodies from a NumPy (N, 3) array.
    ///
    /// GIL released during the update.
    fn set_positions_batch(&mut self, py: Python<'_>, data: PyReadonlyArray2<f64>) -> PyResult<()> {
        let array = data.as_array();
        let shape = array.shape();

        if shape.len() != 2 || shape[1] != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected (N, 3) array with columns [x, y, z]",
            ));
        }

        let n = shape[0];
        if n != self.inner.bodies.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Array size {} does not match body count {}",
                n,
                self.inner.bodies.len()
            )));
        }

        // Collect positions before GIL release
        let positions: Vec<Vec3Fix> = (0..n)
            .map(|i| {
                Vec3Fix::from_f32(
                    array[[i, 0]] as f32,
                    array[[i, 1]] as f32,
                    array[[i, 2]] as f32,
                )
            })
            .collect();

        py.detach(|| {
            for (i, pos) in positions.into_iter().enumerate() {
                self.inner.bodies[i].position = pos;
            }
        });

        Ok(())
    }

    /// Serialize the entire world state to bytes (for rollback/save).
    fn serialize_state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        let data = py.detach(|| self.inner.serialize_state());
        data.into_pyarray(py)
    }

    /// Restore world state from bytes.
    fn deserialize_state(&mut self, py: Python<'_>, data: Vec<u8>) -> bool {
        py.detach(|| self.inner.deserialize_state(&data))
    }

    /// The whole world as bytes (`PhysicsWorld::snapshot_world`): bodies, joints,
    /// constraints, static colliders, materials, under the header's semantics and
    /// law identifiers. `serialize_state` keeps body motion only.
    fn snapshot_world<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        let data = py.detach(|| self.inner.snapshot_world());
        data.into_pyarray(py)
    }

    /// Restore the whole world from `snapshot_world`'s bytes. A refused blob raises
    /// ValueError whose message starts with the `WorldSnapshotError` variant
    /// (`SemanticsMismatch: ...`) and leaves the world unchanged.
    fn restore_world(&mut self, py: Python<'_>, data: Vec<u8>) -> PyResult<()> {
        py.detach(|| self.inner.restore_world(&data))
            .map_err(|e| PyValueError::new_err(format!("{}: {e}", e.kind())))
    }

    /// SHA-256 of the world snapshot (`PhysicsWorld::state_digest`, 32 bytes).
    fn state_digest(&self, py: Python<'_>) -> Vec<u8> {
        py.detach(|| self.inner.state_digest().to_vec())
    }

    /// The world's law identifier under this build's semantics (32 bytes).
    fn law_id(&self, py: Python<'_>) -> Vec<u8> {
        py.detach(|| self.inner.law_id(&crate::PHYSICS_SEMANTICS_ID).to_vec())
    }

    /// Number of bodies in the world.
    fn body_count(&self) -> usize {
        self.inner.bodies.len()
    }

    /// Add multiple dynamic bodies from a NumPy (N, 4) array.
    ///
    /// Columns: x, y, z, mass. Returns list of body indices.
    /// GIL released during body creation and world insertion.
    fn add_bodies_batch(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<f64>,
    ) -> PyResult<Vec<usize>> {
        let array = data.as_array();
        let shape = array.shape();

        if shape.len() != 2 || shape[1] != 4 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected (N, 4) array with columns [x, y, z, mass]",
            ));
        }

        let n = shape[0];

        // Gather parameters from NumPy while GIL is held
        let params: Vec<(f32, f32, f32, f64)> = (0..n)
            .map(|i| {
                (
                    array[[i, 0]] as f32,
                    array[[i, 1]] as f32,
                    array[[i, 2]] as f32,
                    array[[i, 3]],
                )
            })
            .collect();

        // Release GIL for body creation and world insertion
        let indices = py.detach(|| {
            let mut out = Vec::with_capacity(n);
            for &(x, y, z, mass) in &params {
                let body =
                    RigidBody::new_dynamic(Vec3Fix::from_f32(x, y, z), Fix128::from_f64(mass));
                out.push(self.inner.add_body(body));
            }
            out
        });

        Ok(indices)
    }

    /// Set velocities for all bodies from a NumPy (N, 3) array.
    ///
    /// GIL released during the update.
    fn set_velocities_batch(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<f64>,
    ) -> PyResult<()> {
        let array = data.as_array();
        let shape = array.shape();

        if shape.len() != 2 || shape[1] != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected (N, 3) array with columns [vx, vy, vz]",
            ));
        }

        let n = shape[0];
        if n != self.inner.bodies.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Array size {} does not match body count {}",
                n,
                self.inner.bodies.len()
            )));
        }

        // Collect velocities before GIL release
        let velocities: Vec<Vec3Fix> = (0..n)
            .map(|i| {
                let vx = array[[i, 0]];
                let vy = array[[i, 1]];
                let vz = array[[i, 2]];
                Vec3Fix::from_f32(vx as f32, vy as f32, vz as f32)
            })
            .collect();

        py.detach(|| {
            for (i, vel) in velocities.into_iter().enumerate() {
                self.inner.bodies[i].velocity = vel;
            }
        });

        Ok(())
    }

    /// Apply impulses to specified bodies. data is (M, 4) where columns are: body_id, ix, iy, iz
    fn apply_impulses_batch(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<f64>,
    ) -> PyResult<()> {
        let array = data.as_array();
        let shape = array.shape();

        if shape.len() != 2 || shape[1] != 4 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected (M, 4) array with columns [body_id, ix, iy, iz]",
            ));
        }

        let m = shape[0];

        // Collect impulses before GIL release
        let impulses: Vec<(usize, Vec3Fix)> = (0..m)
            .map(|i| {
                let body_id = array[[i, 0]] as usize;
                let ix = array[[i, 1]];
                let iy = array[[i, 2]];
                let iz = array[[i, 3]];
                (body_id, Vec3Fix::from_f32(ix as f32, iy as f32, iz as f32))
            })
            .collect();

        // Validate body IDs
        let body_count = self.inner.bodies.len();
        for (body_id, _) in &impulses {
            if *body_id >= body_count {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "body_id {} out of range (max: {})",
                    body_id,
                    body_count - 1
                )));
            }
        }

        py.detach(|| {
            for (body_id, impulse) in impulses {
                // Apply impulse: v += impulse / mass
                let inv_mass = self.inner.bodies[body_id].inv_mass;
                if !inv_mass.is_zero() {
                    self.inner.bodies[body_id].velocity =
                        self.inner.bodies[body_id].velocity + impulse * inv_mass;
                }
            }
        });

        Ok(())
    }

    /// Get all body states as NumPy (N, 10) array: [px,py,pz, vx,vy,vz, qx,qy,qz,qw]
    fn states<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.bodies.len();
        let mut data = vec![0.0f64; n * 10];

        for (i, body) in self.inner.bodies.iter().enumerate() {
            let (px, py_val, pz) = body.position.to_f32();
            let (vx, vy, vz) = body.velocity.to_f32();
            let base = i * 10;
            data[base] = px as f64;
            data[base + 1] = py_val as f64;
            data[base + 2] = pz as f64;
            data[base + 3] = vx as f64;
            data[base + 4] = vy as f64;
            data[base + 5] = vz as f64;
            data[base + 6] = body.rotation.x.to_f32() as f64;
            data[base + 7] = body.rotation.y.to_f32() as f64;
            data[base + 8] = body.rotation.z.to_f32() as f64;
            data[base + 9] = body.rotation.w.to_f32() as f64;
        }

        data.into_pyarray(py)
            .reshape([n, 10])
            .expect("buffer length is n*10")
    }

    fn __repr__(&self) -> String {
        format!("<PhysicsWorld bodies={}>", self.inner.bodies.len())
    }

    // ------------------------------------------------------------------
    // Collision radius, shapes, static colliders, joints. A refused
    // argument raises `ValueError` (see `binding_api` for the checks), an
    // unknown body / index raises `IndexError`.
    // ------------------------------------------------------------------

    /// Set a body's collision sphere radius (finite and positive).
    fn set_collision_radius(&mut self, body_id: usize, radius: f64) -> PyResult<()> {
        self.check_body(body_id)?;
        ok_or_value(
            binding_api::set_collision_radius(&mut self.inner, body_id, radius),
            "radius must be finite and positive",
        )
    }

    /// Lock world axes of a body: `bits` 1, 2, 4 lock the x, y, z position and 8, 16, 32 the
    /// x, y, z rotation (0 unlocks). A bit above 32 raises `ValueError`.
    fn set_body_axis_lock(&mut self, body_id: usize, bits: u32) -> PyResult<()> {
        self.check_body(body_id)?;
        ok_or_value(
            binding_api::set_body_axis_lock(&mut self.inner, body_id, bits),
            "bits must be a mask of 1, 2, 4, 8, 16 and 32",
        )
    }

    /// The axis-lock bits of a body (see `set_body_axis_lock`).
    fn body_axis_lock(&self, body_id: usize) -> PyResult<u32> {
        self.check_body(body_id)?;
        binding_api::body_axis_lock(&self.inner, body_id)
            .ok_or_else(|| PyIndexError::new_err("unknown body"))
    }

    /// Register a contact material with `friction` and `restitution` (finite, not negative) and
    /// return its id; a body given the id with `set_body_material` meets others with these values
    /// instead of its own.
    fn register_material(&mut self, friction: f64, restitution: f64) -> PyResult<usize> {
        binding_api::register_material(&mut self.inner, friction, restitution).ok_or_else(|| {
            PyValueError::new_err("friction and restitution must be finite and not negative")
        })
    }

    /// Set a body's material id (0 to 65535); magnets pull only the bodies of the material they
    /// name.
    fn set_body_material(&mut self, body_id: usize, material: u32) -> PyResult<()> {
        self.check_body(body_id)?;
        ok_or_value(
            binding_api::set_body_material(&mut self.inner, body_id, material),
            "material must be 0 to 65535",
        )
    }

    /// Add a permanent magnet: an ideal dipole at `position` with `moment` (A·m²) and its own
    /// `radius`, pulling the bodies of `material`, a soft ferromagnet of effective susceptibility
    /// `chi_eff`, saturation magnetisation `saturation` (A/m) and `density` (kg/m³). Returns the
    /// force field index.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python method: position, moment, radius and the material's properties are separate arguments"
    )]
    fn add_magnet(
        &mut self,
        position: (f64, f64, f64),
        moment: (f64, f64, f64),
        radius: f64,
        material: u32,
        chi_eff: f64,
        saturation: f64,
        density: f64,
    ) -> PyResult<usize> {
        let bad = || {
            PyValueError::new_err("bad magnet: values must be finite (radius and density positive, chi_eff and saturation not negative, material 0 to 65535) and agree with any magnet naming the same material")
        };
        let p = binding_api::vec3(position.0, position.1, position.2).ok_or_else(bad)?;
        let m = binding_api::vec3(moment.0, moment.1, moment.2).ok_or_else(bad)?;
        let mat = binding_api::MagnetMaterial {
            material,
            chi_eff,
            saturation,
            density,
        };
        binding_api::add_magnet(&mut self.inner, p, m, radius, &mat).ok_or_else(bad)
    }

    /// Add a wind zone: inside the box `min` to `max` a body feels the drag of a wind along
    /// `direction` (normalised) of `base_speed` plus `gust_amplitude`·sin(2π·`gust_hz`·t) m/s,
    /// with `air_density` (kg/m³), `drag_coefficient` and reference `area` (m²). The zone is part
    /// of the world: `snapshot_world` keeps its clock, and `restore_world` needs the same zones
    /// added in the same order. Returns its index.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python method: the box, the direction and the wind's values are separate arguments"
    )]
    fn add_wind_zone(
        &mut self,
        min: (f64, f64, f64),
        max: (f64, f64, f64),
        direction: (f64, f64, f64),
        base_speed: f64,
        gust_amplitude: f64,
        gust_hz: f64,
        air_density: f64,
        drag_coefficient: f64,
        area: f64,
    ) -> PyResult<usize> {
        let bad = || {
            PyValueError::new_err("bad wind zone: values must be finite and within the fixed-point range, min not above max, direction not zero, speeds and frequency not negative, density, drag coefficient and area positive")
        };
        let args = binding_api::WindZoneArgs {
            min: binding_api::vec3(min.0, min.1, min.2).ok_or_else(bad)?,
            max: binding_api::vec3(max.0, max.1, max.2).ok_or_else(bad)?,
            direction: binding_api::vec3(direction.0, direction.1, direction.2).ok_or_else(bad)?,
            base_speed,
            gust_amplitude,
            gust_hz,
            air_density,
            drag_coefficient,
            area,
        };
        binding_api::add_wind_zone(&mut self.inner, &args).ok_or_else(bad)
    }

    /// Add a box of fluid (`min` to `max`, surface at the top): a body touching it feels the lift
    /// of the volume it displaces, from its collision radius, `density` (kg/m³) and `gravity`
    /// (m/s²), and the drag `drag_linear`·v + `drag_quadratic`·v·|v|. The zone is part of the world:
    /// `snapshot_world` keeps it, and `restore_world` needs the same zones added in the same order.
    /// Returns its index.
    fn add_buoyancy_zone(
        &mut self,
        min: (f64, f64, f64),
        max: (f64, f64, f64),
        density: f64,
        gravity: f64,
        drag_linear: f64,
        drag_quadratic: f64,
    ) -> PyResult<usize> {
        let bad = || {
            PyValueError::new_err("bad buoyancy zone: values must be finite and within the fixed-point range, min not above max, density and gravity above zero, drag not negative")
        };
        let args = binding_api::BuoyancyZoneArgs {
            min: binding_api::vec3(min.0, min.1, min.2).ok_or_else(bad)?,
            max: binding_api::vec3(max.0, max.1, max.2).ok_or_else(bad)?,
            density,
            gravity,
            drag_linear,
            drag_quadratic,
        };
        binding_api::add_buoyancy_zone(&mut self.inner, &args).ok_or_else(bad)
    }

    /// Add a rope from `start` to `end` of `segments` segments and total `mass`, falling under the
    /// world's gravity, keeping `damping` of its velocity per frame (1 keeps it all).
    /// `start_tie` and `end_tie` tie an end to a body as `(body, (x, y, z))`, the anchor in the
    /// body's frame: the rope then pulls that body and is pulled by it. The rope is part of the
    /// world: `snapshot_world` keeps it, and `restore_world` needs the same ropes added in the same
    /// order. Returns its index.
    #[pyo3(signature = (start, end, segments, mass, damping = 1.0, start_tie = None, end_tie = None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "the ends and their ties are what a rope is"
    )]
    fn add_rope(
        &mut self,
        start: (f64, f64, f64),
        end: (f64, f64, f64),
        segments: u32,
        mass: f64,
        damping: f64,
        start_tie: Option<(usize, (f64, f64, f64))>,
        end_tie: Option<(usize, (f64, f64, f64))>,
    ) -> PyResult<usize> {
        let bad = || {
            PyValueError::new_err("bad rope: values must be finite and within the fixed-point range, the ends apart, 1 to 1024 segments, mass positive, damping in 0..=1, ties on bodies that exist")
        };
        let tie = |t: Option<(usize, (f64, f64, f64))>| -> PyResult<Option<binding_api::RopeTie>> {
            match t {
                None => Ok(None),
                Some((body, l)) => Ok(Some(binding_api::RopeTie {
                    body,
                    local: binding_api::vec3(l.0, l.1, l.2).ok_or_else(bad)?,
                })),
            }
        };
        let args = binding_api::RopeArgs {
            start: binding_api::vec3(start.0, start.1, start.2).ok_or_else(bad)?,
            end: binding_api::vec3(end.0, end.1, end.2).ok_or_else(bad)?,
            segments,
            mass,
            damping,
            start_tie: tie(start_tie)?,
            end_tie: tie(end_tie)?,
        };
        binding_api::add_rope(&mut self.inner, &args).ok_or_else(bad)
    }

    /// The particles of the rope at participant `index` as a list of `(x, y, z)`.
    fn rope_positions(&self, index: usize) -> PyResult<Vec<(f64, f64, f64)>> {
        let particles = binding_api::rope_particles(&self.inner, index)
            .ok_or_else(|| PyValueError::new_err("that participant is not a rope"))?;
        Ok(particles
            .iter()
            .map(|(p, _)| (p.x.to_f64(), p.y.to_f64(), p.z.to_f64()))
            .collect())
    }

    /// Drop a body's own collision radius (it falls back to the world default).
    fn clear_collision_radius(&mut self, body_id: usize) -> PyResult<()> {
        self.check_body(body_id)?;
        binding_api::clear_collision_radius(&mut self.inner, body_id);
        Ok(())
    }

    /// Add a dynamic body with a collision shape and return its index.
    ///
    /// `kind`: 0 box (half extents a, b, c), 1 cylinder (radius a, half
    /// height b), 2 cone (radius a, half height b), 3 ellipsoid (radii a, b,
    /// c), 4 wedge (width a, height b, depth c), 5 torus (major a, minor b).
    /// Mass and inertia come from `density`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python binding mirrors the C ABI shape call: kind, three sizes, density and xyz position as flat Python arguments"
    )]
    #[pyo3(signature = (kind, a, b, c, density, x, y, z))]
    fn add_shaped_body(
        &mut self,
        kind: u32,
        a: f64,
        b: f64,
        c: f64,
        density: f64,
        x: f64,
        y: f64,
        z: f64,
    ) -> PyResult<usize> {
        let shape = some_or_value(binding_api::shape(kind, a, b, c), "invalid shape")?;
        let p = some_or_value(binding_api::vec3(x, y, z), "position must be finite")?;
        some_or_value(
            binding_api::add_shaped_body(&mut self.inner, shape, density, p),
            "density must be finite and positive and the shape must have a mass",
        )
    }

    /// Give an existing body a collision shape (its mass is unchanged).
    fn set_body_shape(
        &mut self,
        body_id: usize,
        kind: u32,
        a: f64,
        b: f64,
        c: f64,
    ) -> PyResult<()> {
        self.check_body(body_id)?;
        let shape = some_or_value(binding_api::shape(kind, a, b, c), "invalid shape")?;
        ok_or_value(
            binding_api::set_body_shape(&mut self.inner, body_id, shape),
            "invalid shape",
        )
    }

    /// Add the static plane `normal · p = offset` and return its index.
    fn add_static_plane(&mut self, nx: f64, ny: f64, nz: f64, offset: f64) -> PyResult<usize> {
        let n = some_or_value(binding_api::vec3(nx, ny, nz), "normal must be finite")?;
        some_or_value(
            binding_api::add_static_plane(&mut self.inner, n, offset),
            "normal must be non-zero and offset finite",
        )
    }

    /// Add a static height field from a NumPy (depth, width) array of heights
    /// (`x` along columns) spaced `spacing` apart from the min corner `origin`.
    fn add_static_heightfield(
        &mut self,
        heights: PyReadonlyArray2<f64>,
        spacing: f64,
        origin: (f64, f64, f64),
    ) -> PyResult<usize> {
        let a = heights.as_array();
        let (depth, width) = a.dim();
        let flat: Vec<f64> = a.iter().copied().collect();
        let o = some_or_value(
            binding_api::vec3(origin.0, origin.1, origin.2),
            "origin must be finite",
        )?;
        let (w, d) = match (u32::try_from(width), u32::try_from(depth)) {
            (Ok(w), Ok(d)) => (w, d),
            _ => return Err(PyValueError::new_err("height field too large")),
        };
        some_or_value(
            binding_api::add_static_heightfield(&mut self.inner, &flat, w, d, spacing, o),
            "height field needs at least 2 × 2 finite heights and a positive spacing",
        )
    }

    /// Add a static triangle mesh from a NumPy (N, 3) vertex array and a flat
    /// list of vertex indices (three per triangle).
    fn add_static_trimesh(
        &mut self,
        vertices: PyReadonlyArray2<f64>,
        indices: Vec<u32>,
    ) -> PyResult<usize> {
        let a = vertices.as_array();
        if a.dim().1 != 3 {
            return Err(PyValueError::new_err("vertices must have shape (N, 3)"));
        }
        let flat: Vec<f64> = a.iter().copied().collect();
        some_or_value(
            binding_api::add_static_trimesh(&mut self.inner, &flat, &indices),
            "mesh needs finite vertices and a non-empty index list of whole triangles within range",
        )
    }

    /// Remove static collider `index` (later colliders shift down by one).
    fn remove_static_collider(&mut self, index: usize) -> PyResult<()> {
        if binding_api::remove_static_collider(&mut self.inner, index) {
            Ok(())
        } else {
            Err(PyIndexError::new_err("static collider index out of range"))
        }
    }

    /// Number of static colliders.
    fn static_collider_count(&self) -> usize {
        self.inner.static_collider_count()
    }

    /// Add a ball-and-socket joint (anchors in body-local coordinates) and
    /// return its index.
    fn add_ball_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        anchor_a: Vec3Arg,
        anchor_b: Vec3Arg,
    ) -> PyResult<usize> {
        let j = Joint::Ball(BallJoint::new(body_a, body_b, v3(anchor_a)?, v3(anchor_b)?));
        self.add_joint_checked(j)
    }

    /// Add a hinge joint (anchors and axes in body-local coordinates; axes
    /// non-zero) and return its index.
    fn add_hinge_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        anchor_a: Vec3Arg,
        anchor_b: Vec3Arg,
        axis_a: Vec3Arg,
        axis_b: Vec3Arg,
    ) -> PyResult<usize> {
        let j = Joint::Hinge(HingeJoint::new(
            body_a,
            body_b,
            v3(anchor_a)?,
            v3(anchor_b)?,
            unit(axis_a)?,
            unit(axis_b)?,
        ));
        self.add_joint_checked(j)
    }

    /// Add a fixed joint; `relative_rotation` is `(x, y, z, w)` (normalised,
    /// non-zero). Returns its index.
    fn add_fixed_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        anchor_a: Vec3Arg,
        anchor_b: Vec3Arg,
        relative_rotation: (f64, f64, f64, f64),
    ) -> PyResult<usize> {
        let (x, y, z, w) = relative_rotation;
        let q = some_or_value(
            binding_api::unit_quat(x, y, z, w),
            "rotation must be finite and non-zero",
        )?;
        let j = Joint::Fixed(FixedJoint::new(
            body_a,
            body_b,
            v3(anchor_a)?,
            v3(anchor_b)?,
            q,
        ));
        self.add_joint_checked(j)
    }

    /// Add a slider joint along `axis` (body A local, non-zero) and return its
    /// index.
    fn add_slider_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        axis: Vec3Arg,
        anchor_a: Vec3Arg,
        anchor_b: Vec3Arg,
    ) -> PyResult<usize> {
        let j = Joint::Slider(SliderJoint::new(
            body_a,
            body_b,
            unit(axis)?,
            v3(anchor_a)?,
            v3(anchor_b)?,
        ));
        self.add_joint_checked(j)
    }

    /// Add a spring (rest length and damping not negative, stiffness
    /// positive) and return its index.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python spring binding takes both bodies, both anchors, rest length, stiffness and damping as flat Python arguments"
    )]
    fn add_spring_joint(
        &mut self,
        body_a: usize,
        body_b: usize,
        anchor_a: Vec3Arg,
        anchor_b: Vec3Arg,
        rest_length: f64,
        stiffness: f64,
        damping: f64,
    ) -> PyResult<usize> {
        let rest = some_or_value(
            binding_api::non_negative(rest_length),
            "rest_length must be finite and not negative",
        )?;
        let k = some_or_value(
            binding_api::positive(stiffness),
            "stiffness must be finite and positive",
        )?;
        let c = some_or_value(
            binding_api::non_negative(damping),
            "damping must be finite and not negative",
        )?;
        let j = Joint::Spring(SpringJoint::new(
            body_a,
            body_b,
            v3(anchor_a)?,
            v3(anchor_b)?,
            rest,
            k,
            c,
        ));
        self.add_joint_checked(j)
    }

    /// Remove joint `index` (the last joint moves into `index`).
    fn remove_joint(&mut self, index: usize) -> PyResult<()> {
        if binding_api::remove_joint(&mut self.inner, index) {
            Ok(())
        } else {
            Err(PyIndexError::new_err("joint index out of range"))
        }
    }

    /// Number of joints.
    fn joint_count(&self) -> usize {
        self.inner.joint_count()
    }

    // ------------------------------------------------------------------
    // World queries against the collided geometry (bodies, their shapes,
    // static colliders, SDF colliders) and body observation. A hit is
    // `(t, (px, py, pz), (nx, ny, nz), kind, index, body)` with kind
    // "body" / "static" / "sdf" and body `None` for a hit on no body, every
    // value the Rust result through `Fix128::to_f64`; no hit (also a zero
    // direction, `max_t <= 0` or a negative radius, as the Rust API) is
    // `None`. A non-finite value raises `ValueError`, an `exclude_body`
    // that is not a body raises `IndexError`, and a query the world refuses
    // for a walled SDF collider raises `WalledFieldRefused` (a subclass of
    // `PhysicsQueryError`, itself a `ValueError`) with the refusal's text and
    // its fields as attributes.
    // ------------------------------------------------------------------

    /// The nearest hit of a ray with the world's geometry.
    #[pyo3(signature = (origin, direction, max_t, exclude_body=None))]
    fn cast_ray(
        &self,
        origin: Vec3Arg,
        direction: Vec3Arg,
        max_t: f64,
        exclude_body: Option<usize>,
    ) -> PyResult<Option<PyQueryHit>> {
        let f = self.query_filter(exclude_body)?;
        let m = some_or_value(binding_api::finite(max_t), "max_t must be finite")?;
        let hit = binding_api::cast_ray(&self.inner, v3(origin)?, v3(direction)?, m, &f)
            .map_err(|e| walled_error(&self.inner, &e, 0.0))?;
        Ok(hit.map(py_hit))
    }

    /// The nearest collider a sphere of `radius` touches when its centre
    /// moves from `center` along `direction` for at most `max_t`.
    #[pyo3(signature = (center, radius, direction, max_t, exclude_body=None))]
    fn cast_sphere(
        &self,
        center: Vec3Arg,
        radius: f64,
        direction: Vec3Arg,
        max_t: f64,
        exclude_body: Option<usize>,
    ) -> PyResult<Option<PyQueryHit>> {
        let f = self.query_filter(exclude_body)?;
        let r = some_or_value(binding_api::finite(radius), "radius must be finite")?;
        let m = some_or_value(binding_api::finite(max_t), "max_t must be finite")?;
        let hit = binding_api::cast_sphere(&self.inner, v3(center)?, r, v3(direction)?, m, &f)
            .map_err(|e| walled_error(&self.inner, &e, radius))?;
        Ok(hit.map(py_hit))
    }

    /// The nearest collider a capsule (segment `a`-`b` grown by `radius`)
    /// touches when it moves along `direction` for at most `max_t`.
    #[pyo3(signature = (a, b, radius, direction, max_t, exclude_body=None))]
    fn cast_capsule(
        &self,
        a: Vec3Arg,
        b: Vec3Arg,
        radius: f64,
        direction: Vec3Arg,
        max_t: f64,
        exclude_body: Option<usize>,
    ) -> PyResult<Option<PyQueryHit>> {
        let f = self.query_filter(exclude_body)?;
        let r = some_or_value(binding_api::finite(radius), "radius must be finite")?;
        let m = some_or_value(binding_api::finite(max_t), "max_t must be finite")?;
        let hit = binding_api::cast_capsule(&self.inner, v3(a)?, v3(b)?, r, v3(direction)?, m, &f)
            .map_err(|e| walled_error(&self.inner, &e, radius))?;
        Ok(hit.map(py_hit))
    }

    /// Every collider a sphere of `radius` about `center` overlaps, as
    /// `(kind, index)` pairs sorted by kind then index.
    #[pyo3(signature = (center, radius, exclude_body=None))]
    fn overlap_sphere(
        &self,
        center: Vec3Arg,
        radius: f64,
        exclude_body: Option<usize>,
    ) -> PyResult<Vec<(&'static str, usize)>> {
        let f = self.query_filter(exclude_body)?;
        let r = some_or_value(binding_api::finite(radius), "radius must be finite")?;
        Ok(binding_api::overlap_sphere(&self.inner, v3(center)?, r, &f)
            .map_err(|e| walled_error(&self.inner, &e, radius))?
            .into_iter()
            .map(|(kind, index)| (target_name(kind), index))
            .collect())
    }

    /// Observe one body: `(position, velocity, rotation (x, y, z, w),
    /// angular_velocity, sleeping, in_contact)`. An unknown body raises
    /// `IndexError`.
    fn observe_body(&self, body_id: usize) -> PyResult<PyObservation> {
        let o = binding_api::observe_body(&self.inner, body_id)
            .ok_or_else(|| PyIndexError::new_err("body_id out of range"))?;
        let t = |[x, y, z]: [f64; 3]| (x, y, z);
        let [qx, qy, qz, qw] = o.rotation;
        Ok((
            t(o.position),
            t(o.velocity),
            (qx, qy, qz, qw),
            t(o.angular_velocity),
            o.sleeping,
            o.in_contact,
        ))
    }
}

/// A Python `(x, y, z)` tuple argument.
type Vec3Arg = (f64, f64, f64);

fn v3(v: Vec3Arg) -> PyResult<Vec3Fix> {
    some_or_value(binding_api::vec3(v.0, v.1, v.2), "vector must be finite")
}

fn unit(v: Vec3Arg) -> PyResult<Vec3Fix> {
    some_or_value(v3(v)?.try_normalize(), "axis must be non-zero")
}

/// A query hit returned to Python (see `PyPhysicsWorld::cast_ray`).
type PyQueryHit = (f64, Vec3Arg, Vec3Arg, &'static str, usize, Option<usize>);

/// A body observation returned to Python (see `PyPhysicsWorld::observe_body`).
type PyObservation = (Vec3Arg, Vec3Arg, (f64, f64, f64, f64), Vec3Arg, bool, bool);

fn target_name(kind: u32) -> &'static str {
    match kind {
        binding_api::TARGET_BODY => "body",
        binding_api::TARGET_STATIC => "static",
        _ => "sdf",
    }
}

fn py_hit(h: binding_api::QueryHit) -> PyQueryHit {
    let t = |[x, y, z]: [f64; 3]| (x, y, z);
    (
        h.t,
        t(h.point),
        t(h.normal),
        target_name(h.target.0),
        h.target.1,
        h.body,
    )
}

pyo3::create_exception!(
    alice_physics,
    PhysicsQueryError,
    PyValueError,
    "A world query was refused (a `ValueError`)."
);
pyo3::create_exception!(
    alice_physics,
    WalledFieldRefused,
    PhysicsQueryError,
    "A world query was refused for an SDF collider with walls. Attributes: \
     `kind` (\"walled\": a shape query, any radius; \"no_clearance\": a ray \
     and a field with no positive clearance; \"reach_over_clearance\": a reach \
     over a positive clearance; \"step_limit\": a march read a step limit that \
     is not positive), `collider`, `body` (`None` for a \
     static collider), `required` (the query's reach), `available` (the \
     clearance in world units) and `radius` (0 for a ray)."
);

/// A query refused for a walled SDF collider, as [`WalledFieldRefused`]
/// with the refusal's text and its fields as attributes. `radius` is the
/// query's radius (0 for a ray).
fn walled_error(
    w: &PhysicsWorld,
    e: &crate::world_shape_query::WalledQueryRefusal,
    radius: f64,
) -> PyErr {
    let d = binding_api::refusal_detail(w, e, radius);
    let err = WalledFieldRefused::new_err(e.to_string());
    let kind = match d.kind {
        binding_api::RefusalKind::Walled => "walled",
        binding_api::RefusalKind::ReachOverClearance => "reach_over_clearance",
        binding_api::RefusalKind::StepLimit => "step_limit",
        binding_api::RefusalKind::NoClearance => "no_clearance",
        binding_api::RefusalKind::TokenMismatch => "token_mismatch",
    };
    let set = Python::attach(|py| -> PyResult<()> {
        let v = err.value(py);
        v.setattr("kind", kind)?;
        v.setattr("collider", d.collider)?;
        v.setattr("body", d.body)?;
        v.setattr("required", d.required)?;
        v.setattr("available", d.available)?;
        v.setattr("radius", d.radius)
    });
    match set {
        Ok(()) => err,
        Err(attr) => attr,
    }
}

fn some_or_value<T>(v: Option<T>, msg: &str) -> PyResult<T> {
    v.ok_or_else(|| PyValueError::new_err(msg.to_string()))
}

fn ok_or_value(ok: bool, msg: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(msg.to_string()))
    }
}

impl PyPhysicsWorld {
    fn check_body(&self, body_id: usize) -> PyResult<()> {
        if body_id < self.inner.bodies.len() {
            Ok(())
        } else {
            Err(PyIndexError::new_err("body_id out of range"))
        }
    }

    /// The query filter, refusing an `exclude_body` that is not a body.
    fn query_filter(
        &self,
        exclude_body: Option<usize>,
    ) -> PyResult<crate::shape_raycast::RayFilter> {
        if let Some(b) = exclude_body {
            self.check_body(b)?;
        }
        some_or_value(
            binding_api::query_filter(&self.inner, exclude_body),
            "exclude_body out of range",
        )
    }

    /// Add a joint, telling an unknown body (`IndexError`) from a joint
    /// between a body and itself (`ValueError`).
    fn add_joint_checked(&mut self, joint: Joint) -> PyResult<usize> {
        let (a, b) = joint.bodies();
        self.check_body(a)?;
        self.check_body(b)?;
        some_or_value(
            binding_api::add_joint(&mut self.inner, joint),
            "a joint needs two different bodies",
        )
    }
}

// ============================================================================
// PyDeterministicSimulation — Netcode wrapper
// ============================================================================

/// Deterministic simulation for multiplayer netcode.
///
/// Wraps PhysicsWorld with frame-based stepping, checksum verification,
/// and snapshot save/restore for rollback.
///
/// Only sync player inputs (102 bytes/player/frame) instead of
/// full state (~160 bytes/body/frame) for 97.5% bandwidth savings.
#[pyclass(name = "DeterministicSimulation")]
pub struct PyDeterministicSimulation {
    inner: DeterministicSimulation,
}

#[pymethods]
impl PyDeterministicSimulation {
    /// Create a new deterministic simulation.
    ///
    /// Args:
    ///     player_count: Number of players (default: 2)
    ///     fps: Simulation tick rate (default: 60)
    ///     max_snapshots: Rollback buffer size (default: 10)
    #[new]
    #[pyo3(signature = (player_count=2, fps=60, max_snapshots=10))]
    fn new(player_count: u8, fps: i64, max_snapshots: usize) -> Self {
        let config = NetcodeConfig {
            physics: PhysicsConfig::default(),
            fixed_dt: Fix128::from_ratio(1, fps),
            max_snapshots,
            checksum_history_len: (fps as usize) * 2,
            player_count,
        };
        Self {
            inner: DeterministicSimulation::new(config),
        }
    }

    /// Add a dynamic body. Returns body index.
    fn add_body(&mut self, x: f64, y: f64, z: f64, mass: f64) -> usize {
        let body = RigidBody::new_dynamic(
            Vec3Fix::from_f32(x as f32, y as f32, z as f32),
            Fix128::from_f64(mass),
        );
        self.inner.add_body(body)
    }

    /// Assign a player to control a body.
    fn assign_player(&mut self, player_id: u8, body_index: usize) {
        self.inner.assign_player_body(player_id, body_index);
    }

    /// Advance one frame with player inputs.
    ///
    /// Args:
    ///     inputs: List of (player_id, move_x, move_y, move_z, actions) tuples
    ///
    /// Returns:
    ///     Checksum (u64) for desync detection
    ///
    /// Raises:
    ///     RuntimeError: as `PhysicsWorld.step`; the frame does not advance.
    fn advance_frame(
        &mut self,
        py: Python<'_>,
        inputs: Vec<(u8, f64, f64, f64, u32)>,
    ) -> PyResult<u64> {
        let frame_inputs: Vec<FrameInput> = inputs
            .iter()
            .map(|&(pid, mx, my, mz, act)| {
                FrameInput::new(pid)
                    .with_movement(Vec3Fix::from_f32(mx as f32, my as f32, mz as f32))
                    .with_actions(act)
            })
            .collect();

        let checksum = py
            .detach(|| {
                self.inner.advance_frame_with_applicator(
                    &frame_inputs,
                    &DefaultInputApplicator::default(),
                )
            })
            .map_err(step_error)?;
        Ok(checksum.0)
    }

    /// Save a snapshot for rollback. Returns the frame number.
    fn save_snapshot(&mut self) -> u64 {
        let snap = self.inner.save_snapshot();
        snap.frame
    }

    /// Load a snapshot (rollback to given frame). Returns success.
    fn load_snapshot(&mut self, frame: u64) -> bool {
        self.inner.load_snapshot(frame)
    }

    /// Verify a remote checksum. Returns None (frame not found), True (match), False (desync).
    fn verify_checksum(&self, frame: u64, remote_checksum: u64) -> Option<bool> {
        self.inner
            .verify_checksum(frame, SimulationChecksum(remote_checksum))
    }

    /// Get current frame number.
    fn frame(&self) -> u64 {
        self.inner.frame()
    }

    /// Get current checksum.
    fn checksum(&self) -> u64 {
        self.inner.checksum().0
    }

    /// Get all body positions as NumPy (N, 3) float64 array.
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.world.bodies.len();
        let mut data = vec![0.0f64; n * 3];
        for (i, body) in self.inner.world.bodies.iter().enumerate() {
            let (x, y, z) = body.position.to_f32();
            let base = i * 3;
            data[base] = x as f64;
            data[base + 1] = y as f64;
            data[base + 2] = z as f64;
        }
        data.into_pyarray(py)
            .reshape([n, 3])
            .expect("buffer length is n*3")
    }

    fn __repr__(&self) -> String {
        format!(
            "<DeterministicSimulation frame={} bodies={}>",
            self.inner.frame(),
            self.inner.world.bodies.len(),
        )
    }
}

// ============================================================================
// Utility functions
// ============================================================================

/// Compute simulation checksum from serialized state bytes.
///
/// Useful for verifying state consistency without a full PhysicsWorld.
#[pyfunction]
fn compute_checksum(py: Python<'_>, state_bytes: Vec<u8>) -> u64 {
    py.detach(|| {
        let config = PhysicsConfig::default();
        let mut world = PhysicsWorld::new(config);
        if world.deserialize_state(&state_bytes) {
            SimulationChecksum::from_world(&world).0
        } else {
            0
        }
    })
}

/// Encode a FrameInput to its wire form (`FrameInput::to_wire`, 102 bytes).
///
/// Args:
///     player_id, move_x, move_y, move_z, actions, aim_x, aim_y, aim_z
///
/// Returns:
///     bytes (102 bytes)
#[pyfunction]
#[pyo3(signature = (player_id, move_x=0.0, move_y=0.0, move_z=0.0, actions=0, aim_x=0.0, aim_y=0.0, aim_z=0.0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keyword API takes player id, movement xyz, action bits and aim xyz as flat arguments with defaults"
)]
fn encode_frame_input(
    player_id: u8,
    move_x: f64,
    move_y: f64,
    move_z: f64,
    actions: u32,
    aim_x: f64,
    aim_y: f64,
    aim_z: f64,
) -> Vec<u8> {
    let input = FrameInput::new(player_id)
        .with_movement(Vec3Fix::from_f32(
            move_x as f32,
            move_y as f32,
            move_z as f32,
        ))
        .with_actions(actions)
        .with_aim(Vec3Fix::from_f32(aim_x as f32, aim_y as f32, aim_z as f32));
    input.to_wire().to_vec()
}

/// Decode a FrameInput from its wire form (`FrameInput::from_wire`).
///
/// Raises ValueError for the 20-byte form of releases before 4.0.0, another
/// length or another wire version.
///
/// Returns: (player_id, move_x, move_y, move_z, actions, aim_x, aim_y, aim_z)
#[pyfunction]
#[allow(
    clippy::type_complexity,
    reason = "returns the decoded FrameInput as a flat Python tuple of eight fields, which PyO3 converts to a native tuple"
)]
fn decode_frame_input(data: Vec<u8>) -> PyResult<(u8, f64, f64, f64, u32, f64, f64, f64)> {
    let input = FrameInput::from_wire(&data)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let (mx, my, mz) = input.movement.to_f32();
    let (ax, ay, az) = input.aim_direction.to_f32();
    Ok((
        input.player_id,
        mx as f64,
        my as f64,
        mz as f64,
        input.actions,
        ax as f64,
        ay as f64,
        az as f64,
    ))
}

/// Module version.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

// ============================================================================
// Module registration
// ============================================================================

#[pymodule]
fn alice_physics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPhysicsWorld>()?;
    m.add_class::<PyDeterministicSimulation>()?;
    m.add_function(wrap_pyfunction!(compute_checksum, m)?)?;
    m.add_function(wrap_pyfunction!(encode_frame_input, m)?)?;
    m.add_function(wrap_pyfunction!(decode_frame_input, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    let py = m.py();
    m.add("PhysicsQueryError", py.get_type::<PhysicsQueryError>())?;
    m.add("WalledFieldRefused", py.get_type::<WalledFieldRefused>())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frame_input_encode_decode() {
        let input = FrameInput::new(0)
            .with_movement(Vec3Fix::from_int(1, 0, -1))
            .with_actions(0x3);
        let bytes = input.to_wire();
        let decoded = FrameInput::from_wire(&bytes).unwrap();
        assert_eq!(decoded.player_id, 0);
        assert_eq!(decoded.actions, 0x3);
    }
}
