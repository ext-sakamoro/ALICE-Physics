//! The step under test: the public type.

use super::{fix, floor_at, Settings, V};
use alice_physics_core::fluid::FluidConfig;
use alice_physics_core::fluid_f64::FluidF64;
use alice_physics_core::math::Fix128;

pub struct Under(FluidF64);

impl Under {
    pub fn new(config: &FluidConfig, _: &Settings, x: &[V], v: &[V]) -> Result<Self, String> {
        FluidF64::new(config, &floor_at(0.0, false), fix(0.0), x, v)
            .map(Self)
            .map_err(|e| e.to_string())
    }
    pub fn step(&mut self) -> Result<(), String> {
        self.0
            .step(Fix128::from_ratio(1, 60))
            .map_err(|e| e.to_string())
    }
    pub fn add_speeds(&mut self, changes: &[V]) -> Result<(), String> {
        self.0.add_speeds(changes).map_err(|e| e.to_string())
    }
    pub fn places(&self) -> Vec<V> {
        self.0.places().to_vec()
    }
    pub fn speeds(&self) -> Vec<V> {
        self.0.speeds().to_vec()
    }
    pub fn given(&self) -> V {
        self.0.floor_impulse()
    }
    pub fn pairs(&self) -> [usize; 5] {
        self.0.pairs()
    }
    pub fn densities(&self) -> Vec<f64> {
        self.0.densities().to_vec()
    }
}
