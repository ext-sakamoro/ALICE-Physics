//! The step under test: the trial's step, which has no refusals. Put in the place of `under.rs` to see the oracles
//! and their plants at work before the type is built.

#[path = "quick_step.rs"]
mod quick_step;

use super::{map, Settings, V};
use alice_physics_core::fluid::FluidConfig;
use quick_step::{eight, one, some, whole, Scene, Trial};

pub struct Under(Box<dyn Trial>);

impl Under {
    pub fn new(config: &FluidConfig, of: &Settings, x: &[V], v: &[V]) -> Result<Self, String> {
        let nodes = map();
        let scene = Scene {
            h: config.kernel_radius.to_f64(),
            mass: config.particle_mass.to_f64(),
            rho: config.rest_density.to_f64(),
            floor: of.softening * super::reference::lattice_squares(),
            viscosity: config.viscosity.to_f64(),
            tension: config.surface_tension.to_f64(),
            pull: config.gravity.y.to_f64(),
            lo: nodes.lo,
            inv: nodes.inv,
            dims: nodes.dims,
            nodes: nodes.nodes.clone(),
        };
        Ok(Self(match x.len() {
            250 => whole::made(&scene, x, v),
            60 => some::made(&scene, x, v),
            8 => eight::made(&scene, x, v),
            1 => one::made(&scene, x, v),
            n => return Err(format!("the trial has no body of {n}")),
        }))
    }
    pub fn step(&mut self) -> Result<(), String> {
        self.0.step();
        Ok(())
    }
    pub fn add_speeds(&mut self, changes: &[V]) -> Result<(), String> {
        self.0.add_speeds(changes);
        Ok(())
    }
    pub fn places(&self) -> Vec<V> {
        self.0.places()
    }
    pub fn speeds(&self) -> Vec<V> {
        self.0.speeds()
    }
    pub fn given(&self) -> V {
        self.0.given()
    }
    pub fn pairs(&self) -> [usize; 5] {
        self.0.pairs()
    }
    pub fn densities(&self) -> Vec<f64> {
        self.0.densities()
    }
}
