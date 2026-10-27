use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct EvolutionResult {
    pub(crate) best: String,
    pub(crate) fitness: Vec<f32>,
}