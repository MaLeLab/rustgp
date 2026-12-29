use serde::Serialize;
use crate::nodes::Node;

#[derive(Serialize)]
pub struct EvolutionResult {
    pub(crate) best: String,
    pub(crate) fitness: Vec<f32>,
    #[serde(skip_serializing)]
    pub(crate) tree: Node,
}

impl EvolutionResult {
    pub fn expression(&self) -> &str {
        &self.best
    }
    pub fn fitness(&self) -> &[f32] {
        &self.fitness
    }
    pub fn tree(&self) -> &Node {
        &self.tree
    }
    pub fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        crate::predict(&self.tree, x)
    }
}