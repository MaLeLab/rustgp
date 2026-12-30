use std::time::Duration;
use serde::Serialize;
use crate::nodes::Node;

#[derive(Serialize)]
pub struct EvolutionResult {
    pub(crate) feature_count: usize,
    pub(crate) feature_names: Option<Vec<String>>,
    pub(crate) best: String,
    pub(crate) fitness: Vec<f32>,
    #[serde(skip_serializing)]
    pub(crate) tree: Node,
    pub(crate) termination_reason: TerminationReason,
    pub(crate) generations_completed: usize,
    pub(crate) elapsed: Duration,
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
    pub fn termination_reason(&self) -> &TerminationReason {
        &self.termination_reason
    }
    pub fn generations_completed(&self) -> usize {
        self.generations_completed
    }
    pub fn elapsed(&self) -> &Duration {
        &self.elapsed
    }
    /// Feature names in prediction order, if provided during training.
    pub fn feature_names(&self) -> Option<&[String]> {
        self.feature_names.as_deref()
    }
    /// Supply only features in training order (`Config::variables` for CSV, not file order).
    pub fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        if let Some(row) = x.iter().find(|row| row.len() != self.feature_count) {
            return Err(format!("Expected {} feature columns, got {}", self.feature_count, row.len()).into());
        }
        crate::predict(&self.tree, x)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TerminationReason {
    MaxGenerations,
    MaxTime,
}