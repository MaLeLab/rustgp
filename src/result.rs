use std::time::Duration;
use serde::Serialize;
use crate::nodes::Node;

/// Model selected from the final population and statistics for the run.
///
/// Use [`Self::predict`] to evaluate new observations. Serialization includes
/// the simplified expression and run statistics but skips the executable tree.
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
    /// Returns a simplified expression for display, including any fitted linear scaling.
    pub fn expression(&self) -> &str {
        &self.best
    }
    /// Returns the training objectives in the order produced by the fitness function.
    ///
    /// For the default `mse_nodes` objective these are mean squared error and
    /// the number of nodes in the evolved tree, before final simplification.
    pub fn fitness(&self) -> &[f32] {
        &self.fitness
    }

    /// Borrows the prediction tree with any fitted scaling applied, before display simplification.
    pub(crate) fn tree(&self) -> &Node {
        &self.tree
    }
    /// Returns the stopping condition that ended evolution.
    pub fn termination_reason(&self) -> &TerminationReason {
        &self.termination_reason
    }
    /// Counts completed generations, excluding initialization. A timeout can leave this at zero.
    pub fn generations_completed(&self) -> usize {
        self.generations_completed
    }
    /// Returns the wall time from population initialization through final model preparation.
    pub fn elapsed(&self) -> &Duration {
        &self.elapsed
    }
    /// Feature names in prediction order, if provided during training.
    pub fn feature_names(&self) -> Option<&[String]> {
        self.feature_names.as_deref()
    }
    /// Returns one prediction per row, in input order. An empty batch yields an empty vector.
    ///
    /// Supply only the features, in training order. For a model trained with
    /// [`crate::fit`], this is the order of [`crate::Config::variables`].
    /// For example, with `variables = [2, 0]`, supply column 2 first and column 0
    /// second. Use [`Self::feature_names`] to inspect labels when available.
    ///
    /// # Errors
    ///
    /// Returns an error if any row has a different feature count from the training data.
    pub fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        if let Some(row) = x.iter().find(|row| row.len() != self.feature_count) {
            return Err(format!("Expected {} feature columns, got {}", self.feature_count, row.len()).into());
        }
        crate::predict(self.tree(), x)
    }
}

/// Stopping condition recorded by [`EvolutionResult::termination_reason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TerminationReason {
    /// The run completed all requested generations.
    MaxGenerations,
    /// The time budget was exhausted before the next generation could start.
    MaxTime,
}