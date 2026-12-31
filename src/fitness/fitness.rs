#![cfg(not(feature = "simd"))]
use crate::nodes::{count_nodes, Node};

/// Scores an expression using one or more objectives to minimize.
pub(crate) trait FitnessFunction: Send + Sync {
    /// Returns objective values for matching prediction and target slices and the evaluated tree.
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32>;
    /// Returns the number of components produced by [`Self::evaluate`].
    fn n_objectives(&self) -> usize;
}

/// Mean squared error.
pub(crate) struct MSEFitness;
/// Mean squared error and expression length in bytes.
pub(crate) struct MSELengthFitness;
/// Mean squared error and node count.
pub(crate) struct MSENodesFitness;
/// Mean squared error and tree depth.
pub(crate) struct MSEDepthFitness;
/// Mean absolute error.
pub(crate) struct MAEFitness;
/// Mean absolute error and expression length in bytes.
pub(crate) struct MAELengthFitness;
/// Mean absolute error and node count.
pub(crate) struct MAENodesFitness;
/// Mean absolute error and tree depth.
pub(crate) struct MAEDepthFitness;
/// One minus the coefficient of determination (R²).
pub(crate) struct RSquaredFitness;
/// One minus the coefficient of determination (R²) and expression length in bytes.
pub(crate) struct RSquaredLengthFitness;
/// One minus the coefficient of determination (R²) and node count.
pub(crate) struct RSquaredNodesFitness;
/// One minus the coefficient of determination (R²) and tree depth.
pub(crate) struct RSquaredDepthFitness;
/// Three objectives in order, `1 - R²`, expression length in bytes and tree depth.
pub(crate) struct RSquaredLengthDepthFitness;
/// One minus the absolute Pearson correlation.
pub(crate) struct AbsCorrFitness;
/// One minus the absolute Pearson correlation and expression length in bytes.
pub(crate) struct AbsCorrLengthFitness;
/// One minus the absolute Pearson correlation and node count.
pub(crate) struct AbsCorrNodesFitness;
/// One minus the absolute Pearson correlation and tree depth.
pub(crate) struct AbsCorrDepthFitness;

impl FitnessFunction for MSEFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], _individual: &Node) -> Vec<f32> {
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).powi(2);
        }
        total_error /= predictions.len() as f32;

        if f32::is_nan(total_error) {
            total_error = f32::INFINITY;
        }

        vec![total_error]
    }
    fn n_objectives(&self) -> usize {
        1
    }
}

impl FitnessFunction for MSELengthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mse_fitness = MSEFitness;
        let mut fitness = mse_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for MSENodesFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mse_fitness = MSEFitness;
        let mut fitness = mse_fitness.evaluate(predictions, targets, individual);
        fitness.push(count_nodes(individual) as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for MSEDepthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mse_fitness = MSEFitness;
        let mut fitness = mse_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.depth() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for MAEFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], _individual: &Node) -> Vec<f32> {
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).abs();
        }
        total_error /= predictions.len() as f32;

        if f32::is_nan(total_error) {
            total_error = f32::INFINITY;
        }

        vec![total_error]
    }
    fn n_objectives(&self) -> usize {
        1
    }
}

impl FitnessFunction for MAELengthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mae_fitness = MAEFitness;
        let mut fitness = mae_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for MAENodesFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mae_fitness = MAEFitness;
        let mut fitness = mae_fitness.evaluate(predictions, targets, individual);
        fitness.push(count_nodes(individual) as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for MAEDepthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mae_fitness = MAEFitness;
        let mut fitness = mae_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.depth() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for RSquaredFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], _individual: &Node) -> Vec<f32> {
        let target_mean = targets.iter().sum::<f32>() / targets.len() as f32;

        let mut ss_res = 0.0;
        let mut ss_tot = 0.0;

        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            ss_res += (target - prediction).powi(2);
            ss_tot += (target - target_mean).powi(2);
        }

        let r_squared = if ss_tot == 0.0 {
            0.0
        } else {
            1.0 - (ss_res / ss_tot)
        };

        // Convertiamo R² in un valore da minimizzare
        let fitness = if r_squared.is_nan() || r_squared.is_infinite() {
            f32::INFINITY
        } else {
            1.0 - r_squared
        };

        vec![fitness]
    }
    fn n_objectives(&self) -> usize {
        1
    }
}

impl FitnessFunction for RSquaredLengthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let r_squared_fitness = RSquaredFitness;
        let mut fitness = r_squared_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for RSquaredNodesFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let r_squared_fitness = RSquaredFitness;
        let mut fitness = r_squared_fitness.evaluate(predictions, targets, individual);
        fitness.push(count_nodes(individual) as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for RSquaredDepthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let r_squared_fitness = RSquaredFitness;
        let mut fitness = r_squared_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.depth() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for RSquaredLengthDepthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let r_squared_fitness = RSquaredFitness;
        let mut fitness = r_squared_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as f32);
        fitness.push(individual.depth() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        3
    }
}

impl FitnessFunction for AbsCorrFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], _individual: &Node) -> Vec<f32> {
        if predictions.is_empty() || predictions.len() != targets.len() {
            return vec![f32::INFINITY];
        }

        let pred_mean = predictions.iter().sum::<f32>() / predictions.len() as f32;
        let target_mean = targets.iter().sum::<f32>() / targets.len() as f32;

        let mut numerator = 0.0;
        let mut pred_var = 0.0;
        let mut target_var = 0.0;

        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            let pred_diff = prediction - pred_mean;
            let target_diff = target - target_mean;
            
            numerator += pred_diff * target_diff;
            pred_var += pred_diff.powi(2);
            target_var += target_diff.powi(2);
        }

        let correlation = if pred_var == 0.0 || target_var == 0.0 {
            0.0
        } else {
            numerator / (pred_var * target_var).sqrt()
        };

        let fitness = if correlation.is_nan() || correlation.is_infinite() {
            f32::INFINITY
        } else {
            1.0 - correlation.abs()
        };

        vec![fitness]
    }

    fn n_objectives(&self) -> usize {
        1
    }
}

impl FitnessFunction for AbsCorrLengthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let abs_corr_fitness = AbsCorrFitness;
        let mut result = abs_corr_fitness.evaluate(predictions, targets, individual);
        result.push(individual.describe().len() as f32);
        result
    }

    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for AbsCorrNodesFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let abs_corr_fitness = AbsCorrFitness;
        let mut result = abs_corr_fitness.evaluate(predictions, targets, individual);
        result.push(count_nodes(individual) as f32);
        result
    }

    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for AbsCorrDepthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let abs_corr_fitness = AbsCorrFitness;
        let mut result = abs_corr_fitness.evaluate(predictions, targets, individual);
        result.push(individual.depth() as f32);
        result
    }

    fn n_objectives(&self) -> usize {
        2
    }
}