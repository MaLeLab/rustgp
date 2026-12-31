#![cfg(feature = "simd")]
use crate::nodes::{count_nodes, Node};
use wide::f32x8;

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
        let len = predictions.len() as f32;
        let mut total_error_simd1 = f32x8::ZERO;
        let mut total_error_simd2 = f32x8::ZERO;
        let predictions = predictions.chunks_exact(8*2);
        let targets = targets.chunks_exact(8*2);
        let p_rem = predictions.remainder();
        let t_rem = targets.remainder();

        for (predictions, targets) in predictions.zip(targets) {
            let (p1,p2) = predictions.split_at(8);
            let (t1,t2) = targets.split_at(8);
            let p1 = f32x8::from(p1);
            let p2 = f32x8::from(p2);
            let t1 = f32x8::from(t1);
            let t2 = f32x8::from(t2);
            let d1 = p1 - t1;
            let d2 = p2-t2;
            total_error_simd1 += d1 * d1;
            total_error_simd2 += d2 * d2;
        }
        let mut total_error = total_error_simd1.reduce_add();
        total_error += total_error_simd2.reduce_add();
        for (prediction, target) in p_rem.iter().zip(t_rem.iter()) {
            total_error += (prediction - target).powi(2);
        }
        total_error /= len;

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
        let mse_fitness = crate::fitness::MSEFitness;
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
        let len = predictions.len() as f32;
        let mut total_error_simd1 = f32x8::ZERO;
        let mut total_error_simd2 = f32x8::ZERO;
        let predictions = predictions.chunks_exact(8*2);
        let targets = targets.chunks_exact(8*2);
        let p_rem = predictions.remainder();
        let t_rem = targets.remainder();

        for (predictions, targets) in predictions.zip(targets) {
            let (p1,p2) = predictions.split_at(8);
            let (t1,t2) = targets.split_at(8);
            let p1 = f32x8::from(p1);
            let p2 = f32x8::from(p2);
            let t1 = f32x8::from(t1);
            let t2 = f32x8::from(t2);
            let d1 = p1 - t1;
            let d2 = p2-t2;
            total_error_simd1 += d1.abs();
            total_error_simd2 += d2.abs();
        }
        let mut total_error = total_error_simd1.reduce_add();
        total_error += total_error_simd2.reduce_add();
        for (prediction, target) in p_rem.iter().zip(t_rem.iter()) {
            total_error += (prediction - target).abs();
        }
        total_error /= len;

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

impl crate::fitness::FitnessFunction for MAENodesFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mae_fitness = crate::fitness::MAEFitness;
        let mut fitness = mae_fitness.evaluate(predictions, targets, individual);
        fitness.push(count_nodes(individual) as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl crate::fitness::FitnessFunction for MAEDepthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let mae_fitness = crate::fitness::MAEFitness;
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
        let mut target_mean_tmp_1 = f32x8::ZERO;
        let mut target_mean_tmp_2 = f32x8::ZERO;
        let t_chunk = targets.chunks_exact(8*2);
        let t_rem = t_chunk.remainder();
        for chunk in t_chunk {
            let (a, b) = chunk.split_at(8);
            let t1 = f32x8::from(a);
            let t2 = f32x8::from(b);
            target_mean_tmp_1 += t1;
            target_mean_tmp_2 += t2;
        }
        let mut target_mean = target_mean_tmp_1.reduce_add();
        target_mean += target_mean_tmp_2.reduce_add();
        for target in t_rem {
            target_mean += target;
        }
        target_mean /= targets.len() as f32;
        let target_mean_simd = f32x8::splat(target_mean);
        let mut ss_res_1 = f32x8::ZERO;
        let mut ss_tot_1 = f32x8::ZERO;
        let mut ss_res_2 = f32x8::ZERO;
        let mut ss_tot_2 = f32x8::ZERO;

        let p_chunk = predictions.chunks_exact(8*2);
        let t_chunk = targets.chunks_exact(8*2);
        let p_rem = p_chunk.remainder();
        let t_rem = t_chunk.remainder();

        for (prediction, target) in p_chunk.zip(t_chunk) {
            let (p1, p2) = prediction.split_at(8);
            let (t1, t2) = target.split_at(8);
            let p1 = f32x8::from(p1);
            let p2 = f32x8::from(p2);
            let t1 = f32x8::from(t1);
            let t2 = f32x8::from(t2);
            let res1 = t1 - p1;
            let res2 = t2 - p2;
            ss_res_1 += res1 * res1;
            ss_res_2 += res2 * res2;
            let tot1 = t1 - target_mean_simd;
            let tot2 = t2 - target_mean_simd;
            ss_tot_1 += tot1 * tot1;
            ss_tot_2 += tot2 * tot2;
        }
        let mut ss_res = ss_res_1.reduce_add();
        ss_res += ss_res_2.reduce_add();
        let mut ss_tot = ss_tot_1.reduce_add();
        ss_tot += ss_tot_2.reduce_add();

        for (prediction, target) in p_rem.iter().zip(t_rem.iter()) {
            ss_res += (target - prediction).powi(2);
            ss_tot += (target - target_mean).powi(2);
        }

        let r_squared = if ss_tot == 0.0 {
            0.0
        } else {
            1.0 - (ss_res / ss_tot)
        };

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

impl FitnessFunction for crate::fitness::RSquaredLengthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let r_squared_fitness = crate::fitness::RSquaredFitness;
        let mut fitness = r_squared_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as f32);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for crate::fitness::RSquaredNodesFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let r_squared_fitness = crate::fitness::RSquaredFitness;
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
        let r_squared_fitness = crate::fitness::RSquaredFitness;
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

        let mut pred_mean_tmp_1 = f32x8::ZERO;
        let mut pred_mean_tmp_2 = f32x8::ZERO;
        let p_chunk = predictions.chunks_exact(8*2);
        let p_rem = p_chunk.remainder();
        for chunk in p_chunk {
            let (a, b) = chunk.split_at(8);
            let p1 = f32x8::from(a);
            let p2 = f32x8::from(b);
            pred_mean_tmp_1 += p1;
            pred_mean_tmp_2 += p2;
        }
        let mut pred_mean = pred_mean_tmp_1.reduce_add();
        pred_mean += pred_mean_tmp_2.reduce_add();
        for target in p_rem {
            pred_mean += target;
        }
        pred_mean /= predictions.len() as f32;
        let predictions_mean_simd = f32x8::splat(pred_mean);
        let mut target_mean_tmp_1 = f32x8::ZERO;
        let mut target_mean_tmp_2 = f32x8::ZERO;
        let t_chunk = targets.chunks_exact(8*2);
        let t_rem = t_chunk.remainder();
        for chunk in t_chunk {
            let (a, b) = chunk.split_at(8);
            let t1 = f32x8::from(a);
            let t2 = f32x8::from(b);
            target_mean_tmp_1 += t1;
            target_mean_tmp_2 += t2;
        }
        let mut target_mean = target_mean_tmp_1.reduce_add();
        target_mean += target_mean_tmp_2.reduce_add();
        for target in t_rem {
            target_mean += target;
        }
        target_mean /= targets.len() as f32;
        let target_mean_simd = f32x8::splat(target_mean);
        let predictions = predictions.chunks_exact(8*2);
        let targets = targets.chunks_exact(8*2);
        let p_rem = predictions.remainder();
        let t_rem = targets.remainder();

        let mut numerator_simd1 = f32x8::ZERO;
        let mut numerator_simd2 = f32x8::ZERO;
        let mut pred_var_simd1 = f32x8::ZERO;
        let mut pred_var_simd2 = f32x8::ZERO;
        let mut target_var_simd1 = f32x8::ZERO;
        let mut target_var_simd2 = f32x8::ZERO;

        for (prediction, target) in predictions.zip(targets) {
            let (p1,p2) = prediction.split_at(8);
            let (t1,t2) = target.split_at(8);
            let p1 = f32x8::from(p1);
            let p2 = f32x8::from(p2);
            let t1 = f32x8::from(t1);
            let t2 = f32x8::from(t2);
            let pred_diff1 = p1 - predictions_mean_simd;
            let pred_diff2 = p2 - predictions_mean_simd;
            let target_diff1 = t1 - target_mean_simd;
            let target_diff2 = t2 - target_mean_simd;

            numerator_simd1 += pred_diff1 * target_diff1;
            numerator_simd2 += pred_diff2 * target_diff2;
            pred_var_simd1 += pred_diff1 * pred_diff1;
            pred_var_simd2 += pred_diff2 * pred_diff2;
            target_var_simd1 += target_diff1 * target_diff1;
            target_var_simd2 += target_diff2 * target_diff2;
        }

        let mut numerator = numerator_simd1.reduce_add() + numerator_simd2.reduce_add();
        let mut pred_var = pred_var_simd1.reduce_add() + pred_var_simd2.reduce_add();
        let mut target_var = target_var_simd1.reduce_add() + target_var_simd2.reduce_add();

        for (prediction, target) in p_rem.iter().zip(t_rem.iter()) {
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

impl crate::fitness::FitnessFunction for crate::fitness::AbsCorrNodesFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let abs_corr_fitness = crate::fitness::AbsCorrFitness;
        let mut result = abs_corr_fitness.evaluate(predictions, targets, individual);
        result.push(count_nodes(individual) as f32);
        result
    }

    fn n_objectives(&self) -> usize {
        2
    }
}

impl crate::fitness::FitnessFunction for crate::fitness::AbsCorrDepthFitness {
    fn evaluate(&self, predictions: &[f32], targets: &[f32], individual: &Node) -> Vec<f32> {
        let abs_corr_fitness = crate::fitness::AbsCorrFitness;
        let mut result = abs_corr_fitness.evaluate(predictions, targets, individual);
        result.push(individual.depth() as f32);
        result
    }

    fn n_objectives(&self) -> usize {
        2
    }
}