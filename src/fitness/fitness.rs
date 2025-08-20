use crate::nodes::{count_nodes, Node};
use crate::types::Fprec;
use std::num;

pub trait FitnessFunction: Send + Sync {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec>;
    fn n_objectives(&self) -> usize;
}

pub struct MSEFitness;
pub struct MSELengthFitness;
pub struct MSENodesFitness;
pub struct MAEFitness;
pub struct MAELengthFitness;
pub struct RSquaredFitness;
pub struct RSquaredLengthDepthFitness;
pub struct AbsCorrFitness;
pub struct AbsCorrLengthFitness;

impl FitnessFunction for MSEFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).powi(2);
        }
        total_error /= predictions.len() as Fprec;

        if Fprec::is_nan(total_error) {
            total_error = Fprec::INFINITY;
        }

        vec![total_error]
    }
    fn n_objectives(&self) -> usize {
        1
    }
}

impl FitnessFunction for MSELengthFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let mse_fitness = MSEFitness;
        let mut fitness = mse_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as Fprec);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for MSENodesFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let mse_fitness = MSEFitness;
        let mut fitness = mse_fitness.evaluate(predictions, targets, individual);
        fitness.push(count_nodes(individual) as Fprec);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}

impl FitnessFunction for MAEFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).abs();
        }
        total_error /= predictions.len() as Fprec;

        if Fprec::is_nan(total_error) {
            total_error = Fprec::INFINITY;
        }

        vec![total_error]
    }
    fn n_objectives(&self) -> usize {
        1
    }
}

impl FitnessFunction for MAELengthFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let mae_fitness = MAEFitness;
        let mut fitness = mae_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as Fprec);
        fitness
    }
    fn n_objectives(&self) -> usize {
        2
    }
}


impl FitnessFunction for RSquaredFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let target_mean = targets.iter().sum::<Fprec>() / targets.len() as Fprec;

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
            Fprec::INFINITY
        } else {
            1.0 - r_squared
        };

        vec![fitness]
    }
    fn n_objectives(&self) -> usize {
        1
    }
}

impl FitnessFunction for RSquaredLengthDepthFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let r_squared_fitness = RSquaredFitness;
        let mut fitness = r_squared_fitness.evaluate(predictions, targets, individual);
        fitness.push(individual.describe().len() as Fprec);
        fitness.push(individual.depth() as Fprec);
        fitness
    }
    fn n_objectives(&self) -> usize {
        3
    }
}

impl FitnessFunction for AbsCorrFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        if predictions.is_empty() || predictions.len() != targets.len() {
            return vec![Fprec::INFINITY];
        }

        let pred_mean = predictions.iter().sum::<Fprec>() / predictions.len() as Fprec;
        let target_mean = targets.iter().sum::<Fprec>() / targets.len() as Fprec;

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
            Fprec::INFINITY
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
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let abs_corr_fitness = AbsCorrFitness;
        let mut result = abs_corr_fitness.evaluate(predictions, targets, individual);
        result.push(individual.describe().len() as Fprec);
        result
    }

    fn n_objectives(&self) -> usize {
        2
    }
}
