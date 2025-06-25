use crate::nodes::Node;

pub trait FitnessFunction: Send + Sync {
    fn evaluate(&self, predictions: &[f64], targets: &[f64], individual: &Node) -> Vec<f64>;
}

pub struct MSEFitness;
pub struct MAEFitness;
pub struct RSquaredFitness;

impl FitnessFunction for MSEFitness {
    fn evaluate(&self, predictions: &[f64], targets: &[f64], individual: &Node) -> Vec<f64> {
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).powi(2);
        }

        if f64::is_nan(total_error) {
            total_error = f64::INFINITY;
        }

        vec![total_error, individual.describe().len() as f64]
    }
}

impl FitnessFunction for MAEFitness {
    fn evaluate(&self, predictions: &[f64], targets: &[f64], individual: &Node) -> Vec<f64> {
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).abs();
        }

        if f64::is_nan(total_error) {
            total_error = f64::INFINITY;
        }

        vec![total_error, individual.describe().len() as f64]
    }
}


impl FitnessFunction for RSquaredFitness {
    fn evaluate(&self, predictions: &[f64], targets: &[f64], individual: &Node) -> Vec<f64> {
        let target_mean = targets.iter().sum::<f64>() / targets.len() as f64;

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
            f64::INFINITY
        } else {
            1.0 - r_squared
        };

        vec![
            fitness,
            individual.describe().len() as f64,
            individual.depth() as f64,
        ]
    }
}
