use crate::nodes::Node;
use crate::types::Fprec;

pub trait FitnessFunction: Send + Sync {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec>;
    fn n_objectives(&self) -> usize;
}

pub struct MSEFitness;
pub struct MSELengthFitness;
pub struct MAEFitness;
pub struct MAELengthFitness;
pub struct RSquaredFitness;
pub struct RSquaredLengthDepthFitness;

impl FitnessFunction for MSEFitness {
    fn evaluate(&self, predictions: &[Fprec], targets: &[Fprec], individual: &Node) -> Vec<Fprec> {
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).powi(2);
        }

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
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).powi(2);
        }

        if Fprec::is_nan(total_error) {
            total_error = Fprec::INFINITY;
        }

        vec![total_error, individual.describe().len() as Fprec]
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
        let mut total_error = 0.0;
        for (prediction, target) in predictions.iter().zip(targets.iter()) {
            total_error += (prediction - target).abs();
        }

        if Fprec::is_nan(total_error) {
            total_error = Fprec::INFINITY;
        }

        vec![total_error, individual.describe().len() as Fprec]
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

        vec![
            fitness,
            individual.describe().len() as Fprec,
            individual.depth() as Fprec,
        ]
    }
    fn n_objectives(&self) -> usize {
        3
    }
}