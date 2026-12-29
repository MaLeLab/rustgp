pub mod nodes;
pub mod operations;
pub mod dataset;
pub mod fitness;
mod evolution;
pub mod ui;
pub mod utils;
pub mod logger;
pub mod config;
mod result;
mod linear;
mod optimization;

use anyhow::Context;
use ndarray::Array1;
use rand::prelude::StdRng;
use rand::SeedableRng;
use crate::config::{Defaults, EvolutionParams};
use crate::evolution::evolve;
use crate::nodes::{EvalCache, EvaluationContext, Node, VectorizedEval};
use crate::nodes::core::HashMemo;
use crate::nodes::vectorized::vectorize_data;
pub use crate::result::EvolutionResult;

pub fn init_threads(cores: Option<usize>) -> Result<usize, Box<dyn std::error::Error>> {
    let available_cores = num_cpus::get();
    let cores_to_use = match cores {
        Some(requested) => requested.min(available_cores),
        None => available_cores,
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(cores_to_use)
        .build_global()
        .context("Error in thread pool configuration")?;
    Ok(cores_to_use)
}

pub fn fit(params: EvolutionParams, seed: Option<u64>, cache_size: Option<usize>) -> Result<EvolutionResult, Box<dyn std::error::Error>> {
    let seed = seed.unwrap_or_else(|| {
        let random_seed = Defaults::SEED;
        random_seed
    });

    let mut rng = StdRng::seed_from_u64(seed);
    let result = evolve(params, &mut rng, cache_size.unwrap_or(Defaults::CACHE_SIZE))?;
    Ok(result)
}

pub fn predict(tree: &Node, x: &[Vec<f32>]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let data = vectorize_data(&x)?;
    let mut out = Array1::<f32>::zeros(data.nrows());
    let mut pool = Vec::<Array1<f32>>::new();
    let mut hash_memo = HashMemo::default();
    let cache = EvalCache::new(1);
    let _ = tree.eval_batch_vectorized(data.view(), EvaluationContext::Prediction, &mut out, &mut pool, &mut hash_memo, &cache);
    Ok(out.to_vec())
}


#[cfg(test)] mod tests {
    use std::sync::Arc;

    use crate::config::{Defaults, DifferentialEvolutionConfig, EvolutionParams};
    use crate::fitness::{FitnessFunction, MSEFitness};
    use crate::operations::Variables;
    use crate::ui::EvolutionNotifier;
    use crate::{fit, predict};
    
    fn dataset(n: usize, offset: f32) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                let x0 = (i as f32 / n as f32) * 4.0 - 2.0;
                let x1 = ((i * 7 % n) as f32 / n as f32) * 2.0 - 1.0;
                vec![x0, x1, x0 * x1 + x0 + offset]
            })
            .collect()
    }
    
    fn features(data: &[Vec<f32>]) -> Vec<Vec<f32>> {
        data.iter().map(|r| r[..r.len() - 1].to_vec()).collect()
    }

    fn targets(data: &[Vec<f32>]) -> Vec<f32> {
        data.iter().map(|r| r[r.len() - 1]).collect()
    }

    fn mse(pred: &[f32], target: &[f32]) -> f32 {
        pred.iter().zip(target).map(|(p, t)| (p - t).powi(2)).sum::<f32>() / pred.len() as f32
    }

    fn params(data: Vec<Vec<f32>>, population_size: usize, generations: usize) -> EvolutionParams {
        let n_vars = data[0].len() - 1;
        EvolutionParams {
            generations,
            population_size,
            fset: None,
            fitness_function: Arc::new(MSEFitness),
            val_metrics: vec![Arc::new(MSEFitness) as Arc<dyn FitnessFunction>],
            training: data.clone(),
            validation: data,
            variables: Variables { indices: (0..n_vars).collect(), names: None },
            target_index: n_vars,
            notifier: EvolutionNotifier::new(),
            csv_logger: None,
            simplify: false,
            age_limit: Defaults::AGE,
            generation_logging_step: Defaults::GENERATION_LOGGING_STEP,
            init_min_depth: Defaults::INIT_MIN_DEPTH,
            init_max_depth: Defaults::INIT_MAX_DEPTH,
            max_depth: Defaults::MAX_DEPTH,
            depth_wise_sampling: false,
            linear_scaling: false,
            optimize_constants: false,
            optimize_probability: Defaults::OPTIMIZE_PROBABILITY,
            de_config: DifferentialEvolutionConfig {
                pop_size: Defaults::DE_POP_SIZE,
                trials: Defaults::DE_TRIALS,
                perturbation: Defaults::DE_PERTURBATION,
                f: Defaults::DE_F,
                cross_prob: Defaults::DE_CROSS_PROB,
            },
        }
    }

    fn assert_close(a: f32, b: f32) {
        let tol = 1e-3 * a.abs().max(b.abs()).max(1.0);
        assert!((a - b).abs() <= tol, "{a} vs {b}");
    }

    #[test]
    fn predict_reproduces_training_fitness() {
        let data = dataset(200, 0.0);
        let result = fit(params(data.clone(), 100, 10), Some(1), None).unwrap();

        let pred = result.predict(&features(&data)).unwrap();
        assert_eq!(pred.len(), data.len());
        assert!(pred.iter().all(|p| p.is_finite()));
        assert_close(mse(&pred, &targets(&data)), result.fitness()[0]);
        assert!(!result.expression().is_empty());
    }

    #[test]
    fn predict_with_linear_scaling_uses_coefficients() {
        let data = dataset(200, 3.0);
        let mut p = params(data.clone(), 100, 10);
        p.linear_scaling = true;
        let result = fit(p, Some(2), None).unwrap();

        let pred = predict(result.tree(), &features(&data)).unwrap();
        assert_close(mse(&pred, &targets(&data)), result.fitness()[0]);
    }

    #[test]
    fn same_seed_gives_same_model() {
        let data = dataset(150, 0.0);
        let a = fit(params(data.clone(), 80, 8), Some(42), None).unwrap();
        let b = fit(params(data, 80, 8), Some(42), None).unwrap();
        assert_eq!(a.expression(), b.expression());
        assert_eq!(a.fitness(), b.fitness());
    }

    #[test]
    fn consecutive_fits_on_different_data_do_not_share_cache() {
        // Same trees, different targets: a shared cache would return stale vectors.
        let first = dataset(150, 0.0);
        let second = dataset(150, 10.0);
        let _ = fit(params(first, 80, 5), Some(7), None).unwrap();
        let result = fit(params(second.clone(), 80, 5), Some(7), None).unwrap();

        let pred = result.predict(&features(&second)).unwrap();
        assert_close(mse(&pred, &targets(&second)), result.fitness()[0]);
    }

    #[test]
    fn empty_input_gives_empty_prediction() {
        let data = dataset(50, 0.0);
        let result = fit(params(data, 20, 2), Some(3), None).unwrap();
        assert!(result.predict(&[]).unwrap().is_empty());
    }

    #[test]
    fn invalid_parameters_are_errors_not_panics() {
        let data = dataset(50, 0.0);
        assert!(fit(params(data.clone(), 0, 5), None, None).is_err());
        assert!(fit(params(data.clone(), 20, 0), None, None).is_err());
        let mut p = params(data, 20, 5);
        p.generation_logging_step = 0;
        assert!(fit(p, None, None).is_err());
    }
}