//! # rustgp
//!
//! Fast tree-based genetic programming for symbolic regression.
//!
//! RustGP evolves expression trees from numerical features and a target.
//! Use [`fit_data`] for rows already in memory or [`fit`] for a delimited file.
//! Both return an [`EvolutionResult`] with the fitted tree and its training
//! objectives. The default objectives are mean squared error and node count.
//!
//! # Fit a model and predict
//!
//! Each inner vector is one observation. Keep the same feature order when
//! predicting and omit the target column.
//!
//! ```
//! use rustgp::{config::Config, fit_data, ui::EvolutionNotifier};
//!
//! let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
//! let y = [1.0, 3.0, 5.0, 7.0];
//! let config = Config {
//!     pop: Some(32),
//!     generations: Some(5),
//!     cores: Some(1),
//!     fset: Some(vec!["add".into(), "mul".into()]),
//!     ..Config::default()
//! };
//!
//! let model = fit_data(&x, &y, None, None, &config, EvolutionNotifier::new())?;
//! let predictions = model.predict(&[vec![4.0], vec![5.0]])?;
//! assert_eq!(predictions.len(), 2);
//! println!("{} -> {:?}", model.expression(), predictions);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Validation
//!
//! With [`fit_data`], pass separate validation rows and targets in `eval`.
//! With [`fit`], set both [`config::Config::range`] and
//! [`config::Config::validation`] to reserve a holdout set. Each omitted range
//! defaults to the entire file. Validation scores do not affect selection.
//! Register an [`ui::EvolutionObserver`] with the [`ui::EvolutionNotifier`]
//! to receive validation scores during training.
//!
//! # Cargo features
//!
//! The default build provides file and in-memory training, prediction,
//! CSV logging and custom observers. Both features below are optional.
//!
//! - `cli` builds the `rustgp` executable and adds the terminal observers
//!   `ui::ProgressBarObserver` and `ui::TuiObserver`.
//! - `simd` enables SIMD kernels for fitness evaluation and linear scaling.
//!
//! Run `cargo run --release --features cli -- --help` from the repository
//! root. Use `--features cli,simd` to enable both features.

/// Expression trees, evaluation, caching and simplification.
pub mod nodes;
/// Tree initialization, subtree crossover and mutation.
pub mod operations;
/// Delimited file loading and feature selection.
pub mod dataset;
/// Training objectives and validation metrics.
pub mod fitness;
mod evolution;
/// Evolution events, observers and terminal displays.
pub mod ui;
/// Formatting helpers for terminal output, available with the `cli` feature.
#[cfg(feature = "cli")]
pub mod utils;
/// CSV logging of per-generation metrics.
pub mod logger;
/// Run configuration, defaults and resolved evolution parameters.
pub mod config;
mod result;
mod linear;
mod optimization;

use std::sync::Arc;
use ndarray::{Array1, Array2};
use rand::prelude::StdRng;
use rand::SeedableRng;
pub use crate::config::{Config, Defaults, DifferentialEvolutionConfig, EvolutionParams};
use crate::dataset::{DatasetSummary, LoadedDataset, detect_separator, read_data_file};
use crate::logger::CsvLogger;
use crate::operations::Variables;
use crate::ui::EvolutionNotifier;
use crate::evolution::evolve;
use crate::fitness::*;
use crate::nodes::{EvalCache, EvaluationContext, Node, NodeType, VectorizedEval};
use crate::nodes::core::HashMemo;
use crate::nodes::vectorized::vectorize_data;
pub use crate::result::{EvolutionResult, TerminationReason};

/// Whether the crate was compiled with the `simd` feature enabled.
pub const SIMD_ENABLED: bool = cfg!(feature = "simd");

/// Run details passed to the observer factory in [`fit`].
///
/// The factory can inspect the resolved settings before evolution starts.
/// Copy any data that an observer needs to retain after the callback returns.
pub struct FitInfo<'a> {
    /// Evolution settings before the factory installs its notifier.
    pub params: &'a EvolutionParams,
    /// Column delimiter selected for the input file.
    pub separator: char,
    /// Source columns and record count before splitting the data into subsets.
    /// Clone the [`DatasetSummary`] to retain it after the callback returns.
    pub dataset_summary: &'a DatasetSummary,
    /// Inclusive training bounds as zero-based data row indices `[start, end]`.
    pub range: &'a [usize],
    /// Inclusive validation bounds as zero-based data row indices `[start, end]`.
    pub validation: &'a [usize],
    /// Columns requested for CSV logging, empty when logging is disabled.
    pub metrics: &'a [String],
    /// Worker threads selected for the run, limited to the available CPUs.
    pub cores: usize,
    /// Seed used to initialize the random number generator.
    pub seed: u64,
    /// Requested capacity of the evaluation cache in entries.
    pub cache_size: usize,
}

/// Fits a symbolic regression model to a delimited text file.
///
/// Set [`Config::dataset`], [`Config::variables`] and [`Config::target`].
/// Column indices start at zero. The order of `variables` determines the
/// feature order for [`EvolutionResult::predict`]. Row ranges include both
/// endpoints and count data records after skipping the header and blank lines.
///
/// If supplied, `observers` receives [`FitInfo`] once during setup and returns
/// the notifier for the run. Pass `None` to run without observers. A configured
/// CSV log is created or truncated during setup, before the callback runs.
///
/// # Errors
///
/// Returns an error for missing inputs, unreadable or malformed data, invalid
/// row ranges, or settings rejected during setup. Errors from the observer
/// factory, worker pool, CSV logger and evolution are propagated.
/// A `de_pop_size` below five is rejected before the CSV log is opened.
/// An `init_min_depth` greater than `init_max_depth` is rejected during setup.
///
/// # Example
///
/// For a file with columns `target,temperature,pressure`, train on the first
/// 80 records and validate on the next 20.
///
/// ```no_run
/// use rustgp::{config::Config, fit};
///
/// let model = fit(Config {
///     dataset: Some("measurements.csv".into()),
///     header: Some(true),
///     variables: Some(vec![2, 1]),
///     target: Some(0),
///     range: Some(vec![0, 79]),
///     validation: Some(vec![80, 99]),
///     ..Config::default()
/// }, None)?;
///
/// let pressure = 1013.0;
/// let temperature = 18.0;
/// let prediction = model.predict(&[vec![pressure, temperature]])?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fit(
    final_config: Config,
    observers: Option<&mut dyn FnMut(FitInfo<'_>) -> Result<EvolutionNotifier, Box<dyn std::error::Error>>>,
) -> Result<EvolutionResult, Box<dyn std::error::Error>> {

    let dataset = final_config.dataset.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Dataset path is required (specify with --dataset or in config file)"))?;

    let variables = final_config.variables.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Variables must be specified (use --variables or specify in config file)"))?;

    if variables.is_empty() {
        return Err(Box::from(anyhow::anyhow!("You must specify at least one variable column")));
    }

    let target = final_config.target
        .ok_or_else(|| anyhow::anyhow!("Target column is required (specify with --target or in config file)"))?;

    let header = final_config.header.unwrap_or(Defaults::HEADER);
    let separator = final_config.separator.unwrap_or_else(|| detect_separator(dataset));
    let LoadedDataset { rows: data, variable_names: names, summary } =
        read_data_file(dataset, separator, header, variables, target)?;
    if data.is_empty() {
        return Err("Dataset is empty".into());
    }
    let all = [0, data.len() - 1];
    let range = final_config.range.as_deref().unwrap_or(&all);
    let validation = final_config.validation.as_deref().unwrap_or(&all);
    let rows = |bounds: &[usize]| match bounds {
        [start, end] if start <= end => data.get(*start..=*end),
        _ => None,
    };
    let (x, y) = process_data(rows(range).ok_or("Invalid value range")?, variables.len())?;
    let (vx, vy) = process_data(rows(validation).ok_or("Invalid validation range")?, variables.len())?;
    let vars = Variables { indices: (0..variables.len()).collect(), names };
    run_fit(&x, &y, (&vx, &vy), vars, &final_config, final_config.csv_output.as_ref(), |params, metrics, cores, seed, cache_size| {
        match observers {
            Some(make) => make(FitInfo {
                params, separator, dataset_summary: &summary, range, validation,
                metrics, cores, seed, cache_size,
            }),
            None => Ok(EvolutionNotifier::new()),
        }
    })
}

/// Fits a symbolic regression model to observations held in memory.
///
/// Each row of `x` contains the features of one observation and `y` contains
/// one target per row. If supplied, `feature_names` follows the column order
/// of `x`. Prediction uses that same order, even when names are supplied.
///
/// Pass a separate feature matrix and target slice in `eval` for validation.
/// With `None`, validation reuses the training data. File settings, row
/// ranges, `csv_output` and `csv_metrics` are ignored. An empty
/// [`ui::EvolutionNotifier`] runs without progress output.
///
/// # Errors
///
/// Returns an error for empty data, zero features, inconsistent row widths,
/// mismatched target or name counts, or a validation matrix of a different
/// width. A `de_pop_size` below five is rejected even when tuning is disabled.
/// Configuration, worker pool and evolution errors are propagated.
/// An `init_min_depth` greater than `init_max_depth` is rejected during setup.
///
/// # Example
///
/// ```
/// use rustgp::{Config, fit_data, ui::EvolutionNotifier};
///
/// let x = vec![vec![1.0, 2.0], vec![2.0, 3.0], vec![3.0, 4.0]];
/// let y = [2.0, 6.0, 12.0];
/// let validation = vec![vec![4.0, 5.0]];
/// let config = Config {
///     pop: Some(16),
///     generations: Some(2),
///     cores: Some(1),
///     fset: Some(vec!["add".into(), "mul".into()]),
///     ..Config::default()
/// };
/// let names = vec!["width".to_owned(), "height".to_owned()];
/// let model = fit_data(
///     &x, &y, Some((&validation, &[20.0])), Some(names.clone()),
///     &config, EvolutionNotifier::new(),
/// )?;
/// assert_eq!(model.feature_names(), Some(names.as_slice()));
/// assert_eq!(model.predict(&validation)?.len(), 1);
/// assert!(model.predict(&[vec![4.0]]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fit_data(
    x: &[Vec<f32>], y: &[f32],
    eval: Option<(&[Vec<f32>], &[f32])>,
    feature_names: Option<Vec<String>>,
    config: &Config,
    notifier: EvolutionNotifier,
) -> Result<EvolutionResult, Box<dyn std::error::Error>> {
    let width = x.first().map_or(0, Vec::len);
    if width == 0 || feature_names.as_ref().is_some_and(|names| names.len() != width) {
        return Err("Expected at least one feature and one name per named column".into());
    }
    let prepare = |rows: &[Vec<f32>], targets: &[f32]| -> Result<_, Box<dyn std::error::Error>> {
        if rows.is_empty() || rows.len() != targets.len() || rows.iter().any(|r| r.len() != width) {
            return Err("Invalid feature or target dimensions".into());
        }
        Ok(vectorize_data(rows)?)
    };
    let x = prepare(x, y)?;
    let validation = eval.map(|(vx, vy)| prepare(vx, vy)).transpose()?;
    let eval = (validation.as_ref().unwrap_or(&x), eval.map_or(y, |(_, vy)| vy));
    let vars = Variables { indices: (0..width).collect(), names: feature_names };
    run_fit(&x, y, eval, vars, config, None, |_, _, _, _, _| Ok(notifier))
}

fn run_fit(
    x: &Array2<f32>, y: &[f32],
    (vx, vy): (&Array2<f32>, &[f32]),
    variables_obj: Variables,
    final_config: &Config,
    csv_output: Option<&std::path::PathBuf>,
    make_notifier: impl FnOnce(&EvolutionParams, &[String], usize, u64, usize) -> Result<EvolutionNotifier, Box<dyn std::error::Error>>,
) -> Result<EvolutionResult, Box<dyn std::error::Error>> {
    let pop = final_config.pop.unwrap_or(Defaults::POP);
    let generations = final_config.generations.unwrap_or(Defaults::GENERATIONS);
    let generation_logging_step = final_config.generation_logging_step.unwrap_or(Defaults::GENERATION_LOGGING_STEP);
    let cache_size = final_config.cache_size.unwrap_or(Defaults::CACHE_SIZE);
    let age_limit = final_config.age_limit.unwrap_or(Defaults::AGE);
    let init_min_depth = final_config.init_min_depth.unwrap_or(Defaults::INIT_MIN_DEPTH);
    let init_max_depth = final_config.init_max_depth.unwrap_or(Defaults::INIT_MAX_DEPTH);
    if init_min_depth > init_max_depth {
        return Err(format!(
            "init_min_depth ({init_min_depth}) must not exceed init_max_depth ({init_max_depth})"
        ).into());
    }
    let max_depth = final_config.max_depth.unwrap_or(Defaults::MAX_DEPTH);
    let depth_wise_sampling = final_config.depth_wise_sampling.unwrap_or(Defaults::DEPTH_WISE_SAMPLING);
    let linear_scaling = final_config.linear_scaling.unwrap_or(Defaults::LINEAR_SCALING);
    let optimize_constants = final_config.optimize_constants.unwrap_or(Defaults::OPTIMIZE_CONSTANTS);
    let optimize_probability = final_config.optimize_probability.unwrap_or(Defaults::OPTIMIZE_PROBABILITY);
    let de_pop_size = final_config.de_pop_size.unwrap_or(Defaults::DE_POP_SIZE);
    // Reject invalid sizes before opening a CSV log or invoking the observer factory.
    DifferentialEvolutionConfig::validate_pop_size(de_pop_size)?;
    let de_trials = final_config.de_trials.unwrap_or(Defaults::DE_TRIALS);
    let de_perturbation = final_config.de_perturbation.unwrap_or(Defaults::DE_PERTURBATION);
    let de_f = final_config.de_f.unwrap_or(Defaults::DE_F);
    let de_cross_prob = final_config.de_cross_prob.unwrap_or(Defaults::DE_CROSS_PROB);
    let max_time = final_config.max_time;
    let tournament_size = final_config.tournament_size.unwrap_or(Defaults::TOURNAMENT_SIZE);
    let crossover_probability = final_config.crossover_probability.unwrap_or(Defaults::CROSSOVER_PROBABILITY);
    let mutation_probability = final_config.mutation_probability.unwrap_or(Defaults::MUTATION_PROBABILITY);

    let fset = final_config.fset.as_ref().map(|set| parse_function_set(set)).transpose()?;

    let fitness_function = create_fitness_function(final_config.fitness.as_ref())?;
    let default_metrics_strings = vec!["mse".to_string()];
    let val_metrics_strings = final_config.val_metrics.as_ref().unwrap_or(&default_metrics_strings);
    let mut val_metrics: Vec<Arc<dyn FitnessFunction>> = Vec::with_capacity(val_metrics_strings.len());
    for metric_name in val_metrics_strings {
        let metric_function = create_fitness_function(Some(metric_name))?;
        val_metrics.push(metric_function);
    }

    let available_cores = num_cpus::get();
    let cores_to_use = final_config.cores.unwrap_or(available_cores).clamp(1, available_cores);
    let seed = final_config.seed.unwrap_or(Defaults::SEED);
    let simplify = final_config.simplify.unwrap_or(false);
    let de_config = DifferentialEvolutionConfig {
        pop_size: de_pop_size,
        trials: de_trials,
        perturbation: de_perturbation,
        f: de_f,
        cross_prob: de_cross_prob,
    };

    let mut metrics:Vec<String> = Vec::new();
    let csv_logger = if let Some(csv_path) = csv_output {
        let metrics_to_save = if let Some(ref metrics) = final_config.csv_metrics {
            CsvLogger::validate_metrics(metrics)?
        } else {
            vec![
                "best_fitness".to_string(),
                "diversity".to_string(),
                "training_fitness".to_string(),
                "validation_fitness".to_string(),
                "generation_time".to_string(),
                "cache_hit_ratio".to_string(),
                "best_individual".to_string(),
            ]
        };

        metrics = metrics_to_save.clone();
        Some(Arc::new(std::sync::Mutex::new(CsvLogger::new(csv_path.clone(), metrics_to_save)?)))
    } else {
        None
    };

    let mut evolution_params = EvolutionParams {
        generations,
        population_size: pop,
        fset,
        fitness_function,
        val_metrics,
        variables: variables_obj,
        notifier: EvolutionNotifier::new(),
        csv_logger,
        simplify,
        age_limit,
        generation_logging_step,
        init_min_depth,
        init_max_depth,
        max_depth,
        depth_wise_sampling,
        linear_scaling,
        optimize_constants,
        optimize_probability,
        de_config,
        max_time,
        tournament_size,
        crossover_probability,
        mutation_probability,
    };

    evolution_params.notifier = make_notifier(&evolution_params, &metrics, cores_to_use, seed, cache_size)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(cores_to_use).build()?;
    let result = pool.install(|| {
        evolve(x, y, vx, vy, evolution_params, &mut rng, cache_size)
    }).map_err(|err| err as Box<dyn std::error::Error>)?;

    Ok(result)
}

/// Evaluates a tree on a batch of feature rows in training order.
///
/// For a fitted model, call [`EvolutionResult::predict`] to check the
/// feature count before evaluation. The tree type is internal to the crate.
///
/// # Errors
///
/// Returns an error if rows have different lengths.
///
/// # Panics
///
/// Panics if the tree references a column absent from a nonempty batch.
pub(crate) fn predict(tree: &Node, x: &[Vec<f32>]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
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

fn process_data(data: &[Vec<f32>], target_index: usize) -> Result<(Array2<f32>, Vec<f32>), Box<dyn std::error::Error>> {
    if data.iter().any(|row| row.len() != target_index + 1) {
        return Err("Expected feature columns followed by the target".into());
    }
    let features = Array2::from_shape_fn((data.len(), target_index), |(i, j)| data[i][j]);
    let target = data
        .iter()
        .map(|row| row[target_index])
        .collect::<Vec<f32>>();
    Ok((features, target))
}

fn parse_function_set(fset_strings: &[String]) -> Result<Vec<NodeType>, Box<dyn std::error::Error>> {
    let mut function_set = Vec::new();

    for func_name in fset_strings {
        let node_type = match func_name.to_lowercase().as_str() {
            "sum" | "add" | "+" => NodeType::Sum,
            "sub" | "subtract" | "-" => NodeType::Sub,
            "mul" | "multiply" | "*" => NodeType::Mul,
            "div" | "divide" | "/" => NodeType::Div,
            "pow" | "power" | "^" => NodeType::Pow,
            "min" => NodeType::Min,
            "max" => NodeType::Max,
            "cos" | "cosine" => NodeType::Cos,
            "sin" | "sine" => NodeType::Sin,
            "exp" | "exponential" => NodeType::Exp,
            "log" | "logarithm" => NodeType::Log,
            "sqrt" | "square_root" => NodeType::Sqrt,
            "abs" | "absolute" => NodeType::Abs,
            "relu" => NodeType::ReLU,
            "tanh" => NodeType::Tanh,
            "sigmoid" => NodeType::Sigmoid,
            "square" => NodeType::Square,
            "cube" => NodeType::Cube,
            _ => return Err(Box::from(anyhow::anyhow!("Unrecognized function: {}", func_name))),
        };

        if !function_set.contains(&node_type) {
            function_set.push(node_type);
        }
    }

    if function_set.is_empty() {
        return Err(Box::from(anyhow::anyhow!("Function set cannot be empty")));
    }

    Ok(function_set)
}

const FITNESS_NAMES: &[&str] = &[
    "default", "mse", "mae", "rsquared", "r2", "mse_length", "mse_nodes",
    "mse_depth", "mae_length", "mae_depth", "mae_nodes", "r2_length", "r2_nodes",
    "r2_depth", "r2_length_depth", "ac", "ac_length", "ac_nodes", "ac_depth",
];

fn create_fitness_function(fitness_type: Option<&String>) -> Result<Arc<dyn FitnessFunction>, Box<dyn std::error::Error>> {
    let fitness_function: Arc<dyn FitnessFunction> = match fitness_type.map(|s| s.to_lowercase()).as_deref() {
        None | Some("default") | Some("mse_nodes") => Arc::new(MSENodesFitness),
        Some("mae") => Arc::new(MAEFitness),
        Some("mse") => Arc::new(MSEFitness),
        Some("rsquared") | Some("r2") => Arc::new(RSquaredFitness),
        Some("mse_length") => Arc::new(MSELengthFitness),
        Some("mse_depth") => Arc::new(MSEDepthFitness),
        Some("mae_length") => Arc::new(MAELengthFitness),
        Some("mae_nodes") => Arc::new(MAENodesFitness),
        Some("mae_depth") => Arc::new(MAEDepthFitness),
        Some("r2_length") => Arc::new(RSquaredLengthFitness),
        Some("r2_nodes") => Arc::new(RSquaredNodesFitness),
        Some("r2_depth") => Arc::new(RSquaredDepthFitness),
        Some("r2_length_depth") => Arc::new(RSquaredLengthDepthFitness),
        Some("ac") => Arc::new(AbsCorrFitness),
        Some("ac_length") => Arc::new(AbsCorrLengthFitness),
        Some("ac_nodes") => Arc::new(AbsCorrNodesFitness),
        Some("ac_depth") => Arc::new(AbsCorrDepthFitness),
        Some(other) => return Err(Box::from(anyhow::anyhow!(
            "Unrecognized fitness function: {}. Valid values for --fitness and --val-metrics: {}",
            other,
            FITNESS_NAMES.join(", ")
        ))),
    };

    Ok(fitness_function)
}

#[cfg(test)] mod tests {
    use std::sync::Arc;

    use crate::config::{Defaults, DifferentialEvolutionConfig, EvolutionParams};
    use crate::fitness::{FitnessFunction, MSEFitness};
    use crate::operations::Variables;
    use crate::ui::EvolutionNotifier;
    use crate::{predict, process_data, evolve, EvolutionResult, StdRng, SeedableRng};

    fn run(data: &[Vec<f32>], params: EvolutionParams, seed: u64) -> Result<EvolutionResult, Box<dyn std::error::Error>> {
        let (x, y) = process_data(data, data[0].len() - 1)?;
        let mut rng = StdRng::seed_from_u64(seed);
        evolve(&x, &y, &x, &y, params, &mut rng, Defaults::CACHE_SIZE)
            .map_err(|err| err as Box<dyn std::error::Error>)
    }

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

    fn params(n_vars: usize, population_size: usize, generations: usize) -> EvolutionParams {
        EvolutionParams {
            generations,
            population_size,
            fset: None,
            fitness_function: Arc::new(MSEFitness),
            val_metrics: vec![Arc::new(MSEFitness) as Arc<dyn FitnessFunction>],
            variables: Variables { indices: (0..n_vars).collect(), names: None },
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
            max_time: None,
            tournament_size: Defaults::TOURNAMENT_SIZE,
            crossover_probability: Defaults::CROSSOVER_PROBABILITY,
            mutation_probability: Defaults::MUTATION_PROBABILITY,
        }
    }

    fn assert_close(a: f32, b: f32) {
        let tol = 1e-3 * a.abs().max(b.abs()).max(1.0);
        assert!((a - b).abs() <= tol, "{a} vs {b}");
    }

    #[test]
    fn process_data_excludes_target() {
        let (x, y) = process_data(&[vec![3., 4., 5.]], 2).unwrap();
        assert_eq!(x, ndarray::array![[3., 4.]]);
        assert_eq!(y, [5.]);
    }

    #[test]
    fn fit_in_memory() {
        let config = crate::config::Config {
            csv_output: Some(env!("CARGO_MANIFEST_DIR").into()),
            pop: Some(20), generations: Some(2), cores: Some(1), seed: Some(42),
            fitness: Some("mse".into()), ..Default::default()
        };
        let data = dataset(50, 0.0);
        let x = features(&data);
        let y = targets(&data);
        let fit = |eval| crate::fit_data(&x, &y, eval, None, &config, EvolutionNotifier::new());
        let result = fit(None).unwrap();
        assert_close(mse(&result.predict(&x).unwrap(), &y), result.fitness()[0]);
        assert!(fit(Some((&x[..10], &y[..10]))).is_ok());
        assert!(fit(Some((&x, &y[..10]))).is_err());
    }

    #[test]
    fn predict_checks_every_row_without_feature_names() {
        let result = run(&dataset(50, 0.0), params(2, 20, 2), 42).unwrap();
        assert!(result.predict(&[vec![1., 2., 3.]]).is_err());
        assert!(result.predict(&[vec![1.]]).is_err());
        assert!(result.predict(&[vec![1., 2.], vec![]]).is_err());
    }

    #[test]
    fn fit_from_config_is_repeatable_and_checks_ranges() {
        let mut config = crate::config::Config {
            dataset: Some(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/linear_scaling_test.csv").into()),
            header: Some(true),
            variables: Some(vec![2, 0]),
            target: Some(1),
            pop: Some(20),
            generations: Some(2),
            cores: Some(1),
            seed: Some(42),
            fset: Some(vec!["sum".into(), "mul".into()]),
            ..Default::default()
        };
        let first = crate::fit(config.clone(), Some(&mut |info| {
            use crate::dataset::ColumnRole;

            let summary = info.dataset_summary;
            assert_eq!(summary.records, 4);
            assert_eq!(summary.variable_count, 2);
            let columns = summary.columns.as_ref().unwrap();
            assert_eq!(columns[0].name, "x");
            assert_eq!(columns[0].role, ColumnRole::Variable);
            assert_eq!(columns[1].role, ColumnRole::Target);
            assert_eq!(columns[2].name, "z");
            Ok(EvolutionNotifier::new())
        })).unwrap();
        assert_eq!(first.feature_names().unwrap(), ["z", "x"]);
        let second = crate::fit(config.clone(), None).unwrap();
        assert_eq!(first.expression(), second.expression());
        config.range = Some(vec![0]);
        assert!(crate::fit(config, None).is_err());
    }

    #[test]
    fn predict_reproduces_training_fitness() {
        let data = dataset(200, 0.0);
        let n_vars = data[0].len() - 1;
        let result = run(&data, params(n_vars, 100, 10), 1).unwrap();

        let pred = result.predict(&features(&data)).unwrap();
        assert_eq!(pred.len(), data.len());
        assert!(pred.iter().all(|p| p.is_finite()));
        assert_close(mse(&pred, &targets(&data)), result.fitness()[0]);
        assert!(!result.expression().is_empty());
    }

    #[test]
    fn predict_with_linear_scaling_uses_coefficients() {
        let data = dataset(200, 3.0);
        let n_vars = data[0].len() - 1;
        let mut p = params(n_vars, 100, 10);
        p.linear_scaling = true;
        let result = run(&data, p, 2).unwrap();

        let pred = predict(result.tree(), &features(&data)).unwrap();
        assert_close(mse(&pred, &targets(&data)), result.fitness()[0]);
    }

    #[test]
    fn same_seed_gives_same_model() {
        let data = dataset(150, 0.0);
        let n_vars = data[0].len() - 1;
        let a = run(&data, params(n_vars, 80, 8), 42).unwrap();
        let b = run(&data, params(n_vars, 80, 8), 42).unwrap();
        assert_eq!(a.expression(), b.expression());
        assert_eq!(a.fitness(), b.fitness());
    }

    #[test]
    fn consecutive_fits_on_different_data_do_not_share_cache() {
        // Same trees, different targets: a shared cache would return stale vectors.
        let first = dataset(150, 0.0);
        let second = dataset(150, 10.0);
        let n_vars = first[0].len() - 1;
        run(&first, params(n_vars, 80, 5), 7).unwrap();
        let result = run(&second, params(n_vars, 80, 5), 7).unwrap();

        let pred = result.predict(&features(&second)).unwrap();
        assert_close(mse(&pred, &targets(&second)), result.fitness()[0]);
    }

    #[test]
    fn empty_input_gives_empty_prediction() {
        let data = dataset(50, 0.0);
        let n_vars = data[0].len() - 1;
        let result = run(&data, params(n_vars, 20, 2), 3).unwrap();
        assert!(result.predict(&[]).unwrap().is_empty());
    }

    #[test]
    fn operator_defaults_preserve_original_thresholds() {
        assert_eq!(Defaults::TOURNAMENT_SIZE, 7);
        assert_eq!(Defaults::CROSSOVER_PROBABILITY.to_bits(), 0.8_f32.to_bits());
        let threshold = Defaults::CROSSOVER_PROBABILITY + Defaults::MUTATION_PROBABILITY;
        assert_eq!(threshold.to_bits(), 0.97_f32.to_bits());
    }

    #[test]
    fn validate_operator_parameters() {
        let check = |size, crossover, mutation| {
            let mut p = params(1, 5, 2);
            p.tournament_size = size;
            p.crossover_probability = crossover;
            p.mutation_probability = mutation;
            p.validate().is_ok()
        };
        assert!(check(7, 0.8, 0.17));
        assert!(check(1, 0.0, 0.0));
        assert!(!check(0, 0.8, 0.17));
        for invalid in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.01] {
            assert!(!check(1, invalid, 0.0));
            assert!(!check(1, 0.0, invalid));
        }
        assert!(!check(1, 1.0, 0.0));
        assert!(!check(1, 0.8, 0.2));
        assert!(!check(1, 0.9, 0.2));
    }

    #[test]
    fn de_population_size_is_checked_before_evolution() {
        for size in 0..=6 {
            let mut p = params(1, 5, 2);
            p.de_config.pop_size = size;
            assert_eq!(p.validate().is_ok(), size >= 5);
        }
    }

    #[test]
    fn fit_data_checks_de_population_with_and_without_tuning() {
        let x = [vec![0.0], vec![1.0], vec![2.0]];
        let y = [1.0, 3.0, 5.0];
        for enabled in [false, true] {
            let mut config = crate::Config {
                pop: Some(10),
                generations: Some(1),
                cores: Some(1),
                optimize_constants: Some(enabled),
                optimize_probability: Some(1.0),
                fset: Some(vec!["sum".into(), "mul".into()]),
                ..Default::default()
            };
            for size in [Some(0), Some(4), Some(5), None] {
                config.de_pop_size = size;
                let result = crate::fit_data(&x, &y, None, None, &config, EvolutionNotifier::new());
                if matches!(size, Some(0 | 4)) {
                    let err = result.err().expect("invalid DE population accepted");
                    assert!(err.to_string().contains("de_pop_size"));
                } else {
                    result.unwrap();
                }
            }
        }
    }

    #[test]
    fn fit_rejects_small_de_population_before_csv_and_observers() {
        let config = crate::Config {
            dataset: Some(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/linear_scaling_test.csv").into()),
            header: Some(true),
            variables: Some(vec![0]),
            target: Some(1),
            de_pop_size: Some(4),
            // Opening a directory as a CSV file would fail with an unrelated I/O error.
            csv_output: Some(env!("CARGO_MANIFEST_DIR").into()),
            ..Default::default()
        };
        let result = crate::fit(config, Some(&mut |_| panic!("unexpected observer setup")));
        let err = result.err().expect("invalid DE population accepted");
        assert!(err.to_string().contains("de_pop_size"));
    }

    #[test]
    fn invalid_parameters_are_errors_not_panics() {
        let data = dataset(50, 0.0);
        let n_vars = data[0].len() - 1;
        assert!(run(&data, params(n_vars, 0, 5), Defaults::SEED).is_err());
        assert!(run(&data, params(n_vars, 20, 0), Defaults::SEED).is_err());
        let mut p = params(n_vars, 20, 5);
        p.generation_logging_step = 0;
        assert!(run(&data, p, Defaults::SEED).is_err());
    }
}
