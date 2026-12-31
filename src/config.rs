use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use serde::{Deserialize, Serialize};
use crate::fitness::FitnessFunction;
use crate::logger::CsvLogger;
use crate::nodes::NodeType;
use crate::operations::Variables;
use crate::ui::EvolutionNotifier;

/// Fallback values used when resolving optional [`Config`] settings.
pub struct Defaults;

impl Defaults {
    /// Number of individuals retained per generation.
    pub const POP: usize = 500;
    /// Number of generations after population initialization.
    pub const GENERATIONS: usize = 200;
    /// Interval between CSV records, in generations.
    pub const GENERATION_LOGGING_STEP: usize = 1;
    /// Random seed for initialization and evolution.
    pub const SEED: u64 = 12345;
    /// Capacity of the evaluation cache in entries.
    pub const CACHE_SIZE: usize = 10000;
    /// Terminal display mode used by the command-line application.
    pub const OUTPUT_TYPE: &'static str = "progress";
    /// Whether the first line contains column names.
    pub const HEADER: bool = false;
    /// Whether to replace progress bars with plain status lines.
    pub const NO_PROGRESS: bool = false;
    /// Whether progress bars are drawn on standard output.
    pub const PSTDOUT: bool = false;
    /// Lifetime in generations. A nonpositive value disables age limits.
    pub const AGE: i16 = -1;
    /// Lower bound for the depth parameter sampled during initialization.
    pub const INIT_MIN_DEPTH: usize = 2;
    /// Upper bound for the depth parameter sampled during initialization.
    pub const INIT_MAX_DEPTH: usize = 5;
    /// Depth limit for subtree crossover and mutation.
    pub const MAX_DEPTH: usize = 15;
    /// Whether to sample a depth before choosing a subtree.
    pub const DEPTH_WISE_SAMPLING: bool = false;
    /// Whether to fit a slope and intercept to raw predictions.
    pub const LINEAR_SCALING: bool = false;
    /// Whether to tune numeric constants with differential evolution.
    pub const OPTIMIZE_CONSTANTS: bool = false;
    /// Probability of attempting constant optimization for a training individual.
    pub const OPTIMIZE_PROBABILITY: f32 = 0.14159;
    /// Number of candidate constant vectors per optimization.
    pub const DE_POP_SIZE: usize = 5; // Must be greater than 4
    /// Number of trial vectors evaluated after the initial candidates.
    pub const DE_TRIALS: usize = 15; // Number of new individuals being generated
    /// Maximum absolute offset applied to each initial constant.
    pub const DE_PERTURBATION: f32 = 0.8; // How big should be the initial perturbation to seed the population
    /// Multiplier for the difference between two donor vectors.
    pub const DE_F: f32 = 0.8; // Differential weight
    /// Probability of copying a donor coordinate during differential evolution.
    pub const DE_CROSS_PROB: f32 = 0.5;
    /// Number of candidates sampled for each parent selection.
    pub const TOURNAMENT_SIZE: usize = 7;
    /// Probability of choosing crossover on an operator draw.
    pub const CROSSOVER_PROBABILITY: f32 = 0.8;
    /// Probability of choosing mutation on an operator draw.
    pub const MUTATION_PROBABILITY: f32 = 0.17;
}

/// Settings shared by [`crate::fit`], [`crate::fit_data`] and the command-line application.
///
/// Start with `Config::default()` and override the settings you need. Both
/// training functions resolve omitted evolution settings at run time.
/// File input, row ranges and CSV output apply only to [`crate::fit`].
/// The application chooses the terminal observer and writes the JSON result.
///
/// Crossover and mutation are alternatives on a single draw. Their probabilities
/// must be nonnegative and sum to less than one. The remaining probability
/// introduces a newly generated tree.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Config {
    /// Path to the delimited data file required by [`crate::fit`].
    pub dataset: Option<PathBuf>,
    /// Nonempty list of zero-based input column indices in prediction order.
    pub variables: Option<Vec<usize>>,
    /// Zero-based column index of the response variable.
    pub target: Option<usize>,
    /// Read the first line as column names and exclude it from the row count.
    pub header: Option<bool>,
    /// Field delimiter. Defaults to a tab for `.tsv` files and a comma otherwise.
    pub separator: Option<char>,
    /// Number of individuals retained per generation. Must be positive.
    pub pop: Option<usize>,
    /// Maximum number of generations after initialization. Must be positive.
    pub generations: Option<usize>,
    /// Worker count, clamped to at least one and at most the available CPU count.
    pub cores: Option<usize>,
    /// Seed for the random number generator. Defaults to [`Defaults::SEED`].
    pub seed: Option<u64>,
    /// Training rows as inclusive, zero-based `[start, end]` bounds. Defaults to all rows.
    pub range: Option<Vec<usize>>,
    /// Validation rows as inclusive, zero-based `[start, end]` bounds. Defaults to all rows.
    pub validation: Option<Vec<usize>>,
    /// Allowed operators, e.g. `add`, `mul`, `sin`. Omit to use all operators. An empty list is invalid.
    pub fset: Option<Vec<String>>,
    /// Training objective name, e.g. `mse`, `mae` or the default `mse_nodes`.
    pub fitness: Option<String>,
    /// Validation metrics in reporting order. Defaults to `mse`. An empty list disables validation scoring.
    pub val_metrics: Option<Vec<String>>,
    /// Draw CLI progress bars on standard output instead of standard error.
    pub pstdout: Option<bool>,
    /// Use plain status lines in the CLI progress display.
    pub no_progress: Option<bool>,
    /// Positive CSV logging interval. Generation zero and the last scheduled generation are logged.
    pub generation_logging_step: Option<usize>,
    /// Requested number of cached evaluation vectors. The minimum effective capacity is one.
    pub cache_size: Option<usize>,
    /// CLI display mode. Use `progress`, `tui` or `empty`.
    pub output_type: Option<String>,
    /// CSV log path. [`crate::fit`] truncates an existing file during setup.
    pub csv_output: Option<PathBuf>,
    /// Path where the CLI writes the serialized model summary as JSON.
    pub result: Option<PathBuf>,
    /// CSV metric names in output order, e.g. `best_fitness` and `diversity`.
    pub csv_metrics: Option<Vec<String>>,
    /// Simplify crossover offspring during evolution. The final display expression is always simplified.
    pub simplify: Option<bool>,
    /// Lifetime in generations. Nonpositive values disable aging. The leader retains its full lifetime.
    pub age_limit: Option<i16>,
    /// Minimum sampled initialization depth. Must not exceed [`Self::init_max_depth`].
    pub init_min_depth: Option<usize>,
    /// Maximum sampled initialization depth. The grow method may stop earlier.
    pub init_max_depth: Option<usize>,
    /// Depth limit for subtree exchanges and insertions.
    pub max_depth: Option<usize>,
    /// Choose a depth first, then a node at that depth, when selecting crossover and mutation points.
    pub depth_wise_sampling: Option<bool>,
    /// Fit an affine transformation on the training data and reuse it for validation and prediction.
    pub linear_scaling: Option<bool>,
    /// Tune numeric constants with differential evolution during training.
    pub optimize_constants: Option<bool>,
    /// Per-individual probability of attempting constant tuning when enabled.
    pub optimize_probability: Option<f32>,
    /// Number of candidate constant vectors. Must be at least five, even when tuning is disabled.
    pub de_pop_size: Option<usize>,
    /// Total trial vectors evaluated per optimization, in addition to the initial population.
    pub de_trials: Option<usize>,
    /// Half-width of the uniform additive noise used to seed candidate constants.
    pub de_perturbation: Option<f32>,
    /// Differential weight `F` in the donor formula `a + F * (b - c)`.
    pub de_f: Option<f32>,
    /// Probability of taking each additional coordinate from the donor after one forced choice.
    pub de_cross_prob: Option<f32>,
    /// Wall-time budget including initialization, checked before each generation. Omit for no limit.
    pub max_time: Option<Duration>,
    /// Positive number of contestants sampled without replacement, capped at the population size.
    pub tournament_size: Option<usize>,
    /// Probability of choosing subtree crossover per draw. See [`Self::mutation_probability`].
    pub crossover_probability: Option<f32>,
    /// Probability of choosing mutation per draw. Its sum with [`Self::crossover_probability`] must be below one.
    pub mutation_probability: Option<f32>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            dataset: None,
            variables: None,
            target: None,
            header: None,
            separator: None,
            pop: Some(Defaults::POP),
            generations: Some(Defaults::GENERATIONS),
            cores: None,
            seed: None,
            range: None,
            validation: None,
            fset: None,
            fitness: None,
            val_metrics: None,
            pstdout: Some(Defaults::PSTDOUT),
            no_progress: Some(Defaults::NO_PROGRESS),
            generation_logging_step: Some(Defaults::GENERATION_LOGGING_STEP),
            cache_size: Some(Defaults::CACHE_SIZE),
            output_type: Some(Defaults::OUTPUT_TYPE.to_string()),
            result: None,
            csv_output: None,
            csv_metrics: None,
            simplify: None,
            age_limit: Some(Defaults::AGE),
            init_min_depth: Some(Defaults::INIT_MIN_DEPTH),
            init_max_depth: Some(Defaults::INIT_MAX_DEPTH),
            max_depth: Some(Defaults::MAX_DEPTH),
            depth_wise_sampling: None,
            linear_scaling: None,
            optimize_constants: None,
            optimize_probability: Some(Defaults::OPTIMIZE_PROBABILITY),
            de_pop_size: Some(Defaults::DE_POP_SIZE),
            de_trials: Some(Defaults::DE_TRIALS),
            de_perturbation: Some(Defaults::DE_PERTURBATION),
            de_f: Some(Defaults::DE_F),
            de_cross_prob: Some(Defaults::DE_CROSS_PROB),
            max_time: None,
            tournament_size: Some(Defaults::TOURNAMENT_SIZE),
            crossover_probability: Some(Defaults::CROSSOVER_PROBABILITY),
            mutation_probability: Some(Defaults::MUTATION_PROBABILITY),
        }
    }
}


/// Resolved evolution settings and reporting resources for one run.
///
/// Inspect these settings through [`crate::FitInfo::params`]. Configure
/// training objectives, validation metrics and CSV output through [`Config`].
pub struct EvolutionParams {
    /// Maximum number of generations, excluding initialization.
    pub generations: usize,
    /// Number of individuals retained after survivor selection.
    pub population_size: usize,
    /// Operator types available for tree generation. `None` selects the full set.
    pub fset: Option<Vec<NodeType>>,
    /// Training objectives used to rank individuals.
    pub(crate) fitness_function: Arc<dyn FitnessFunction>,
    /// Metrics evaluated on the validation data for the leading individual.
    pub(crate) val_metrics: Vec<Arc<dyn FitnessFunction>>,
    /// Feature positions and labels available to tree generation.
    pub variables: Variables,
    /// Dispatcher for initialization, generation and completion events.
    pub notifier: EvolutionNotifier,
    /// Shared CSV writer, if generation logging is enabled.
    pub(crate) csv_logger: Option<Arc<Mutex<CsvLogger>>>,
    /// Whether to simplify offspring produced by crossover.
    pub simplify: bool,
    /// Lifetime in generations, refreshed for the leader. A nonpositive value disables aging.
    pub age_limit: i16,
    /// Positive interval between logged generations, starting at generation zero.
    pub generation_logging_step: usize,
    /// Lower bound of the inclusive depth range for new random trees.
    pub init_min_depth: usize,
    /// Upper bound of the inclusive depth range for new random trees.
    pub init_max_depth: usize,
    /// Maximum depth accepted after a subtree exchange or insertion.
    pub max_depth: usize,
    /// Whether to sample a depth before selecting a node at that depth.
    pub depth_wise_sampling: bool,
    /// Whether to fit a slope and intercept for each individual on the training data.
    pub linear_scaling: bool,
    /// Whether to use differential evolution to tune constants in candidate trees.
    pub optimize_constants: bool,
    /// Probability of attempting constant optimization during a training evaluation.
    pub optimize_probability: f32,
    /// Settings for each invocation of the constant optimizer.
    pub de_config: DifferentialEvolutionConfig,
    /// Optional time budget measured from initialization and checked before each generation.
    pub max_time: Option<Duration>,
    /// Contestants per parent selection, capped at the current population size.
    pub tournament_size: usize,
    /// Probability of drawing crossover, which can produce two offspring.
    pub crossover_probability: f32,
    /// Probability of drawing mutation. The remaining mass after crossover and mutation generates a new tree.
    pub mutation_probability: f32,
}

/// Differential evolution settings for tuning the constants of one tree.
///
/// The optimizer minimizes the first training objective. It seeds the population
/// with the original constants and perturbed copies, then tests one trial vector
/// at a time.
pub struct DifferentialEvolutionConfig {
    /// Number of candidate vectors. RustGP requires at least five.
    pub pop_size: usize,
    /// Number of trial vectors to evaluate after initialization, across all candidates.
    pub trials: usize,
    /// Maximum absolute perturbation of each coordinate in a seeded copy.
    pub perturbation: f32,
    /// Scale factor for the vector difference in `a + f * (b - c)`.
    pub f: f32,
    /// Probability of copying each donor coordinate beyond the one always copied.
    pub cross_prob: f32,
}

impl DifferentialEvolutionConfig {
    /// Checks the DE population size used by the library and command line.
    ///
    /// # Errors
    ///
    /// Returns an error if `size` is less than five.
    pub fn validate_pop_size(size: usize) -> Result<(), String> {
        if size < 5 {
            return Err(format!("de_pop_size must be at least 5, got {size}"));
        }
        Ok(())
    }
}

impl EvolutionParams {
    /// Checks population, generation, logging, parent selection and DE settings.
    ///
    /// # Errors
    ///
    /// Rejects zero population size, generation count, logging interval or
    /// tournament size. Crossover and mutation probabilities must be finite,
    /// nonnegative and have a sum strictly below one. DE requires at least five candidates.
    pub(crate) fn validate(self) -> Result<EvolutionParams, Box<dyn std::error::Error + Send + Sync>> {
        DifferentialEvolutionConfig::validate_pop_size(self.de_config.pop_size)?;
        if self.population_size == 0 ||
            self.generation_logging_step == 0 ||
            self.generations == 0 {
            return Err("Population size, generation logging step, and generations must be greater than 0".into());
        }
        if self.tournament_size == 0 {
            return Err("Tournament size must be greater than 0".into());
        }
        for (name, value) in [
            ("crossover_probability", self.crossover_probability),
            ("mutation_probability", self.mutation_probability),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} must be finite and in [0, 1]").into());
            }
        }
        if self.crossover_probability + self.mutation_probability >= 1.0 {
            return Err("Crossover and mutation probabilities must sum to less than 1".into());
        }
        Ok(self)
    }
}

