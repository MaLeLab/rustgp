use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use serde::{Deserialize, Serialize};
use crate::fitness::FitnessFunction;
use crate::logger::CsvLogger;
use crate::nodes::NodeType;
use crate::operations::Variables;
use crate::ui::EvolutionNotifier;

pub struct Defaults;

impl Defaults {
    pub const POP: usize = 500;
    pub const GENERATIONS: usize = 200;
    pub const GENERATION_LOGGING_STEP: usize = 1;
    pub const SEED: u64 = 12345;
    pub const CACHE_SIZE: usize = 10000;
    pub const OUTPUT_TYPE: &'static str = "progress";
    pub const HEADER: bool = false;
    pub const NO_PROGRESS: bool = false;
    pub const PSTDOUT: bool = false;
    pub const AGE: i16 = -1;
    pub const INIT_MIN_DEPTH: usize = 2;
    pub const INIT_MAX_DEPTH: usize = 5;
    pub const MAX_DEPTH: usize = 15;
    pub const DEPTH_WISE_SAMPLING: bool = false;
    pub const LINEAR_SCALING: bool = false;
    pub const OPTIMIZE_CONSTANTS: bool = false;
    pub const OPTIMIZE_PROBABILITY: f32 = 0.14159;
    pub const DE_POP_SIZE: usize = 5; // Must be greater than 4
    pub const DE_TRIALS: usize = 15; // Number of new individuals being generated
    pub const DE_PERTURBATION: f32 = 0.8; // How big should be the initial perturbation to seed the population
    pub const DE_F: f32 = 0.8; // Differential weight
    pub const DE_CROSS_PROB: f32 = 0.5;
    pub const TOURNAMENT_SIZE: usize = 7;
    pub const CROSSOVER_PROBABILITY: f32 = 0.8;
    pub const MUTATION_PROBABILITY: f32 = 0.17;
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Config {
    pub dataset: Option<PathBuf>,
    pub variables: Option<Vec<usize>>,
    pub target: Option<usize>,
    pub header: Option<bool>,
    pub separator: Option<char>,
    pub pop: Option<usize>,
    pub generations: Option<usize>,
    pub cores: Option<usize>,
    pub seed: Option<u64>,
    pub range: Option<Vec<usize>>,
    pub validation: Option<Vec<usize>>,
    pub fset: Option<Vec<String>>,
    pub fitness: Option<String>,
    pub val_metrics: Option<Vec<String>>,
    pub pstdout: Option<bool>,
    pub no_progress: Option<bool>,
    pub generation_logging_step: Option<usize>,
    pub cache_size: Option<usize>,
    pub output_type: Option<String>,
    pub csv_output: Option<PathBuf>,
    pub result: Option<PathBuf>,
    pub csv_metrics: Option<Vec<String>>,
    pub simplify: Option<bool>,
    pub age_limit: Option<i16>,
    pub init_min_depth: Option<usize>,
    pub init_max_depth: Option<usize>,
    pub max_depth: Option<usize>,
    pub depth_wise_sampling: Option<bool>,
    pub linear_scaling: Option<bool>,
    pub optimize_constants: Option<bool>,
    pub optimize_probability: Option<f32>,
    pub de_pop_size: Option<usize>,
    pub de_trials: Option<usize>,
    pub de_perturbation: Option<f32>,
    pub de_f: Option<f32>,
    pub de_cross_prob: Option<f32>,
    pub max_time: Option<Duration>,
    pub tournament_size: Option<usize>,
    pub crossover_probability: Option<f32>,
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


pub struct EvolutionParams {
    pub generations: usize,
    pub population_size: usize,
    pub fset: Option<Vec<NodeType>>,
    pub fitness_function: Arc<dyn FitnessFunction>,
    pub val_metrics: Vec<Arc<dyn FitnessFunction>>,
    pub variables: Variables,
    pub notifier: EvolutionNotifier,
    pub csv_logger: Option<Arc<Mutex<CsvLogger>>>,
    pub simplify: bool,
    pub age_limit: i16,
    pub generation_logging_step: usize,
    pub init_min_depth: usize,
    pub init_max_depth: usize,
    pub max_depth: usize,
    pub depth_wise_sampling: bool,
    pub linear_scaling: bool,
    pub optimize_constants: bool,
    pub optimize_probability: f32,
    pub de_config: DifferentialEvolutionConfig,
    pub max_time: Option<Duration>,
    pub tournament_size: usize,
    pub crossover_probability: f32,
    pub mutation_probability: f32,
}

pub struct DifferentialEvolutionConfig {
    pub pop_size: usize,
    pub trials: usize,
    pub perturbation: f32,
    pub f: f32,
    pub cross_prob: f32,
}

impl EvolutionParams {
    pub fn validate(self) -> Result<EvolutionParams, Box<dyn std::error::Error + Send + Sync>> {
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

