use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use serde::{Deserialize, Serialize};
use crate::fitness::FitnessFunction;
use crate::logger::CsvLogger;
use crate::nodes::NodeType;
use crate::operations::Variables;
use crate::types::Fprec;
use crate::ui::EvolutionNotifier;

pub struct Defaults;

impl Defaults {
    pub const POP: usize = 500;
    pub const GENERATIONS: usize = 200;
    pub const GENERATION_LOGGING_STEP: usize = 1;
    pub const CACHE_SIZE: usize = 10000;
    pub const OUTPUT_TYPE: &'static str = "progress";
    pub const HEADER: bool = false;
    pub const NO_PROGRESS: bool = false;
    pub const PSTDOUT: bool = false;
    pub const AGE: i16 = -1;
    pub const INIT_MIN_DEPTH: usize = 2;
    pub const INIT_MAX_DEPTH: usize = 5;
    pub const MAX_DEPTH: usize = 15;
    pub const UNIFORM_DEPTH_NODE_SAMPLING: bool = false;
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
    pub csv_metrics: Option<Vec<String>>,
    pub simplify: Option<bool>,
    pub age_limit: Option<i16>,
    pub init_min_depth: Option<usize>,
    pub init_max_depth: Option<usize>,
    pub max_depth: Option<usize>,
    pub uniform_depth_node_sampling: Option<bool>,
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
            csv_output: None,
            csv_metrics: None,
            simplify: None,
            age_limit: Some(Defaults::AGE),
            init_min_depth: Some(Defaults::INIT_MIN_DEPTH),
            init_max_depth: Some(Defaults::INIT_MAX_DEPTH),
            max_depth: Some(Defaults::MAX_DEPTH),
            uniform_depth_node_sampling: Some(Defaults::UNIFORM_DEPTH_NODE_SAMPLING),
        }
    }
}


pub struct EvolutionParams {
    pub generations: usize,
    pub population_size: usize,
    pub fset: Option<Vec<NodeType>>,
    pub fitness_function: Arc<dyn FitnessFunction>,
    pub val_metrics: Vec<Arc<dyn FitnessFunction>>,
    pub training: Vec<Vec<Fprec>>,
    pub validation: Vec<Vec<Fprec>>,
    pub variables: Variables,
    pub target_index: usize,
    pub notifier: EvolutionNotifier,
    pub csv_logger: Option<Arc<Mutex<CsvLogger>>>,
    pub n_cores: usize,
    pub simplify: bool,
    pub age_limit: i16,
    pub generation_logging_step: usize,
    pub init_min_depth: usize,
    pub init_max_depth: usize,
    pub max_depth: usize,
    pub uniform_depth_node_sampling: bool,
}



