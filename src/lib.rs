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
use rand::prelude::StdRng;
use rand::SeedableRng;
use crate::config::{Defaults, EvolutionParams};
use crate::evolution::evolve;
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
