#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

mod nodes;
mod operations;
mod dataset;
mod fitness;
mod evolution;
mod types;
mod ui;
mod utils;
mod logger;

use anyhow::{Result, Context};
use nodes::{Node, NodeType};
use operations::{Variables};
use fitness::*;
use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;
use dataset::{detect_separator, read_data_file};
use rand::rngs::StdRng;
use rand::SeedableRng;
use evolution::evolve;
use nodes::initialize_cache;
use types::Fprec;
use ui::*;
use logger::{CsvLogger, CsvMetrics};

#[derive(Parser)]
#[command(name = "genetic_programming")]
#[command(about = "Genetic Programming for Symbolic Regression")]
struct Args {
    #[arg(short, long)]
    dataset: PathBuf,
    #[arg(short = 'v', long, value_delimiter = ',')]
    variables: Vec<usize>,
    #[arg(short, long)]
    target: usize,
    #[arg(short = 'H', long)]
    header: bool,
    #[arg(short, long)]
    separator: Option<char>,
    #[arg(short = 'p', long, default_value_t = 500)]
    pop: usize,
    #[arg(short = 'g', long, default_value_t = 200)]
    generations: usize,
    #[arg(short = 'c', long, help = "Number of cores to use (default: all available)")]
    cores: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(short = 'r' , long, value_delimiter = ':', help = "Range of values for training rows (default: all)")]
    range: Option<Vec<usize>>,
    #[arg(short = 'w', long, value_delimiter = ':', help = "Validation values (default: all)")]
    validation: Option<Vec<usize>>,
    #[arg(short = 'f', long, value_delimiter = ',', help = "Custom function set (e.g.: sum,mul,sin,cos)")]
    fset: Option<Vec<String>>,
    #[arg(long, help = "Fitness function type (default, mae, rsquared,mse_length,mae_length,r2_length_depth, ...)")]
    fitness: Option<String>,
    #[arg(long, help = "Show progress bar on stdout instead of stderr")]
    pstdout: bool,
    #[arg(long, help = "Hide progress bars completely")]
    no_progress: bool,
    #[arg(long, help = "Cache size (default: 10000)", default_value_t = 10000)]
    cache_size: usize,
    #[arg(long, help = "Output type: progress, tui", default_value = "progress")]
    output_type: String,
    #[arg(long, help = "CSV file where to save metrics")]
    csv_output: Option<PathBuf>,
    #[arg(long, value_delimiter = ',', help = "Metrics to save (best_fitness,diversity,training_fitness,validation_fitness,generation_time,cache_hit_ratio,best_individual)")]
    csv_metrics: Option<Vec<String>>,

}

#[derive(Clone)]
struct Individual {
    tree: Node,
    fitness: Option<Vec<Fprec>>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    
    if args.variables.is_empty() {
        return Err(Box::from(anyhow::anyhow!("You must specify at least one variable column with --variables")));
    }
    initialize_cache(args.cache_size)?;
    if args.output_type != "tui" && args.output_type != "empty" {
        #[cfg(all(feature = "vectorized", not(feature = "compiled")))]
        println!("🔢 Vectorized mode activated!");

        #[cfg(all(feature = "compiled", not(feature = "vectorized")))]
        println!("🚀 Compiled mode activated!");

        #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
        println!("🐌 Scalar mode activated!");

        #[cfg(feature = "float32")]
        println!("📏 32-bit precision");
        println!("💾 Cache initialized - {}", args.cache_size);
    }


    let no_progress = args.no_progress;
    let pstdout = args.pstdout;

    let fset = match &args.fset {
        Some(fset_strings) => {
            let parsed_fset = parse_function_set(fset_strings)?;
            if args.output_type != "tui" && args.output_type != "empty" {
                println!("🔧 Custom function set: {:?}", parsed_fset);
            }

            Some(parsed_fset)
        },
        None => {
            if args.output_type != "tui" && args.output_type != "empty" {
                println!("🔧 Function set: complete (default)");
            }

            None
        }
    };

    let fitness_function = create_fitness_function(args.fitness.as_ref());

    let available_cores = num_cpus::get();
    let cores_to_use = match args.cores {
        Some(requested) => requested.min(available_cores),
        None => available_cores,
    };

    rayon::ThreadPoolBuilder::new()
        .num_threads(cores_to_use)
        .build_global()
        .context("Error in thread pool configuration")?;
    

    let separator = args.separator.unwrap_or_else(|| detect_separator(&args.dataset));

    if args.output_type != "tui" && args.output_type != "empty" {
        println!("🖥️  Available cores: {}", available_cores);
        println!("⚡ Cores used: {}", cores_to_use);
        println!("📂 Reading file: {}", args.dataset.display());
        println!("🔧 Separator: {}", match separator {
            '\t' => "TAB".to_string(),
            ',' => "COMMA".to_string(),
            _ => format!("'{}'", separator)
        });
        println!("📋 Header: {}", if args.header { "yes" } else { "no" });
        println!("📊 Variable columns: {:?}", args.variables);
        println!("🎯 Target column: {}", args.target);
    }
    
    let (data, variable_names) = read_data_file(
        &args.dataset,
        separator,
        args.header,
        &args.variables,
        args.target
    )?;
    
    let population_size = args.pop;
    let generations = args.generations;
    let range = args.range.unwrap_or([0,data.len()-1].to_vec());
    let vrange = args.validation.unwrap_or([0,data.len()-1].to_vec());
    if range[0] > range[1] || range[1] >= data.len() || range.len() != 2 {
        return Err(Box::from(anyhow::anyhow!("Invalid value range")));   
    }
    if vrange[0] > vrange[1] || vrange[1] >= data.len() || vrange.len() != 2 {
        return Err(Box::from(anyhow::anyhow!("Invalid validation range")));
    }
    let training = data[range[0]..range[1]].to_vec();
    let validation = data[vrange[0]..vrange[1]].to_vec();
    

    let seed = args.seed.unwrap_or_else(|| {
        let random_seed = 12345u64; // Use a fixed seed if not specified
        if args.output_type != "tui" || args.output_type != "empty" {
            println!("🎲 Fixed seed (not specified): {}", random_seed);
        }
        random_seed
    });

    let mut rng = StdRng::seed_from_u64(seed);
    
    let variables = Variables {
        indices: (0..args.variables.len()).collect(),
        names: variable_names,
    };
    let target_index = args.variables.len();
    if args.output_type != "tui" || args.output_type != "empty" {
        println!("📊 Training rows: {}", training.len());
        println!("📚 Training from {} to {}", range[0], range[1]);
        println!("📊 Validation rows: {}", validation.len());
        println!("👌 Validation from {} to {}", vrange[0], vrange[1]);
        println!("🎲 Seed used: {}", seed);
        println!("\n🧬 === GENETIC PROGRAMMING - SYMBOLIC REGRESSION ===");
        println!("👥 Population size: {}", population_size);
        println!("🔄 Generations: {}", generations);
    }
    
    let mut notifier = EvolutionNotifier::new();
    let mut tui_observer_opt = None;
    match args.output_type.as_str() {
        "tui" => {
            let tui_observer = Arc::new(TuiObserver::new()?);
            notifier.add_observer(tui_observer.clone());
            tui_observer_opt = Some(tui_observer);

        },
        "progress" => {
            notifier.add_observer(Arc::new(ProgressBarObserver::new(args.no_progress, args.pstdout)));
        },
        "empty" => {
            notifier.add_observer(Arc::new(EmptyObserver::new(args.no_progress, args.pstdout)));
        },
        _ => {
            notifier.add_observer(Arc::new(ProgressBarObserver::new(args.no_progress, args.pstdout)));
        }
    }

    let csv_logger = if let Some(csv_path) = &args.csv_output {
        let metrics_to_save = if let Some(ref metrics) = args.csv_metrics {
            CsvLogger::validate_metrics(metrics)?
        } else {
            // Default: save all metrics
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

        if args.output_type != "tui" && args.output_type != "empty" {
            println!("📊 CSV output: {}", csv_path.display());
            println!("📋 Metrics to save: {:?}", metrics_to_save);
        }

        Some(Arc::new(std::sync::Mutex::new(CsvLogger::new(csv_path.clone(), metrics_to_save)?)))
    } else {
        None
    };


    let result = evolve(
        generations,
        population_size,
        fset,
        fitness_function,
        &training,
        &validation,
        &variables,
        target_index,
        &mut rng,
        notifier,
        csv_logger,
        cores_to_use
    );


    if let Some(tui_observer) = tui_observer_opt {
        if result.is_ok() {
            // Only if evolution completed correctly, wait for user input
            tui_observer.wait_for_user_input()?;
        }
    }
    
    result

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

fn create_fitness_function(fitness_type: Option<&String>) -> Arc<dyn FitnessFunction> {
    match fitness_type.map(|s| s.as_str()) {
        Some("mae") => Arc::new(MAEFitness),
        Some("rsquared") => Arc::new(RSquaredFitness),
        Some("r2") => Arc::new(RSquaredFitness),
        Some("mse_lenght") => Arc::new(MSELengthFitness),
        Some("mse_depth") => Arc::new(MSENodesFitness),
        Some("mae_length") => Arc::new(MAELengthFitness),
        Some("r2_length_depth") => Arc::new(RSquaredLengthDepthFitness),
        Some("ac") => Arc::new(AbsCorrFitness),
        Some("ac_length") => Arc::new(AbsCorrLengthFitness),
        _ => Arc::new(MSENodesFitness),
    }
}