#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

mod nodes;
mod operations;
mod dataset;
mod fitness;
mod evolution;
mod ui;
mod utils;
mod logger;
mod config;
mod result;
mod linear;
mod optimization;

use anyhow::{Result, Context};
use nodes::{Node, NodeType};
use operations::{Variables};
use fitness::*;
use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;
use crossterm::style::Stylize;
use dataset::{detect_separator, read_data_file};
use rand::rngs::StdRng;
use rand::SeedableRng;
use evolution::evolve;
use nodes::initialize_cache;
use ui::*;
use logger::CsvLogger;
use crate::config::{Config, Defaults, DifferentialEvolutionConfig, EvolutionParams};
use crate::utils::{b, k, v};

fn parse_de_pop_size(s: &str) -> Result<usize, String> {
    let value = s.parse::<usize>().map_err(|e| e.to_string())?;

    if value < 5 {
        return Err("Population size must be greater than 4".into());
    }

    Ok(value)
}

#[derive(Parser)]
#[command(name = "genetic_programming")]
#[command(about = "Genetic Programming for Symbolic Regression")]
struct Args {
    #[arg(short = 'C', long, help = "Path to TOML configuration file")]
    config: Option<PathBuf>,
    #[arg(short, long)]
    dataset: Option<PathBuf>,
    #[arg(short = 'v', long, value_delimiter = ',')]
    variables: Vec<usize>,
    #[arg(short, long)]
    target: Option<usize>,
    #[arg(short = 'H', long)]
    header: bool,
    #[arg(short, long)]
    separator: Option<char>,
    #[arg(short = 'p', long)]
    pop: Option<usize>,
    #[arg(short = 'g', long)]
    generations: Option<usize>,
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
    #[arg(long, help = "Fitness function type: default, mse, mae, rsquared, r2, mse_length, mse_depth, mae_length, r2_length_depth, ac, ac_length (default: mse_depth)")]
    fitness: Option<String>,
    #[arg(long, value_delimiter = ',', help = "Validation metrics, comma-separated; same values accepted by --fitness (default: mse)")]
    val_metrics: Option<Vec<String>>,
    #[arg(long, help = "Show progress bar on stdout instead of stderr")]
    pstdout: bool,
    #[arg(long, help = "Hide progress bars completely")]
    no_progress: bool,
    #[arg(long, help = "Tells how often to log generation info (default: 1, every generation)")]
    generation_logging_step: Option<usize>,
    #[arg(long, help = "Cache size (default: 10000)")]
    cache_size: Option<usize>,
    #[arg(long, help = "JSON file where to save results (best individual at the end of evolution)")]
    result: Option<PathBuf>,
    #[arg(long, help = "Output type: progress, tui")]
    output_type: Option<String>,
    #[arg(long, help = "CSV file where to save metrics")]
    csv_output: Option<PathBuf>,
    #[arg(long, value_delimiter = ',', help = "Metrics to save (best_fitness,diversity,training_fitness,validation_fitness,generation_time,cache_hit_ratio,best_individual)")]
    csv_metrics: Option<Vec<String>>,
    #[arg(long, help = "Enable simplification during evolution (default: false)")]
    simplify: bool,
    #[arg(long, help = "Set maximum age for individuals (default: -1, disabled")]
    age_limit: Option<i16>,
    #[arg(long, help = "Set minimum initial depth (default: 2)")]
    init_min_depth: Option<usize>,
    #[arg(long, help = "Set maximum initial depth (default: 5)")]
    init_max_depth: Option<usize>,
    #[arg(long, help = "Set maximum acceptable depth (default: 15)")]
    max_depth: Option<usize>,
    #[arg(long, help = "Enable uniform depth node sampling (default: false)")]
    depth_wise_sampling: bool,
    #[arg(long, help = "Enable linear scaling (default: false)")]
    linear_scaling: bool,
    #[arg(long, help = "Enable constant optimization (default: false)")]
    optimize_constants: bool,
    #[arg(long, help = "Probability of constant optimization (default: 0.14159)")]
    optimize_probability: Option<f32>,
    #[arg(long, value_parser = parse_de_pop_size, help = "Population size for DE constant optimization (default: 5, must be greater than 4)")]
    de_pop_size: Option<usize>,
    #[arg(long, help = "Number of new individuals for DE constant optimization (default: 15)")]
    de_trials: Option<usize>,
    #[arg(long, help = "Perturbation factor for DE constant optimization (default: 0.8)")]
    de_perturbation: Option<f32>,
    #[arg(long, help = "Differential weight for DE constant optimization (default: 0.8)")]
    de_f: Option<f32>,
    #[arg(long, help = "Cross probability for DE constant optimization (default: 0.5)")]
    de_cross_prob: Option<f32>,
}



fn load_config_from_file(path: &PathBuf) -> Result<Config> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read config file: {}", path.display()))?;

    let config: Config = toml::from_str(&content)
        .with_context(|| format!("Failed to parse TOML config file: {}", path.display()))?;

    Ok(config)
}

fn merge_config_with_args(config: Config, args: Args) -> Result<Config> {
    Ok(Config {
        dataset: args.dataset.or(config.dataset),
        variables: if !args.variables.is_empty() { Some(args.variables) } else { config.variables },
        target: args.target.or(config.target),
        header: Some(args.header || config.header.unwrap_or(false)),
        separator: args.separator.or(config.separator),
        pop: args.pop.or(config.pop),
        generations: args.generations.or(config.generations),
        cores: args.cores.or(config.cores),
        seed: args.seed.or(config.seed),
        range: args.range.or(config.range),
        validation: args.validation.or(config.validation),
        fset: args.fset.or(config.fset),
        fitness: args.fitness.or(config.fitness),
        val_metrics: args.val_metrics.or(config.val_metrics),
        pstdout: Some(args.pstdout || config.pstdout.unwrap_or(false)),
        no_progress: Some(args.no_progress || config.no_progress.unwrap_or(false)),
        generation_logging_step: args.generation_logging_step.or(config.generation_logging_step),
        cache_size: args.cache_size.or(config.cache_size),
        result: args.result.or(config.result),
        output_type: args.output_type.or(config.output_type),
        csv_output: args.csv_output.or(config.csv_output),
        csv_metrics: args.csv_metrics.or(config.csv_metrics),
        simplify: Some(args.simplify || config.simplify.unwrap_or(false)),
        age_limit: args.age_limit.or(config.age_limit),
        init_min_depth: args.init_min_depth.or(config.init_min_depth),
        init_max_depth: args.init_max_depth.or(config.init_max_depth),
        max_depth: args.max_depth.or(config.max_depth),
        depth_wise_sampling: Some(args.depth_wise_sampling || config.depth_wise_sampling.unwrap_or(false)),
        linear_scaling: Some(args.linear_scaling || config.linear_scaling.unwrap_or(false)),
        optimize_constants: Some(args.optimize_constants || config.optimize_constants.unwrap_or(false)),
        optimize_probability: args.optimize_probability.or(config.optimize_probability),
        de_pop_size: args.de_pop_size.or(Some(Defaults::DE_POP_SIZE)),
        de_trials: args.de_trials.or(Some(Defaults::DE_TRIALS)),
        de_perturbation: args.de_perturbation.or(Some(Defaults::DE_PERTURBATION)),
        de_f: args.de_f.or(Some(Defaults::DE_F)),
        de_cross_prob: args.de_cross_prob.or(Some(Defaults::DE_CROSS_PROB)),
    })

}


#[derive(Clone, Copy)]
struct Coefficients {
    a: f32,
    b: f32
}

#[derive(Clone)]
struct Individual {
    tree: Node,
    fitness: Option<Vec<f32>>,
    ttl: i16,
    coefficients: Option<Coefficients>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let config = if let Some(config_path) = &args.config {
        load_config_from_file(config_path)?
    } else {
        Config::default()
    };

    let final_config = merge_config_with_args(config, args)?;

    let dataset = final_config.dataset
        .ok_or_else(|| anyhow::anyhow!("Dataset path is required (specify with --dataset or in config file)"))?;

    let variables = final_config.variables
        .ok_or_else(|| anyhow::anyhow!("Variables must be specified (use --variables or specify in config file)"))?;

    if variables.is_empty() {
        return Err(Box::from(anyhow::anyhow!("You must specify at least one variable column")));
    }

    let target = final_config.target
        .ok_or_else(|| anyhow::anyhow!("Target column is required (specify with --target or in config file)"))?;

    let header = final_config.header.unwrap_or(Defaults::HEADER);
    let pop = final_config.pop.unwrap_or(Defaults::POP);
    let generations = final_config.generations.unwrap_or(Defaults::GENERATIONS);
    let generation_logging_step = final_config.generation_logging_step.unwrap_or(Defaults::GENERATION_LOGGING_STEP);
    let cache_size = final_config.cache_size.unwrap_or(Defaults::CACHE_SIZE);
    let output_type = final_config.output_type.unwrap_or_else(|| Defaults::OUTPUT_TYPE.to_string());
    let no_progress = final_config.no_progress.unwrap_or(Defaults::NO_PROGRESS);
    let pstdout = final_config.pstdout.unwrap_or(Defaults::PSTDOUT);
    let age_limit = final_config.age_limit.unwrap_or(Defaults::AGE);
    let init_min_depth = final_config.init_min_depth.unwrap_or(Defaults::INIT_MIN_DEPTH);
    let init_max_depth = final_config.init_max_depth.unwrap_or(Defaults::INIT_MAX_DEPTH);
    let max_depth = final_config.max_depth.unwrap_or(Defaults::MAX_DEPTH);
    let depth_wise_sampling = final_config.depth_wise_sampling.unwrap_or(Defaults::DEPTH_WISE_SAMPLING);
    let linear_scaling = final_config.linear_scaling.unwrap_or(Defaults::LINEAR_SCALING);
    let optimize_constants = final_config.optimize_constants.unwrap_or(Defaults::OPTIMIZE_CONSTANTS);
    let optimize_probability = final_config.optimize_probability.unwrap_or(Defaults::OPTIMIZE_PROBABILITY);
    let de_pop_size = final_config.de_pop_size.unwrap_or(Defaults::DE_POP_SIZE);
    let de_trials = final_config.de_trials.unwrap_or(Defaults::DE_TRIALS);
    let de_perturbation = final_config.de_perturbation.unwrap_or(Defaults::DE_PERTURBATION);
    let de_f = final_config.de_f.unwrap_or(Defaults::DE_F);
    let de_cross_prob = final_config.de_cross_prob.unwrap_or(Defaults::DE_CROSS_PROB);

    initialize_cache(cache_size)?;

    let mut fset_output = surround!(k("Function set:"), b("complete (default)"));
    let fset = match &final_config.fset {
        Some(fset_strings) => {
            let parsed_fset = parse_function_set(fset_strings)?;
            if output_type != "tui" && output_type != "empty" {
                let ptset = format!("{:?}", parsed_fset);
                fset_output = surround!(k("Custom function set:"), v(ptset.clone()));
            }
            Some(parsed_fset)
        },
        None => None
    };

    let fitness_function = create_fitness_function(final_config.fitness.as_ref())?;
    let default_metrics_strings = vec!["mse".to_string()];
    let val_metrics_strings = final_config.val_metrics.as_ref().unwrap_or(&default_metrics_strings);
    let mut val_metrics: Vec<Arc<dyn FitnessFunction>> = Vec::with_capacity(val_metrics_strings.len());
    for metric_name in val_metrics_strings {
        let metric_function = create_fitness_function(Some(metric_name))?;
        val_metrics.push(metric_function);
    }

    let available_cores = num_cpus::get();
    let cores_to_use = match final_config.cores {
        Some(requested) => requested.min(available_cores),
        None => available_cores,
    };

    rayon::ThreadPoolBuilder::new()
        .num_threads(cores_to_use)
        .build_global()
        .context("Error in thread pool configuration")?;


    let separator = final_config.separator.unwrap_or_else(|| detect_separator(&dataset));


    let (data, variable_names, output_dataset) = read_data_file(
        &dataset,
        separator,
        header,
        &variables,
        target
    )?;

    let population_size = pop;
    let range = final_config.range.unwrap_or_else(|| vec![0, data.len()-1]);
    let vrange = final_config.validation.unwrap_or_else(|| vec![0, data.len()-1]);

    if range[0] > range[1] || range[1] >= data.len() || range.len() != 2 {
        return Err(Box::from(anyhow::anyhow!("Invalid value range")));
    }
    if vrange[0] > vrange[1] || vrange[1] >= data.len() || vrange.len() != 2 {
        return Err(Box::from(anyhow::anyhow!("Invalid validation range")));
    }
    let training = data[range[0]..=range[1]].to_vec();
    let validation = data[vrange[0]..=vrange[1]].to_vec();


    let seed = final_config.seed.unwrap_or_else(|| {
        let random_seed = 12345u64;
        random_seed
    });

    let mut rng = StdRng::seed_from_u64(seed);

    let variables_obj = Variables {
        indices: (0..variables.len()).collect(),
        names: variable_names,
    };
    let target_index = variables.len();
    let simplify = final_config.simplify.unwrap_or(false);
    let de_config = DifferentialEvolutionConfig {
        pop_size: de_pop_size,
        trials: de_trials,
        perturbation: de_perturbation,
        f: de_f,
        cross_prob: de_cross_prob,
    };

    let mut metrics:Vec<String> = Vec::new();
    let result_path = final_config.result;
    let csv_logger = if let Some(csv_path) = &final_config.csv_output {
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

        if output_type != "tui" && output_type != "empty" {
            println!("📊 CSV output: {}", csv_path.display());
            println!("📋 Metrics to save: {:?}", metrics_to_save);
        }

        metrics = metrics_to_save.clone();
        Some(Arc::new(std::sync::Mutex::new(CsvLogger::new(csv_path.clone(), metrics_to_save)?)))
    } else {
        None
    };

    if output_type != "tui" && output_type != "empty" {

        println!("{}", b(&header!("rustgp - symbolic regression made in rust")));
        println!("{}", surround!(&b("")));

        println!("{}", surround!("Cache initialized".dark_magenta(), v("-".to_string()), v(cache_size.to_string())));
        #[cfg(feature = "simd")]
        println!("{}", surround!(k("SIMD optimization:"), v("enabled".to_string())));
        println!("{}", surround!(k("Available cores:"), v(available_cores.to_string())));
        println!("{}", surround!(k("Cores used:"), v(cores_to_use.to_string())));
        println!("{}", fset_output);
        println!("{}", surround!(k("Reading file:"), v(dataset.display().to_string())));
        println!("{}", surround!(&b("")));
        println!("{}", output_dataset);

        let separator_str = match separator {
            '\t' => "TAB".to_string(),
            ',' => "COMMA".to_string(),
            _ => format!("'{}'", separator)
        };

        println!("{}", surround!(k("  Separator:"), v(separator_str.clone())));
        println!("{}", surround!(k("  Header:"), if header { "yes".white() } else { "no".dark_grey() }));
        //println!("{}", surround!(k("  Variable columns:"), v(format!("{:?}", variables))));
        println!("{}", surround!(k("  Variable columns:"), v(variables.len().to_string())));
        println!("{}", surround!(k("  Target column:"), v(target.to_string())));

        println!("{}", surround!(&b("")));
        // Sezione Dataset
        println!(
            "{}",
            surround!(
                k("  Training rows:"),
                v(training.len().to_string()),
                format!("(range: {}-{})", range[0], range[1]).dark_grey()
            )
        );
        println!(
            "{}",
            surround!(
                k("  Validation rows:"),
                v(validation.len().to_string()),
                format!("(range: {}-{})", vrange[0], vrange[1]).dark_grey()
            )
        );

        println!("{}", surround!(&b("")));

        // Sezione Configurazione
        println!("{}", surround!("Configuration".yellow().bold()));
        println!("{}", surround!(k("  Seed used:"), v(seed.to_string())));
        println!("{}", surround!(k("  Population size:"), v(population_size.to_string())));
        println!("{}", surround!(k("  Generations:"), v(generations.to_string())));
        println!("{}", surround!(k("  Initial min depth:"), v(init_min_depth.to_string())));
        println!("{}", surround!(k("  Initial max depth:"), v(init_max_depth.to_string())));
        println!("{}", surround!(k("  Max depth:"), v(max_depth.to_string())));
        println!("{}", surround!(k("  Depth wise sampling:"), if depth_wise_sampling { "enabled".green() } else { "disabled".dark_grey() }));
        println!("{}", surround!(k("  Linear scaling:"), if linear_scaling { "enabled".green() } else { "disabled".dark_grey() }));
        println!("{}", surround!(k("  Log step:"), v(generation_logging_step.to_string())));
        println!("{}", surround!(k("  Simplification:"), if simplify { "enabled".green() } else { "disabled".dark_grey() }));
        println!("{}", surround!(k("  Age limit:"), if age_limit > 0 { age_limit.to_string().white() } else { "none".to_string().dark_grey() }));
        println!("{}", surround!(k("  Constant optimization:"), if optimize_constants { "enabled".green() } else { "disabled".dark_grey() }));
        if optimize_constants {
            println!("{}", surround!(k("    Optimization probability:"), v(optimize_probability.to_string())));
            println!("{}", surround!(k("    DE population size:"), v(de_pop_size.to_string())));
            println!("{}", surround!(k("    DE trials:"), v(de_trials.to_string())));
            println!("{}", surround!(k("    DE initial perturbation:"), v(de_perturbation.to_string())));
            println!("{}", surround!(k("    DE crossover probability:"), v(de_cross_prob.to_string())));
        }
        
        let csv_path = final_config.csv_output.as_ref()
            .map(|p| p.display().to_string().white())
            .unwrap_or_else(|| "none".to_string().dark_grey());

        println!("{}", surround!("Output".yellow().bold()));
        if let Some(result_path) = result_path.as_ref() {
            println!("{}",surround!(k("   Result output:"), v(result_path.display().to_string())));
        }
        println!("{}",surround!(k("   CSV output:"), csv_path));
        if let Some((first, rest)) = metrics.split_first(){
            println!("{}",surround!(k("   Metrics to save:"), v(first.clone())));
            for metric in rest {
                println!("{}",surround!(k("                   "), v(metric.clone())));
            }
        }

        println!("{}", b(&footer!()));
        println!();
    }

    let mut notifier = EvolutionNotifier::new();
    let mut tui_observer_opt = None;
    match output_type.as_str() {
        "tui" => {
            let tui_observer = Arc::new(TuiObserver::new()?);
            notifier.add_observer(tui_observer.clone());
            tui_observer_opt = Some(tui_observer);
        },
        "progress" => {
            notifier.add_observer(Arc::new(ProgressBarObserver::new(no_progress, pstdout)));
        },
        "empty" => {
            notifier.add_observer(Arc::new(EmptyObserver::new(no_progress, pstdout)));
        },
        _ => {
            notifier.add_observer(Arc::new(ProgressBarObserver::new(no_progress, pstdout)));
        }
    }

    let evolution_params = EvolutionParams {
        generations,
        population_size: pop,
        seed,
        fset,
        fitness_function,
        val_metrics,
        training,
        validation,
        variables: variables_obj,
        target_index,
        notifier,
        result_path,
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
    };

    let result = evolve(evolution_params, &mut rng);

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
    "default", "mse", "mae", "rsquared", "r2", "mse_length", "mse_depth",
    "mae_length", "r2_length_depth", "ac", "ac_length",
];

fn create_fitness_function(fitness_type: Option<&String>) -> Result<Arc<dyn FitnessFunction>, Box<dyn std::error::Error>> {
    let fitness_function: Arc<dyn FitnessFunction> = match fitness_type.map(|s| s.to_lowercase()).as_deref() {
        None | Some("default") | Some("mse_depth") => Arc::new(MSENodesFitness),
        Some("mae") => Arc::new(MAEFitness),
        Some("mse") => Arc::new(MSEFitness),
        Some("rsquared") | Some("r2") => Arc::new(RSquaredFitness),
        Some("mse_length") => Arc::new(MSELengthFitness),
        Some("mae_length") => Arc::new(MAELengthFitness),
        Some("r2_length_depth") => Arc::new(RSquaredLengthDepthFitness),
        Some("ac") => Arc::new(AbsCorrFitness),
        Some("ac_length") => Arc::new(AbsCorrLengthFitness),
        Some(other) => return Err(Box::from(anyhow::anyhow!(
            "Unrecognized fitness function: {}. Valid values for --fitness and --val-metrics: {}",
            other,
            FITNESS_NAMES.join(", ")
        ))),
    };

    Ok(fitness_function)
}
