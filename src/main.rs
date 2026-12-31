#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use std::fs::File;
use anyhow::{Result, Context};
use clap::Parser;
use std::path::PathBuf;
use rustgp::{config::{Config, Defaults}, fit, FitInfo, header, footer, surround};
use rustgp::dataset::{ColumnRole, DatasetSummary};
use rustgp::ui::{EvolutionNotifier, ProgressBarObserver, TuiObserver};
use rustgp::utils::{b, k, v};
use crossterm::style::Stylize;
use std::sync::Arc;
use std::time::Duration;

fn parse_de_pop_size(s: &str) -> Result<usize, String> {
    let value = s.parse::<usize>().map_err(|e| e.to_string())?;

    if value < 5 {
        return Err("Population size must be greater than 4".into());
    }

    Ok(value)
}

fn parse_duration(s: &str) -> Result<Duration, String> {
    s.parse::<u64>()
        .map(Duration::from_secs)
        .map_err(|e| e.to_string())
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
    #[arg(long, help = "Fitness function type: mse, mae, r2 or ac, optionally suffixed with _length, _nodes or _depth. Also r2_length_depth, rsquared and default (default: mse_nodes)")]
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
    #[arg(long, value_parser = parse_duration, help = "Maximum execution time in seconds")]
    max_time: Option<Duration>,
    #[arg(short = 'T', long, help = "Tournament size, capped at population size (default: 7)")]
    tournament_size: Option<usize>,
    #[arg(long, help = "Crossover probability per draw (default: 0.8)")]
    cross_prob: Option<f32>,
    #[arg(long, help = "Mutation probability per draw (default: 0.17). The sum with --cross-prob must be below 1")]
    mutation_prob: Option<f32>,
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
        de_pop_size: args.de_pop_size.or(config.de_pop_size),
        de_trials: args.de_trials.or(config.de_trials),
        de_perturbation: args.de_perturbation.or(config.de_perturbation),
        de_f: args.de_f.or(config.de_f),
        de_cross_prob: args.de_cross_prob.or(config.de_cross_prob),
        max_time: args.max_time.or(config.max_time),
        tournament_size: args.tournament_size.or(config.tournament_size),
        crossover_probability: args.cross_prob.or(config.crossover_probability),
        mutation_probability: args.mutation_prob.or(config.mutation_probability),
    })

}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let config = if let Some(config_path) = &args.config {
        load_config_from_file(config_path)?
    } else {
        Config::default()
    };

    let final_config = merge_config_with_args(config, args)?;
    let output_type = final_config.output_type.as_deref().unwrap_or(Defaults::OUTPUT_TYPE);
    let no_progress = final_config.no_progress.unwrap_or(Defaults::NO_PROGRESS);
    let pstdout = final_config.pstdout.unwrap_or(Defaults::PSTDOUT);
    let mut tui = None;
    let result = fit(final_config.clone(), Some(&mut |info| {
        let mut notifier = EvolutionNotifier::new();
        match output_type {
            "tui" => {
                let observer = Arc::new(TuiObserver::new()?);
                notifier.add_observer(observer.clone());
                tui = Some(observer);
            }
            "empty" => {}
            _ => {
                print_summary(&final_config, info);
                notifier.add_observer(Arc::new(ProgressBarObserver::new(no_progress, pstdout)));
            }
        }
        Ok(notifier)
    }))?;
    if let Some(result_path) = final_config.result {
        serde_json::to_writer_pretty(File::create(result_path)?, &result)?;
    }
    if let Some(observer) = tui {
        observer.wait_for_user_input()?;
    }
    Ok(())
}

fn print_dataset_summary(summary: &DatasetSummary) {
    println!("{}", surround!("Dataset Statistics".yellow().bold()));
    if let Some(columns) = &summary.columns {
        println!("{}", surround!(k("  Detected columns:")));
        for (i, column) in columns.iter().enumerate() {
            let marker = match column.role {
                ColumnRole::Variable => " (variable)",
                ColumnRole::Target => " (target)",
                ColumnRole::Ignored => " (ignored)",
            };
            let index = format!("    [{i}]");
            println!("{}", surround!(b(&index), column.name.as_str().white(), b(marker)));
        }
    }
    let loaded = format!("  Loaded {} records with {} variables", summary.records, summary.variable_count);
    println!("{}", surround!(loaded.green()));
}

fn print_summary(final_config: &Config, info: FitInfo<'_>) {
    let FitInfo { params, separator, dataset_summary, range, validation: vrange,
        metrics, cores: cores_to_use, seed, cache_size } = info;
    let available_cores = num_cpus::get();
    let dataset = final_config.dataset.as_ref().unwrap();
    let target = final_config.target.unwrap();
    let header = final_config.header.unwrap_or(Defaults::HEADER);
    let fset_output = match &params.fset {
        Some(set) => surround!(k("Custom function set:"), v(format!("{:?}", set))),
        None => surround!(k("Function set:"), b("complete (default)")),
    };
    println!("{}", b(&header!("rustgp - symbolic regression made in rust")));
    println!("{}", surround!(&b("")));
    println!("{}", surround!("Cache size".dark_magenta(), v("-".to_string()), v(cache_size.to_string())));
    #[cfg(feature = "simd")]
    println!("{}", surround!(k("SIMD optimization:"), v("enabled".to_string())));
    println!("{}", surround!(k("Available cores:"), v(available_cores.to_string())));
    println!("{}", surround!(k("Cores used:"), v(cores_to_use.to_string())));
    println!("{}", fset_output);
    println!("{}", surround!(k("Reading file:"), v(dataset.display().to_string())));
    println!("{}", surround!(&b("")));
    print_dataset_summary(dataset_summary);
    let separator_str = match separator {
        '\t' => "TAB".to_string(),
        ',' => "COMMA".to_string(),
        _ => format!("'{}'", separator)
    };
    println!("{}", surround!(k("  Separator:"), v(separator_str.clone())));
    println!("{}", surround!(k("  Header:"), if header { "yes".white() } else { "no".dark_grey() }));
    println!("{}", surround!(k("  Variable columns:"), v(params.variables.indices.len().to_string())));
    println!("{}", surround!(k("  Target column:"), v(target.to_string())));
    println!("{}", surround!(&b("")));

    println!(
        "{}",
        surround!(
            k("  Training rows:"),
            v((range[1] - range[0] + 1).to_string()),
            format!("(range: {}-{})", range[0], range[1]).dark_grey()
        )
    );
    println!(
        "{}",
        surround!(
            k("  Validation rows:"),
            v((vrange[1] - vrange[0] + 1).to_string()),
            format!("(range: {}-{})", vrange[0], vrange[1]).dark_grey()
        )
    );
    println!("{}", surround!(&b("")));

    println!("{}", surround!("Configuration".yellow().bold()));
    println!("{}", surround!(k("  Seed used:"), v(seed.to_string())));
    println!("{}", surround!(k("  Population size:"), v(params.population_size.to_string())));
    println!("{}", surround!(k("  Generations:"), v(params.generations.to_string())));
    println!("{}", surround!(k("  Initial min depth:"), v(params.init_min_depth.to_string())));
    println!("{}", surround!(k("  Initial max depth:"), v(params.init_max_depth.to_string())));
    println!("{}", surround!(k("  Max depth:"), v(params.max_depth.to_string())));
    println!("{}", surround!(k("  Tournament size:"), v(params.tournament_size.to_string())));
    println!("{}", surround!(k("  Crossover probability:"), v(params.crossover_probability.to_string())));
    println!("{}", surround!(k("  Mutation probability:"), v(params.mutation_probability.to_string())));
    println!("{}", surround!(k("  Depth wise sampling:"), if params.depth_wise_sampling { "enabled".green() } else { "disabled".dark_grey() }));
    println!("{}", surround!(k("  Linear scaling:"), if params.linear_scaling { "enabled".green() } else { "disabled".dark_grey() }));
    println!("{}", surround!(k("  Log step:"), v(params.generation_logging_step.to_string())));
    println!("{}", surround!(k("  Simplification:"), if params.simplify { "enabled".green() } else { "disabled".dark_grey() }));
    println!("{}", surround!(k("  Age limit:"), if params.age_limit > 0 { params.age_limit.to_string().white() } else { "none".to_string().dark_grey() }));
    println!("{}", surround!(k("  Constant optimization:"), if params.optimize_constants { "enabled".green() } else { "disabled".dark_grey() }));
    if params.optimize_constants {
        println!("{}", surround!(k("    Optimization probability:"), v(params.optimize_probability.to_string())));
        println!("{}", surround!(k("    DE population size:"), v(params.de_config.pop_size.to_string())));
        println!("{}", surround!(k("    DE trials:"), v(params.de_config.trials.to_string())));
        println!("{}", surround!(k("    DE initial perturbation:"), v(params.de_config.perturbation.to_string())));
        println!("{}", surround!(k("    DE differential weight:"), v(params.de_config.f.to_string())));
        println!("{}", surround!(k("    DE crossover probability:"), v(params.de_config.cross_prob.to_string())));
    }
    let csv_path = final_config.csv_output.as_ref()
        .map(|p| p.display().to_string().white())
        .unwrap_or_else(|| "none".to_string().dark_grey());
    println!("{}", surround!("Output".yellow().bold()));
    if let Some(result_path) = final_config.result.as_ref() {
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

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn target_and_tournament_have_distinct_flags() {
        let args = Args::try_parse_from([
            "rustgp", "-t", "2", "-T", "3", "--cross-prob", "0.5", "--mutation-prob", "0.25",
        ]).unwrap();
        let config = merge_config_with_args(Config::default(), args).unwrap();
        assert_eq!(config.target, Some(2));
        assert_eq!(config.tournament_size, Some(3));
        assert_eq!(config.crossover_probability, Some(0.5));
        assert_eq!(config.mutation_probability, Some(0.25));
    }
}
