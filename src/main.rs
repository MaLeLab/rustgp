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
#[command(about = "Genetic Programming per Symbolic Regression")]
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
    #[arg(short = 'c', long, help = "Numero di core da utilizzare (default: tutti disponibili)")]
    cores: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(short = 'r' , long, value_delimiter = ':', help = "Range di valori per le righe di training (default: tutti)")]
    range: Option<Vec<usize>>,
    #[arg(short = 'w', long, value_delimiter = ':', help = "Valori di validazione (default: tutti)")]
    validation: Option<Vec<usize>>,
    #[arg(short = 'f', long, value_delimiter = ',', help = "Function set personalizzato (es: sum,mul,sin,cos)")]
    fset: Option<Vec<String>>,
    #[arg(long, help = "Tipo di fitness function (default, mae, rsquared,mse_length,mae_length,r2_length_depth, ...)")]
    fitness: Option<String>,
    #[arg(long, help = "Mostra progress bar su stdout invece di stderr")]
    pstdout: bool,
    #[arg(long, help = "Nasconde le progress bar completamente")]
    no_progress: bool,
    #[arg(long, help = "Dimensione cache  (default: 10000)", default_value_t = 10000)]
    cache_size: usize,
    #[arg(long, help = "Tipo di output: progress, tui", default_value = "progress")]
    output_type: String,
    #[arg(long, help = "File CSV dove salvare le metriche")]
    csv_output: Option<PathBuf>,
    #[arg(long, value_delimiter = ',', help = "Metriche da salvare (best_fitness,diversity,training_fitness,validation_fitness,generation_time,cache_hit_ratio,best_individual)")]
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
        return Err(Box::from(anyhow::anyhow!("Devi specificare almeno una colonna variabile con --variables")));
    }
    initialize_cache(args.cache_size)?;
    if args.output_type != "tui" {
        #[cfg(all(feature = "vectorized", not(feature = "compiled")))]
        println!("🔢 Modalità vettorizzata attivata!");

        #[cfg(all(feature = "compiled", not(feature = "vectorized")))]
        println!("🚀 Modalità compilata attivata!");

        #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
        println!("🐌 Modalità scalare attivata!");

        #[cfg(feature = "float32")]
        println!("📏 Precisione a 32bit");
        println!("💾 Cache inizializzata - {}", args.cache_size);
    }


    let no_progress = args.no_progress;
    let pstdout = args.pstdout;

    let fset = match &args.fset {
        Some(fset_strings) => {
            let parsed_fset = parse_function_set(fset_strings)?;
            if args.output_type != "tui" {
                println!("🔧 Function set personalizzato: {:?}", parsed_fset);
            }

            Some(parsed_fset)
        },
        None => {
            if args.output_type != "tui" {
                println!("🔧 Function set: completo (default)");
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
        .context("Errore nella configurazione del thread pool")?;
    

    let separator = args.separator.unwrap_or_else(|| detect_separator(&args.dataset));

    if args.output_type != "tui" {
        println!("🖥️  Core disponibili: {}", available_cores);
        println!("⚡ Core utilizzati: {}", cores_to_use);
        println!("📂 Lettura file: {}", args.dataset.display());
        println!("🔧 Separatore: {}", match separator {
            '\t' => "TAB".to_string(),
            ',' => "COMMA".to_string(),
            _ => format!("'{}'", separator)
        });
        println!("📋 Header: {}", if args.header { "sì" } else { "no" });
        println!("📊 Colonne variabili: {:?}", args.variables);
        println!("🎯 Colonna target: {}", args.target);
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
        return Err(Box::from(anyhow::anyhow!("Range di valori non valido")));   
    }
    if vrange[0] > vrange[1] || vrange[1] >= data.len() || vrange.len() != 2 {
        return Err(Box::from(anyhow::anyhow!("Range di validazione non valido")));
    }
    let training = data[range[0]..range[1]].to_vec();
    let validation = data[vrange[0]..vrange[1]].to_vec();
    

    let seed = args.seed.unwrap_or_else(|| {
        let random_seed = 12345u64; // Usa un seed fisso se non specificato
        if args.output_type != "tui" {
            println!("🎲 Seed fisso (non specificato): {}", random_seed);
        }
        random_seed
    });

    let mut rng = StdRng::seed_from_u64(seed);
    
    let variables = Variables {
        indices: (0..args.variables.len()).collect(),
        names: variable_names,
    };
    let target_index = args.variables.len();
    if args.output_type != "tui" {
        println!("📊 Righe di training: {}", training.len());
        println!("📚 Addestramento da {} a {}", range[0], range[1]);
        println!("📊 Righe di validazione: {}", validation.len());
        println!("👌 Validazione da {} a {}", vrange[0], vrange[1]);
        println!("🎲 Seed utilizzato: {}", seed);
        println!("\n🧬 === GENETIC PROGRAMMING - SYMBOLIC REGRESSION ===");
        println!("👥 Dimensione popolazione: {}", population_size);
        println!("🔄 Generazioni: {}", generations);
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
        _ => {
            notifier.add_observer(Arc::new(ProgressBarObserver::new(args.no_progress, args.pstdout)));
        }
    }

    let csv_logger = if let Some(csv_path) = &args.csv_output {
        let metrics_to_save = if let Some(ref metrics) = args.csv_metrics {
            CsvLogger::validate_metrics(metrics)?
        } else {
            // Default: salva tutte le metriche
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

        if args.output_type != "tui" {
            println!("📊 CSV output: {}", csv_path.display());
            println!("📋 Metriche da salvare: {:?}", metrics_to_save);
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
        csv_logger
    );


    if let Some(tui_observer) = tui_observer_opt {
        if result.is_ok() {
            // Solo se l'evoluzione è terminata correttamente, attendiamo l'input dell'utente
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
            _ => return Err(Box::from(anyhow::anyhow!("Funzione non riconosciuta: {}", func_name))),
        };

        if !function_set.contains(&node_type) {
            function_set.push(node_type);
        }
    }

    if function_set.is_empty() {
        return Err(Box::from(anyhow::anyhow!("Il function set non può essere vuoto")));
    }

    Ok(function_set)
}

fn create_fitness_function(fitness_type: Option<&String>) -> Arc<dyn FitnessFunction> {
    match fitness_type.map(|s| s.as_str()) {
        Some("mae") => Arc::new(MAEFitness),
        Some("rsquared") => Arc::new(RSquaredFitness),
        Some("r2") => Arc::new(RSquaredFitness),
        Some("mse_lenght") => Arc::new(MSELengthFitness),
        Some("mae_length") => Arc::new(MAELengthFitness),
        Some("r2_length_depth") => Arc::new(RSquaredLengthDepthFitness),
        _ => Arc::new(MSEFitness),
    }
}

