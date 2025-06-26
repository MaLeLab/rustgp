mod nodes;
mod evo;
mod dataset;
mod fitness;

use std::collections::HashSet;
use std::ops::Deref;
use anyhow::{Result, Context};
use rand::prelude::*;
use nodes::{Node, ScalarEval, VectorizedEval, EvaluationContext, NodeType, get_cache_hit_ratio, dominates};
use evo::{crossover, mutate, ramped_half_and_half, Variables};
use fitness::*;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::time::Instant;
use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "vectorized")]
use ndarray::{Array2, ArrayView2};
use dataset::{detect_separator, read_data_file};
use rayon::prelude::*;
#[cfg(feature = "vectorized")]
use crate::nodes::vectorized::vectorize_data;
use rand::rngs::StdRng;
use rand::SeedableRng;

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
    #[arg(long, help = "Tipo di fitness function (default, mae, rsquared)")]
    fitness: Option<String>,
    #[arg(long, help = "Mostra progress bar su stdout invece di stderr")]
    pstdout: bool,
    #[arg(long, help = "Nasconde le progress bar completamente")]
    no_progress: bool,

}

#[derive(Clone)]
struct Individual {
    tree: Node,
    fitness: Option<Vec<f64>>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "vectorized")]
    println!("🚀 Modalità vettorizzata attivata!");

    #[cfg(not(feature = "vectorized"))]
    println!("📊 Modalità standard attivata");

    let args = Args::parse();
    
    if args.variables.is_empty() {
        return Err(Box::from(anyhow::anyhow!("Devi specificare almeno una colonna variabile con --variables")));
    }

    let fset = match &args.fset {
        Some(fset_strings) => {
            let parsed_fset = parse_function_set(fset_strings)?;
            println!("🔧 Function set personalizzato: {:?}", parsed_fset);
            Some(parsed_fset)
        },
        None => {
            println!("🔧 Function set: completo (default)");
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

    println!("🖥️  Core disponibili: {}", available_cores);
    println!("⚡ Core utilizzati: {}", cores_to_use);

    let separator = args.separator.unwrap_or_else(|| detect_separator(&args.dataset));
    
    println!("📂 Lettura file: {}", args.dataset.display());
    println!("🔧 Separatore: {}", match separator {
        '\t' => "TAB".to_string(),
        ',' => "COMMA".to_string(),
        _ => format!("'{}'", separator)
    });
    println!("📋 Header: {}", if args.header { "sì" } else { "no" });
    println!("📊 Colonne variabili: {:?}", args.variables);
    println!("🎯 Colonna target: {}", args.target);
    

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

    println!("📊 Righe di training: {}", training.len());
    println!("📚 Addestramento da {} a {}", range[0], range[1]);
    println!("📊 Righe di validazione: {}", validation.len());
    println!("👌 Validazione da {} a {}", vrange[0], vrange[1]);
    let start_time = Instant::now();

    let seed = args.seed.unwrap_or_else(|| {
        let random_seed = 12345u64; // Usa un seed fisso se non specificato
        println!("🎲 Seed fisso (non specificato): {}", random_seed);
        random_seed
    });

    println!("🎲 Seed utilizzato: {}", seed);

    let mut rng = StdRng::seed_from_u64(seed);
    
    let variables = Variables {
        indices: (0..args.variables.len()).collect(),
        names: variable_names,
    };
    let target_index = args.variables.len();

    println!("\n🧬 === GENETIC PROGRAMMING - SYMBOLIC REGRESSION ===");
    println!("👥 Dimensione popolazione: {}", population_size);
    println!("🔄 Generazioni: {}", generations);
    
    let init_pb = ProgressBar::new(population_size as u64);
    init_pb.set_draw_target(create_draw_target(args.no_progress, args.pstdout));
    init_pb.set_style(
        ProgressStyle::with_template(
            "🔬 Creazione popolazione: [{bar:30.cyan/blue}] {pos}/{len} individui ({eta})"
        )?
        .progress_chars("█▉▊▋▌▍▎▏ ")
    );

    #[cfg(feature = "vectorized")]
    let (vect_data, target_vec) = {
        let vect_data = vectorize_data(&training)?;
        let target = training.iter().map(|row| row[target_index]).collect::<Vec<f64>>();
        (vect_data, target)
    };
    #[cfg(feature = "vectorized")]
    let (vect_validation, target_validation_vec) = {
        let vect_validation = vectorize_data(&validation)?;
        let target = validation.iter().map(|row| row[target_index]).collect::<Vec<f64>>();
        (vect_validation, target)
    };
    let mut population: Vec<Individual> = Vec::new();
    let mut seen_hashes: HashSet<u64> = HashSet::new();
    let mut n = 0;

    while population.len() < population_size {
        let mut candidates: Vec<Node> = Vec::with_capacity(population_size);
        let mut tobe :Vec<Individual> = Vec::new();
        for _ in 0..population_size {
            let individual = ramped_half_and_half(&mut rng, 2, 5, &variables, fset.as_deref());
            candidates.push(individual);
        }
        for candidate in candidates {
            if population.len() + tobe.len()>= population_size {
                break;
            }

            let hash = candidate.calculate_hash();
            if !seen_hashes.contains(&hash) {
                seen_hashes.insert(hash);
                tobe.push(Individual {
                    tree: candidate,
                    fitness: None,
                });
            }
        }

        tobe.par_iter_mut().for_each(|ind| {
            let individual = &ind.tree;
            #[cfg(not(feature = "vectorized"))]
            let fitness = evaluate_individual(individual, &training, target_index, EvaluationContext::Training, fitness_function.as_ref());
            #[cfg(feature = "vectorized")]
            let fitness = evaluate_individual(individual, vect_data.clone(), &target_vec, EvaluationContext::Training, fitness_function.as_ref());
            ind.fitness = Some(fitness);
            init_pb.inc(1);
        });
        population.extend(tobe);
    }

    population_pareto_sort(&mut population);
    init_pb.finish_and_clear();
    println!("✅ Popolazione iniziale creata e valutata!");
    let initial_diversity = calculate_diversity(&population);
    println!("🌈 Diversità iniziale: {:.1}%", initial_diversity);

    println!("\n🚀 === INIZIO EVOLUZIONE ===");
    
    let pb = ProgressBar::new(generations as u64);
    pb.set_draw_target(create_draw_target(args.no_progress, args.pstdout));
    pb.set_style(
        ProgressStyle::with_template(
            "🧬 Gen: {pos:>3}/{len} [{bar:35.green/red}] Best: {msg} | Tempo: {elapsed_precise}"
        )?
        .progress_chars("██▇▆▅▄▃▂  ")
    );

    let worst_fitness = vec![f64::INFINITY];

    for generation in 0..generations {
        let best_fitness = population[0].fitness.as_ref().unwrap_or(&worst_fitness);
        #[cfg(not(feature = "vectorized"))]
        let best_validation = evaluate_individual(&population[0].tree, &validation, target_index, EvaluationContext::Validation, fitness_function.as_ref());
        #[cfg(feature = "vectorized")]
        let best_validation = evaluate_individual(&population[0].tree, vect_validation.clone(), &target_validation_vec, EvaluationContext::Validation, fitness_function.as_ref()
        );

        let fitness_display = format_fitness_value(best_fitness);
        let fitness_val_display = format_fitness_value(&best_validation);

        let mut new_population: Vec<Individual> = Vec::with_capacity(population_size);
        let mut seen_hashes: HashSet<u64> = HashSet::new();

        while new_population.len() < population_size {
            let what: f64 = rng.random();
            if what < 0.8 {
                let selected_first = tournament(&mut rng, population_size);
                let selected_second = tournament(&mut rng, population_size);
                let mut first = population[selected_first].tree.clone();
                let mut second = population[selected_second].tree.clone();
                let (first_offspring, second_offspring) = crossover(&mut rng, &mut first, &mut second);
                if is_new(&first_offspring, &mut seen_hashes) {
                    new_population.push(Individual{tree: first_offspring, fitness: None});
                }
                if is_new(&second_offspring, &mut seen_hashes) {
                    new_population.push(Individual{tree: second_offspring, fitness: None});
                }
            } else if what < 0.97 {
                let selected = tournament(&mut rng, population_size);
                let mut individual = population[selected].tree.clone();
                individual = mutate(&mut rng, &mut individual, &variables, fset.as_deref());
                if is_new(&individual, &mut seen_hashes) {
                    new_population.push(Individual{tree: individual, fitness: None});   
                }
            } else {
                let individual = ramped_half_and_half(&mut rng, 2, 5, &variables, fset.as_deref());
                new_population.push(Individual{tree: individual, fitness: None});
            }
        }

        new_population.par_iter_mut().for_each(|ind| {
            let individual = &ind.tree;
            #[cfg(not(feature = "vectorized"))]
            let fitness = evaluate_individual(individual, &training, target_index, EvaluationContext::Training, fitness_function.as_ref());
            #[cfg(feature = "vectorized")]
            let fitness = evaluate_individual(individual, vect_data.clone(), &target_vec, EvaluationContext::Training, fitness_function.as_ref());
            ind.fitness = Some(fitness);
        });


        let cache_ratio = get_cache_hit_ratio();
        let diversity = calculate_diversity(&population);
        pb.set_message(format!("{} | {} | Cache: {:.1}% | Div: {:.1}%", fitness_display, fitness_val_display, cache_ratio, diversity));
        pb.set_position(generation as u64);
        seen_hashes.clear();


        let mut combined_population = population.clone();
        combined_population.extend(new_population);
        population_pareto_sort(&mut combined_population);
        population = combined_population[..population_size].to_vec();

    }

    let best_individual = &population[0].tree;
    let best_fitness = population[0].fitness.as_ref().unwrap_or(&worst_fitness);
    #[cfg(not(feature = "vectorized"))]
    let best_validation = evaluate_individual(&best_individual, &validation, target_index, EvaluationContext::Validation, fitness_function.as_ref());
    #[cfg(feature = "vectorized")]
    let best_validation = evaluate_individual(&best_individual, vect_validation.clone(), &target_validation_vec, EvaluationContext::Validation, fitness_function.as_ref()
    );
    pb.finish_with_message(format!("Finale training: {} | Finale validation : {}",
        format_fitness_value(best_fitness),
        format_fitness_value(&best_validation)
    ));
    
    let total_time = start_time.elapsed();
    let final_diversity = calculate_diversity(&population);
    println!("\n🎯 === RISULTATI FINALI ===");
    println!("⏱️  Tempo totale: {}h {}m {:.2}s",
             total_time.as_secs() / 3600,
             (total_time.as_secs() % 3600) / 60,
             total_time.as_secs_f64() % 60.0);
    println!("🏆 Migliore fitness: {}", format_fitness_value(best_fitness));
    println!("🏆 Migliore validation: {}", format_fitness_value(&best_validation));
    println!("🌈 Diversità finale: {:.1}%", final_diversity);
    println!("🧮 Migliore individuo: {}", best_individual.describe());

    Ok(())
}

fn population_sort(population: &mut Vec<Individual>) {
    population.sort_by(|a, b| {
        let fitness_cmp = a.fitness.partial_cmp(&b.fitness).unwrap_or(std::cmp::Ordering::Equal);
        if fitness_cmp == std::cmp::Ordering::Equal {
            a.tree.describe().len().cmp(&b.tree.describe().len())
        } else {
            fitness_cmp
        }
    });
}

fn population_pareto_sort(population: &mut Vec<Individual>) {
    // Prima calcola i fronti di Pareto
    let fronts = calculate_pareto_fronts(population);

    let mut individual_to_front = std::collections::HashMap::new();
    for (front_idx, front_indices) in fronts.iter().enumerate() {
        for &individual_idx in front_indices {
            let individual_hash = population[individual_idx].tree.calculate_hash();
            individual_to_front.insert(individual_hash, front_idx);
        }
    }
    
    population.sort_by(|a, b| {
        let a_hash = a.tree.calculate_hash();
        let b_hash = b.tree.calculate_hash();

        let a_front = individual_to_front.get(&a_hash).unwrap_or(&usize::MAX);
        let b_front = individual_to_front.get(&b_hash).unwrap_or(&usize::MAX);
        let front_cmp = a_front.cmp(b_front);

        if front_cmp == std::cmp::Ordering::Equal {
            let wf = vec![f64::INFINITY];
            // A parità di fronte, ordina lessicograficamente
            let a_fitness = a.fitness.as_ref().unwrap_or(&wf);
            let b_fitness = b.fitness.as_ref().unwrap_or(&wf);
            a_fitness.partial_cmp(&b_fitness).unwrap_or(std::cmp::Ordering::Equal)
        } else {
            front_cmp
        }
    });
}


fn tournament(mut rng: &mut impl Rng, pop_size: usize) -> usize {
    let mut nums: Vec<usize> = (0..pop_size).collect();
    nums.shuffle(&mut rng);
    let selected: usize = nums[0..7].iter().min().map(|&x| x).unwrap_or(0);
    selected
}

fn calculate_diversity(population: &Vec<Individual>) -> f64 {
    let mut unique_hashes = HashSet::new();

    for individual in population {
        let hash = individual.tree.calculate_hash();
        unique_hashes.insert(hash);
    }

    let diversity_percentage = (unique_hashes.len() as f64 / population.len() as f64) * 100.0;
    diversity_percentage
}

fn format_fitness_value(value: &Vec<f64>) -> String {
    let values = value.iter()
        .map(|&x| {
            if x == f64::INFINITY {
                "∞".to_string()
            } else if x > 1e6 {
                format!("{:.2e}", x)
            } else {
                format!("{:.4}", x)
            }
        })
        .collect::<Vec<String>>()
        .join(",");

    format!("[{}]", values)
}


fn is_new(tree: &Node, seen_hashes: &mut HashSet<u64>) -> bool {
    let hash = tree.calculate_hash();
    if seen_hashes.contains(&hash) {
        return false;
    }
    seen_hashes.insert(hash);
    true
}
#[cfg(not(feature = "vectorized"))]
fn evaluate_individual(
    individual: &Node, data: &Vec<Vec<f64>>,
    y_index: usize,
    context: EvaluationContext, 
    fitness_function: &dyn FitnessFunction
) -> Vec<f64>  {
    let predictions = individual.eval_batch(data, context);
    let targets: Vec<f64> = data.iter().map(|row| row[y_index]).collect();

    fitness_function.evaluate(&predictions, &targets, individual)
}

#[cfg(feature = "vectorized")]
fn evaluate_individual(
    individual: &Node,
    data: Array2<f64>,
    target: &Vec<f64>,
    context: EvaluationContext,
    fitness_fn: &dyn FitnessFunction
) -> Vec<f64> {
    let predictions = individual.eval_batch_vectorized(data.view(), context);
    fitness_fn.evaluate(&predictions, target, individual)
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

pub fn calculate_pareto_fronts(population: &Vec<Individual>) -> Vec<Vec<usize>> {
    let mut remaining_indices: Vec<usize> = (0..population.len()).collect();
    let mut fronts = Vec::new();

    while !remaining_indices.is_empty() {
        let mut current_front_indices = Vec::new();
        let mut to_remove = Vec::new();

        for (i, &idx) in remaining_indices.iter().enumerate() {
            let mut dominated = false;

            if population[idx].fitness.is_none() {
                continue;
            }

            for &other_idx in &remaining_indices {
                if idx != other_idx {
                    if let (Some(fitness_idx), Some(fitness_other)) =
                        (&population[idx].fitness, &population[other_idx].fitness) {
                        if dominates(fitness_other, fitness_idx) {
                            dominated = true;
                            break;
                        }
                    }
                }
            }

            if !dominated {
                current_front_indices.push(idx);
                to_remove.push(i);
            }
        }

        for &i in to_remove.iter().rev() {
            remaining_indices.remove(i);
        }

        if !current_front_indices.is_empty() {
            fronts.push(current_front_indices);
        } else {
            fronts.push(remaining_indices.clone());
            break;
        }
    }

    fronts
}

fn create_fitness_function(fitness_type: Option<&String>) -> Arc<dyn FitnessFunction> {
    match fitness_type.map(|s| s.as_str()) {
        Some("mae") => Arc::new(MAEFitness),
        Some("rsquared") => Arc::new(RSquaredFitness),
        _ => Arc::new(MSEFitness),
    }
}

fn create_draw_target(no_progress: bool, stdout: bool) -> ProgressDrawTarget {
    if no_progress {
        ProgressDrawTarget::hidden()
    } else if stdout {
        ProgressDrawTarget::stdout()
    } else {
        ProgressDrawTarget::stderr()
    }
}
