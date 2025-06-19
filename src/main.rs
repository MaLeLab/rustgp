mod nodes;
mod evo;
mod nodes_trait;
mod dataset;

use std::env::var;
use anyhow::{Result, Context};
use rand::prelude::*;
use crate::nodes::Node;
use crate::evo::{crossover, mutate, ramped_half_and_half, Variables};
use indicatif::{ProgressBar, ProgressStyle};
use std::time::Instant;
use clap::Parser;
use std::path::PathBuf;
use crate::dataset::{detect_separator, read_data_file};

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
}


fn main() -> Result<()> {
    let args = Args::parse();
    
    // Validazione argomenti
    if args.variables.is_empty() {
        return Err(anyhow::anyhow!("Devi specificare almeno una colonna variabile con --variables"));
    }
    
    // Determina il separatore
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
    
    // Carica i dati
    let (data, variable_names) = read_data_file(
        &args.dataset,
        separator,
        args.header,
        &args.variables,
        args.target
    )?;
    
    let population_size = args.pop;
    let generations = args.generations;

    let start_time = Instant::now();
    let mut rng = rand::rng();

    // Crea la struttura Variables con i nomi se disponibili
    let variables = Variables {
        indices: (0..args.variables.len()).collect(),
        names: variable_names,
    };

    println!("\n🧬 === GENETIC PROGRAMMING - SYMBOLIC REGRESSION ===");
    println!("👥 Dimensione popolazione: {}", population_size);
    println!("🔄 Generazioni: {}", generations);

    // Barra di progresso per la creazione della popolazione iniziale
    let init_pb = ProgressBar::new(population_size as u64);
    init_pb.set_style(
        ProgressStyle::with_template(
            "🔬 Creazione popolazione: [{bar:30.cyan/blue}] {pos}/{len} individui ({eta})"
        )?
        .progress_chars("█▉▊▋▌▍▎▏ ")
    );

    let mut population: Vec<Node> = Vec::with_capacity(population_size);
    for i in 0..population_size {
        let individual = ramped_half_and_half(&mut rng, 2, 5, &variables);
        population.push(individual);
        init_pb.inc(1);
    }
    init_pb.finish_with_message("✅ Popolazione iniziale creata!");

    println!("\n🚀 === INIZIO EVOLUZIONE ===");
    
    // Barra di progresso principale per le generazioni
    let pb = ProgressBar::new(generations as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "🧬 Gen: {pos:>3}/{len} [{bar:40.green/red}] Best: {msg} | Tempo: {elapsed_precise}"
        )?
        .progress_chars("██▇▆▅▄▃▂  ")
    );

    let mut fitness_scores: Vec<(usize, f64)> = Vec::new();
    let mut best_fitness = f64::INFINITY;
    let mut best_individual = String::new();
    
    // L'indice della colonna target nei dati è sempre l'ultimo (dopo le variabili)
    let target_index = args.variables.len();

    for generation in 0..generations {
        // Valutazione popolazione
        for (index, individual) in population.iter_mut().enumerate() {
            let fitness = evaluate_individual(individual, &data, target_index);
            fitness_scores.push((index, fitness));
        }
        
        fitness_scores.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        // Aggiorna le informazioni sulla migliore fitness
        let current_best_fitness = fitness_scores[0].1;
        if current_best_fitness < best_fitness {
            best_fitness = current_best_fitness;
            best_individual = population[fitness_scores[0].0].describe();
        }
        
        // Aggiorna la barra di progresso con le informazioni attuali
        let fitness_display = if best_fitness == f64::INFINITY {
            "∞".to_string()
        } else if best_fitness > 1e6 {
            format!("{:.2e}", best_fitness)
        } else {
            format!("{:.4}", best_fitness)
        };
        
        pb.set_message(format!("{}", fitness_display));
        pb.set_position(generation as u64);

        // Creazione nuova popolazione
        let mut new_population: Vec<Node> = Vec::with_capacity(population_size);

        while new_population.len() < population_size {
            let what: f64 = rng.random();
            if what < 0.8 {
                let selected_first = tournament(&mut rng, population_size);
                let selected_second = tournament(&mut rng, population_size);
                let mut first = population[selected_first].clone();
                let mut second = population[selected_second].clone();
                let (first_offspring, second_offspring) = crossover(&mut rng, &mut first, &mut second);
                new_population.push(first_offspring);
                new_population.push(second_offspring);
            } else if what < 0.97 {
                let selected = tournament(&mut rng, population_size);
                let mut individual = population[selected].clone();
                individual = mutate(&mut rng, &mut individual, &variables);
                new_population.push(individual);
            } else {
                let individual = ramped_half_and_half(&mut rng, 2, 5, &variables);
                new_population.push(individual);
            }
        }

        // Combina popolazioni e seleziona i migliori
        let mut combined_population = population.clone();
        combined_population.extend(new_population);
        
        let mut combined_fitness: Vec<(usize, f64)> = combined_population
            .iter_mut()
            .enumerate()
            .map(|(idx, individual)| (idx, evaluate_individual(individual, &data, target_index)))
            .collect();
        
        combined_fitness.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        population = combined_fitness
            .iter()
            .take(population_size)
            .map(|(idx, _)| combined_population[*idx].clone())
            .collect();

        fitness_scores.clear();
    }
    
    pb.finish_with_message(format!("Finale: {}", 
        if best_fitness == f64::INFINITY {
            "∞".to_string()
        } else if best_fitness > 1e6 {
            format!("{:.2e}", best_fitness)
        } else {
            format!("{:.4}", best_fitness)
        }
    ));

    // Riepilogo finale
    let total_time = start_time.elapsed();
    println!("\n🎯 === RISULTATI FINALI ===");
    println!("⏱️  Tempo totale: {:.2?}", total_time);
    println!("🏆 Migliore fitness: {}", 
        if best_fitness == f64::INFINITY {
            "∞".to_string()
        } else {
            format!("{:.6}", best_fitness)
        }
    );
    println!("🧮 Migliore individuo: {}", best_individual);

    Ok(())
}

fn tournament(mut rng: &mut ThreadRng, pop_size: usize) -> usize {
    let mut nums: Vec<usize> = (0..pop_size).collect();
    nums.shuffle(&mut rng);
    let selected: usize = nums[0..7].iter().min().map(|&x| x).unwrap_or(0);
    selected
}

fn evaluate_individual(individual: &mut Node, data: &Vec<Vec<f64>>, y_index: usize) -> f64 {
    let results = individual.eval_batch(data);

    let mut total_error = 0.0;
    for (i, &value) in results.iter().enumerate() {
        let target = data[i][y_index];
        total_error += (value - target).powi(2);
    }
    if f64::is_nan(total_error) {
        total_error = f64::INFINITY;       
    }
    total_error
}