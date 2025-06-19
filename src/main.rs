mod nodes;
mod evo;
mod nodes_trait;

use std::env::var;
use anyhow::Result;
use rand::prelude::*;
use crate::nodes::Node;
use crate::evo::{crossover, mutate, ramped_half_and_half, Variables};
use indicatif::{ProgressBar, ProgressStyle};
use std::time::Instant;
use clap::Parser;


#[derive(Parser)]
#[command(name = "genetic_programming")]
#[command(about = "Genetic Programming per Symbolic Regression")]
struct Args {
    /// Dimensione della popolazione
    #[arg(long, default_value_t = 500)]
    pop: usize,

    /// Numero di generazioni
    #[arg(long, default_value_t = 200)]
    generations: usize,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let population_size = args.pop;
    let generations = args.generations;

    let start_time = Instant::now();
    let mut rng = rand::rng();
    let data = vec![
        vec![0.12, 0.92, 30.06],
        vec![0.55, 0.56, 8.01],
        vec![0.95, 0.73, 4.80],
        vec![0.74, 1.00, 5.69],
        vec![0.79, 0.68, 5.67],
        vec![0.53, 0.89, 7.86],
        vec![0.97, 0.85, 4.64],
        vec![0.35, 0.84, 11.42],
        vec![0.92, 0.54, 5.08],
        vec![0.78, 0.71, 5.70],
        vec![0.81, 0.39, 5.72],
        vec![0.22, 0.29, 19.25],
        vec![0.68, 0.93, 6.22],
        vec![0.95, 0.72, 4.83],
        vec![0.37, 0.38, 11.70],
        vec![0.01, 0.53, 559.05],
        vec![0.54, 0.42, 8.21],
        vec![0.12, 0.48, 32.63],
        vec![0.35, 0.97, 11.27],
        vec![0.49, 0.67, 8.71],
    ];

    let variables: Variables = Variables{
        indices: vec![0,1],
        names: Some(vec!["x".parse()?, "y".parse()?])
    };

    println!("🧬 === GENETIC PROGRAMMING - SYMBOLIC REGRESSION ===");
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

    for generation in 0..generations {
        // Valutazione popolazione
        for (index, individual) in population.iter_mut().enumerate() {
            let fitness = evaluate_individual(individual, &data, 2);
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
            let what:f64 = rng.random();
            if what < 0.8 {
                let selected_first = tournament(&mut rng, population_size);
                let selected_second = tournament(&mut rng, population_size);
                let mut first = population[selected_first].clone();
                let mut second = population[selected_second].clone();
                let (first_offspring,second_offspring) = crossover(&mut rng, &mut first, &mut second);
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
            .map(|(idx, individual)| (idx, evaluate_individual(individual, &data, 2)))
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