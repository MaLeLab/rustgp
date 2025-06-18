mod nodes;
mod evo;
mod nodes_trait;

use anyhow::Result;
use rand::prelude::*;
use crate::nodes::Node;
use crate::evo::{crossover, mutate, ramped_half_and_half};
use indicatif::{ProgressBar, ProgressStyle};
use std::time::Instant;

fn main() -> Result<()> {
    let start_time = Instant::now();
    let mut rng = rand::rng();
    let data = vec![
        vec![5.0, 10.0],
        vec![2.0, 4.0],
        vec![3.0, 6.0],
        vec![1.0, 2.0],
        vec![8.0, 6.0],
    ];

    println!("🧬 === ALGORITMO GENETICO - SYMBOLIC REGRESSION ===");
    
    // Barra di progresso per la creazione della popolazione iniziale
    let init_pb = ProgressBar::new(500);
    init_pb.set_style(
        ProgressStyle::with_template(
            "🔬 Creazione popolazione: [{wide_bar:.cyan/blue}] {pos}/{len} individui ({eta})"
        )?
        .progress_chars("█▉▊▋▌▍▎▏ ")
    );

    let mut population: Vec<Node> = Vec::with_capacity(500);
    for i in 0..500 {
        let individual = ramped_half_and_half(&mut rng, 2, 5);
        population.push(individual);
        init_pb.inc(1);
    }
    init_pb.finish_with_message("✅ Popolazione iniziale creata!");

    println!("\n🚀 === INIZIO EVOLUZIONE ===");
    
    // Barra di progresso principale per le generazioni
    let pb = ProgressBar::new(100);
    pb.set_style(
        ProgressStyle::with_template(
            "🧬 Gen: {pos:>3}/{len} [{wide_bar:.green/red}] Best: {msg} | Tempo: {elapsed_precise}"
        )?
        .progress_chars("██▇▆▅▄▃▂  ")
    );

    let mut fitness_scores: Vec<(usize, f64)> = Vec::new();
    let mut best_fitness = f64::INFINITY;
    let mut best_individual = String::new();

    for generation in 0..100 {
        // Valutazione popolazione
        for (index, individual) in population.iter_mut().enumerate() {
            let fitness = evaluate_individual(individual, &data);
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
        let mut new_population: Vec<Node> = Vec::with_capacity(500);

        while new_population.len() < 500 {
            if rng.random_bool(0.8){
                let selected_first = tournament(&mut rng, 500);
                let selected_second = tournament(&mut rng, 500);
                let mut first = population[selected_first].clone();
                let mut second = population[selected_second].clone();
                let (first_offspring,second_offspring) = crossover(&mut rng, &mut first, &mut second);
                new_population.push(first_offspring);
                new_population.push(second_offspring);
            } else {
                let selected = tournament(&mut rng, 500);
                let mut individual = population[selected].clone();
                individual = mutate(&mut rng, &mut individual);
                new_population.push(individual);
            }
            
        }

        // Combina popolazioni e seleziona i migliori
        let mut combined_population = population.clone();
        combined_population.extend(new_population);
        
        let mut combined_fitness: Vec<(usize, f64)> = combined_population
            .iter_mut()
            .enumerate()
            .map(|(idx, individual)| (idx, evaluate_individual(individual, &data)))
            .collect();
        
        combined_fitness.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        population = combined_fitness
            .iter()
            .take(500)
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
    println!("🔬 Generazioni completate: 100");
    println!("👥 Dimensione popolazione: 500");

    Ok(())
}

fn tournament(mut rng: &mut ThreadRng, pop_size: usize) -> usize {
    let mut nums: Vec<usize> = (0..pop_size).collect();
    nums.shuffle(&mut rng);
    let selected: usize = nums[0..7].iter().min().map(|&x| x).unwrap_or(0);
    selected
}

fn evaluate_individual(individual: &mut Node, data: &Vec<Vec<f64>>) -> f64 {
    let results = individual.eval_batch(data);

    let mut total_error = 0.0;
    for (i, &value) in results.iter().enumerate() {
        let target = data[i].iter().sum::<f64>();
        total_error += (value - target).powi(2);
    }
    if f64::is_nan(total_error) {
        total_error = f64::INFINITY;       
    }
    total_error
}