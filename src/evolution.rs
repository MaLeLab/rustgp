use crate::Individual;
use crate::fitness::FitnessFunction;
#[cfg(feature = "vectorized")]
use crate::nodes::vectorized::vectorize_data;
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
use crate::nodes::ScalarEval;
#[cfg(feature = "vectorized")]
use crate::nodes::VectorizedEval;
use crate::nodes::{EvaluationContext, Node, NodeType, dominates, get_cache_hit_ratio,};
#[cfg(feature = "compiled")]
use crate::nodes::compiled::{CompiledEval, vectorize_data};
use crate::operations::{Variables, crossover, mutate, ramped_half_and_half};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
#[cfg(any(feature = "vectorized", feature = "compiled"))]
use ndarray::Array2;
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use crate::types::Fprec;
use crate::ui::{EvolutionEvent, EvolutionNotifier};
use crate::utils::format_fitness_value;

pub fn evolve(
    generations: usize,
    population_size: usize,
    fset: Option<Vec<NodeType>>,
    fitness_function: Arc<dyn FitnessFunction>,
    training: &Vec<Vec<Fprec>>,
    validation: &Vec<Vec<Fprec>>,
    variables: &Variables,
    target_index: usize,
    mut rng: &mut StdRng,
    notifier: EvolutionNotifier
) -> Result<(), Box<dyn std::error::Error>> {
    let start_time = Instant::now();
    notifier.notify(EvolutionEvent::PopulationInitStart {
        total_size: population_size
    });

    // let init_pb = ProgressBar::new(population_size as u64);
    // init_pb.set_draw_target(create_draw_target(no_progress, pstdout));
    // init_pb.set_style(
    //     ProgressStyle::with_template(
    //         "🔬 Creazione popolazione: [{bar:30.cyan/blue}] {pos}/{len} individui ({eta})",
    //     )?
    //     .progress_chars("█▉▊▋▌▍▎▏ "),
    // );

    #[cfg(any(feature = "vectorized", feature = "compiled"))]
    let (vect_data, target_vec) = {
        let vect_data = vectorize_data(&training)?;
        let target = training
            .iter()
            .map(|row| row[target_index])
            .collect::<Vec<Fprec>>();
        (vect_data, target)
    };
    #[cfg(any(feature = "vectorized", feature = "compiled"))]
    let (vect_validation, target_validation_vec) = {
        let vect_validation = vectorize_data(&validation)?;
        let target = validation
            .iter()
            .map(|row| row[target_index])
            .collect::<Vec<Fprec>>();
        (vect_validation, target)
    };
    
    let mut population: Vec<Individual> = Vec::new();
    let mut seen_hashes: HashSet<u64> = HashSet::new();
    let created_individuals = AtomicUsize::new(0);

    while population.len() < population_size {
        let mut candidates: Vec<Node> = Vec::with_capacity(population_size);
        let mut tobe: Vec<Individual> = Vec::new();
        for _ in 0..population_size {
            let individual = ramped_half_and_half(&mut rng, 2, 5, &variables, fset.as_deref());
            candidates.push(individual);
        }
        for candidate in candidates {
            if population.len() + tobe.len() >= population_size {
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
            #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
            let fitness = evaluate_individual(
                individual,
                &training,
                target_index,
                EvaluationContext::Training,
                fitness_function.as_ref(),
            );
            #[cfg(any(feature = "vectorized", feature = "compiled"))]
            let fitness = evaluate_individual(
                individual,
                vect_data.clone(),
                &target_vec,
                EvaluationContext::Training,
                fitness_function.as_ref(),
            );

            ind.fitness = Some(fitness);
            let current = created_individuals.fetch_add(1, Ordering::Relaxed) + 1;

            notifier.notify(EvolutionEvent::PopulationInitProgress {
                current: current,
                total: population_size,
            });

        });
        population.extend(tobe);
    }

    population_pareto_sort(&mut population);
    // init_pb.finish_and_clear();
    // println!("✅ Popolazione iniziale creata e valutata!");
    let initial_diversity = calculate_diversity(&population);
    let init_elapsed = start_time.elapsed();
    notifier.notify(EvolutionEvent::PopulationInitComplete {
        diversity: initial_diversity,
        elapsed: init_elapsed,
    });


    // println!("🌈 Diversità iniziale: {:.1}%", initial_diversity);

    // println!("\n🚀 === INIZIO EVOLUZIONE ===");

    // let pb = ProgressBar::new(generations as u64);
    // pb.set_draw_target(create_draw_target(no_progress, pstdout));
    // pb.set_style(
    //     ProgressStyle::with_template(
    //         "🧬 Gen: {pos:>3}/{len} [{bar:35.green/red}] Best: {msg} | Tempo: {elapsed_precise}",
    //     )?
    //     .progress_chars("██▇▆▅▄▃▂  "),
    // );

    notifier.notify(EvolutionEvent::GenerationStart {
        generation: 0,
        total_generations: generations,
    });


    let worst_fitness = vec![Fprec::INFINITY];

    for generation in 0..generations {
        let gen_start = Instant::now();
        let best_fitness = population[0].fitness.as_ref().unwrap_or(&worst_fitness);
        #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
        let best_validation = evaluate_individual(
            &population[0].tree,
            &validation,
            target_index,
            EvaluationContext::Validation,
            fitness_function.as_ref(),
        );
        #[cfg(any(feature = "vectorized", feature = "compiled"))]
        let best_validation = evaluate_individual(
            &population[0].tree,
            vect_validation.clone(),
            &target_validation_vec,
            EvaluationContext::Validation,
            fitness_function.as_ref(),
        );

        let fitness_display = format_fitness_value(best_fitness);
        let fitness_val_display = format_fitness_value(&best_validation);

        let mut new_population: Vec<Individual> = Vec::with_capacity(population_size);
        let mut seen_hashes: HashSet<u64> = HashSet::new();

        while new_population.len() < population_size {
            let what: Fprec = rng.random();
            if what < 0.8 {
                let selected_first = tournament(&mut rng, population_size);
                let selected_second = tournament(&mut rng, population_size);
                let mut first = population[selected_first].tree.clone();
                let mut second = population[selected_second].tree.clone();
                let (first_offspring, second_offspring) =
                    crossover(&mut rng, &mut first, &mut second);
                if is_new(&first_offspring, &mut seen_hashes) {
                    new_population.push(Individual {
                        tree: first_offspring,
                        fitness: None,
                    });
                }
                if is_new(&second_offspring, &mut seen_hashes) {
                    new_population.push(Individual {
                        tree: second_offspring,
                        fitness: None,
                    });
                }
            } else if what < 0.97 {
                let selected = tournament(&mut rng, population_size);
                let mut individual = population[selected].tree.clone();
                individual = mutate(&mut rng, &mut individual, &variables, fset.as_deref());
                if is_new(&individual, &mut seen_hashes) {
                    new_population.push(Individual {
                        tree: individual,
                        fitness: None,
                    });
                }
            } else {
                let individual = ramped_half_and_half(&mut rng, 2, 5, &variables, fset.as_deref());
                new_population.push(Individual {
                    tree: individual,
                    fitness: None,
                });
            }
        }

        new_population.par_iter_mut().for_each(|ind| {
            let individual = &ind.tree;
            #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
            let fitness = evaluate_individual(
                individual,
                &training,
                target_index,
                EvaluationContext::Training,
                fitness_function.as_ref(),
            );
            #[cfg(any(feature = "vectorized", feature = "compiled"))]
            let fitness = evaluate_individual(
                individual,
                vect_data.clone(),
                &target_vec,
                EvaluationContext::Training,
                fitness_function.as_ref(),
            );
            ind.fitness = Some(fitness);
        });

        let cache_ratio = get_cache_hit_ratio();
        let diversity = calculate_diversity(&population);
        // if no_progress {
        //     println!("gen: {} | {} | {} | Cache: {:.1}% | Div: {:.1}%", generation, fitness_display, fitness_val_display, cache_ratio, diversity);
        // } else {
        //     pb.set_message(format!(
        //         "{} | {} | Cache: {:.1}% | Div: {:.1}%",
        //         fitness_display, fitness_val_display, cache_ratio, diversity
        //     ));
        //     pb.set_position(generation as u64);
        // }

        notifier.notify(EvolutionEvent::GenerationComplete {
            generation,
            best_fitness: best_fitness.clone(),
            best_validation,
            best_individual: population[0].tree.describe().clone(),
            cache_hit_ratio: cache_ratio,
            diversity,
            elapsed: gen_start.elapsed(),
        });
        
        seen_hashes.clear();

        let mut combined_population = population.clone();
        combined_population.extend(new_population);
        population_pareto_sort(&mut combined_population);
        population = combined_population[..population_size].to_vec();

        
    }

    let best_individual = &population[0].tree;
    let best_fitness = population[0].fitness.as_ref().unwrap_or(&worst_fitness);
    #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
    let best_validation = evaluate_individual(
        &best_individual,
        &validation,
        target_index,
        EvaluationContext::Validation,
        fitness_function.as_ref(),
    );
    #[cfg(any(feature = "vectorized", feature = "compiled"))]
    let best_validation = evaluate_individual(
        &best_individual,
        vect_validation.clone(),
        &target_validation_vec,
        EvaluationContext::Validation,
        fitness_function.as_ref(),
    );

    // pb.finish_with_message(format!(
    //     "Finale training: {} | Finale validation : {}",
    //     format_fitness_value(best_fitness),
    //     format_fitness_value(&best_validation)
    // ));

    let total_time = start_time.elapsed();
    let final_diversity = calculate_diversity(&population);
    // println!("\n🎯 === RISULTATI FINALI ===");
    // println!(
    //     "⏱️  Tempo totale: {}h {}m {:.2}s",
    //     total_time.as_secs() / 3600,
    //     (total_time.as_secs() % 3600) / 60,
    //     total_time.as_secs_f64() % 60.0
    // );
    // println!(
    //     "🏆 Migliore fitness: {}",
    //     format_fitness_value(best_fitness)
    // );
    // println!(
    //     "🏆 Migliore validation: {}",
    //     format_fitness_value(&best_validation)
    // );
    // println!("🌈 Diversità finale: {:.1}%", final_diversity);
    // println!("🧮 Migliore individuo: {}", best_individual.describe());
    notifier.notify(EvolutionEvent::EvolutionComplete {
        final_fitness: best_fitness.clone(),
        final_validation: best_validation.clone(),
        final_diversity,
        best_individual: best_individual.describe(),
        total_elapsed: start_time.elapsed(),
    });

    Ok(())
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
            let wf = vec![Fprec::INFINITY];
            // A parità di fronte, ordina lessicograficamente
            let a_fitness = a.fitness.as_ref().unwrap_or(&wf);
            let b_fitness = b.fitness.as_ref().unwrap_or(&wf);
            a_fitness
                .partial_cmp(&b_fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        } else {
            front_cmp
        }
    });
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
                        (&population[idx].fitness, &population[other_idx].fitness)
                    {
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

fn tournament(mut rng: &mut impl Rng, pop_size: usize) -> usize {
    let mut nums: Vec<usize> = (0..pop_size).collect();
    nums.shuffle(&mut rng);
    let selected: usize = nums[0..7].iter().min().map(|&x| x).unwrap_or(0);
    selected
}

fn calculate_diversity(population: &Vec<Individual>) -> Fprec {
    let mut unique_hashes = HashSet::new();

    for individual in population {
        let hash = individual.tree.calculate_hash();
        unique_hashes.insert(hash);
    }

    let diversity_percentage = (unique_hashes.len() as Fprec / population.len() as Fprec) * 100.0;
    diversity_percentage
}

fn is_new(tree: &Node, seen_hashes: &mut HashSet<u64>) -> bool {
    let hash = tree.calculate_hash();
    if seen_hashes.contains(&hash) {
        return false;
    }
    seen_hashes.insert(hash);
    true
}
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
fn evaluate_individual(
    individual: &Node,
    data: &Vec<Vec<Fprec>>,
    y_index: usize,
    context: EvaluationContext,
    fitness_function: &dyn FitnessFunction,
) -> Vec<Fprec> {
    let predictions = individual.eval_batch(data, context);
    let targets: Vec<Fprec> = data.iter().map(|row| row[y_index]).collect();

    fitness_function.evaluate(&predictions, &targets, individual)
}

#[cfg(feature = "vectorized")]
fn evaluate_individual(
    individual: &Node,
    data: Array2<Fprec>,
    target: &Vec<Fprec>,
    context: EvaluationContext,
    fitness_fn: &dyn FitnessFunction,
) -> Vec<Fprec> {
    let predictions = individual.eval_batch_vectorized(data.view(), context);
    fitness_fn.evaluate(&predictions, target, individual)
}

#[cfg(feature = "compiled")]
fn evaluate_individual(
    individual: &Node,
    data: Array2<Fprec>,
    target: &Vec<Fprec>,
    context: EvaluationContext,
    fitness_fn: &dyn FitnessFunction,
) -> Vec<Fprec> {
    let predictions = individual.eval_compiled(data.view(), context);
    fitness_fn.evaluate(&predictions, target, individual)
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
