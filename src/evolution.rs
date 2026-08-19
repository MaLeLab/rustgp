use std::cmp::min;
use crate::Individual;
use crate::fitness::FitnessFunction;
#[cfg(feature = "vectorized")]
use crate::nodes::vectorized::vectorize_data;
#[cfg(not(feature = "vectorized"))]
use crate::nodes::ScalarEval;
#[cfg(feature = "vectorized")]
use crate::nodes::VectorizedEval;
use crate::nodes::{EvaluationContext, Node, dominates, get_cache_hit_ratio, Simplifier};
use crate::operations::{crossover, mutate, ramped_half_and_half};
#[cfg(feature = "vectorized")]
use ndarray::Array2;
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use crate::types::Fprec;
use crate::ui::EvolutionEvent;
use crate::logger::CsvMetrics;
use std::sync::Arc;
use ndarray::{Array1, ArrayView2};
use rand::seq::index::sample;
use crate::config::EvolutionParams;
use crate::nodes::core::HashMemo;

pub fn evolve(
    params: EvolutionParams,
    mut rng: &mut StdRng,
) -> Result<(), Box<dyn std::error::Error>> {
    let start_time = Instant::now();
    params.notifier.notify(EvolutionEvent::PopulationInitStart {
        total_size: params.population_size
    });
    let is_multi = params.fitness_function.n_objectives() >= 2;

    #[cfg(feature = "vectorized")]
    let (vect_data, target_vec) = {
        let vect_data = vectorize_data(&params.training)?;
        let target = params.training
            .iter()
            .map(|row| row[params.target_index])
            .collect::<Vec<Fprec>>();
        (vect_data, target)
    };
    #[cfg(feature = "vectorized")]
    let (vect_validation, target_validation_vec) = {
        let vect_validation = vectorize_data(&params.validation)?;
        let target = params.validation
            .iter()
            .map(|row| row[params.target_index])
            .collect::<Vec<Fprec>>();
        (vect_validation, target)
    };
    #[cfg(feature = "vectorized")]
    let training_data = &vect_data;
    #[cfg(feature = "vectorized")]
    let validation_data = &vect_validation;
    #[cfg(feature = "vectorized")]
    let mut validation_scratch = Array1::<Fprec>::zeros(vect_validation.nrows());
    #[cfg(feature = "vectorized")]
    let mut validation_pool: Vec<Array1<Fprec>> = Vec::new();
    #[cfg(feature = "vectorized")]
    let mut validation_hash_memo: HashMemo = HashMemo::default();
    
    let mut population: Vec<Individual> = Vec::new();
    let mut seen_hashes: HashSet<u64> = HashSet::new();
    let created_individuals = AtomicUsize::new(0);

    while population.len() < params.population_size {
        let mut candidates: Vec<Node> = Vec::with_capacity(params.population_size);
        let mut tobe: Vec<Individual> = Vec::new();
        for _ in 0..params.population_size {
            let individual = ramped_half_and_half(&mut rng, params.init_min_depth, params.init_max_depth, &params.variables, params.fset.as_deref());
            candidates.push(individual);
        }
        for candidate in candidates {
            if population.len() + tobe.len() >= params.population_size {
                break;
            }

            let hash = candidate.calculate_hash();
            if !seen_hashes.contains(&hash) {
                seen_hashes.insert(hash);
                tobe.push(Individual {
                    tree: candidate,
                    fitness: None,
                    ttl: params.age_limit,
                });
            }
        }
        #[cfg(not(feature = "vectorized"))]
        tobe.par_iter_mut().for_each(|ind| {
            let individual = &ind.tree;
            let fitness = evaluate_individual(
                individual,
                &training,
                target_index,
                EvaluationContext::Training,
                fitness_function.as_ref(),
            );

            ind.fitness = Some(fitness);
            let current = created_individuals.fetch_add(1, Ordering::Relaxed) + 1;

            params.notifier.notify(EvolutionEvent::PopulationInitProgress {
                current: current,
                total: params.population_size,
            });

        });
        #[cfg(feature = "vectorized")]
        tobe.par_iter_mut().for_each_init(
            || (
                Array1::<Fprec>::zeros(training_data.nrows()),
                Vec::<Array1<Fprec>>::new(),
                HashMemo::default(),
            ),
            |(scratch, pool, hash_memo) , ind| {
                let individual = &ind.tree;
                let fitness = evaluate_individual(
                    individual,
                    training_data.view(),
                    &target_vec,
                    EvaluationContext::Training,
                    params.fitness_function.as_ref(),
                    scratch,
                    pool,
                    hash_memo,
                );

            ind.fitness = Some(fitness);
            let current = created_individuals.fetch_add(1, Ordering::Relaxed) + 1;

            params.notifier.notify(EvolutionEvent::PopulationInitProgress {
                current: current,
                total: params.population_size,
            });

        });
        population.extend(tobe);
    }

    if is_multi {
        population_pareto_sort(&mut population, params.n_cores);
    } else {
        population.sort_by(|a, b| {
            let wf = vec![Fprec::INFINITY];
            let a_fitness = a.fitness.as_ref().unwrap_or(&wf);
            let b_fitness = b.fitness.as_ref().unwrap_or(&wf);
            a_fitness
                .partial_cmp(&b_fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let initial_diversity = calculate_diversity(&population);
    let init_elapsed = start_time.elapsed();
    params.notifier.notify(EvolutionEvent::PopulationInitComplete {
        diversity: initial_diversity,
        elapsed: init_elapsed,
    });

    params.notifier.notify(EvolutionEvent::GenerationStart {
        generation: 0,
        total_generations: params.generations,
    });


    let worst_fitness = vec![Fprec::INFINITY];

    for generation in 0..params.generations {
        let gen_start = Instant::now();
        let best_fitness = population[0].fitness.as_ref().unwrap_or(&worst_fitness);
        let mut val_results = Vec::new();
        #[cfg(not(feature = "vectorized"))]
        for val_metric in val_metrics.iter() {
            val_results.push(evaluate_individual(
                &population[0].tree,
                &validation,
                target_index,
                EvaluationContext::Validation,
                val_metric.as_ref(),
            ));
        }
        #[cfg(feature = "vectorized")]
        for val_metric in params.val_metrics.iter() {
            val_results.push(evaluate_individual(
                &population[0].tree,
                validation_data.view(),
                &target_validation_vec,
                EvaluationContext::Validation,
                val_metric.as_ref(),
                &mut validation_scratch,
                &mut validation_pool,
                &mut validation_hash_memo,
            ));
        }

        let mut new_population: Vec<Individual> = Vec::with_capacity(params.population_size);
        let mut seen_hashes: HashSet<u64> = HashSet::new();

        while new_population.len() < params.population_size {
            let what: Fprec = rng.random();
            if what < 0.8 {
                let selected_first = tournament(&mut rng, params.population_size);
                let selected_second = tournament(&mut rng, params.population_size);
                let mut first = population[selected_first].tree.clone();
                let mut second = population[selected_second].tree.clone();
                let (mut first_offspring, mut second_offspring) =
                    crossover(&mut rng, &mut first, &mut second, params.max_depth, params.depth_wise_sampling);
                if is_new(&first_offspring, &mut seen_hashes) {
                    if params.simplify {
                        first_offspring = simplify_individual(&first_offspring);
                    }
                    new_population.push(Individual {
                        tree: first_offspring,
                        fitness: None,
                        ttl: params.age_limit,
                    });
                }
                if is_new(&second_offspring, &mut seen_hashes) {
                    if params.simplify {
                        second_offspring = simplify_individual(&second_offspring);
                    }
                    new_population.push(Individual {
                        tree: second_offspring,
                        fitness: None,
                        ttl: params.age_limit,
                    });
                }
            } else if what < 0.97 {
                let selected = tournament(&mut rng, params.population_size);
                let mut individual = population[selected].tree.clone();
                individual = mutate(&mut rng, &mut individual, &params.variables, params.fset.as_deref(), params.max_depth, params.depth_wise_sampling);
                if is_new(&individual, &mut seen_hashes) {
                    new_population.push(Individual {
                        tree: individual,
                        fitness: None,
                        ttl: params.age_limit,
                    });
                }
            } else {
                let individual = ramped_half_and_half(&mut rng, params.init_min_depth, params.init_max_depth, &params.variables, params.fset.as_deref());
                new_population.push(Individual {
                    tree: individual,
                    fitness: None,
                    ttl: params.age_limit,
                });
            }
        }

        #[cfg(not(feature = "vectorized"))]
        new_population.par_iter_mut().for_each(|ind| {
            let individual = &ind.tree;
            let fitness = evaluate_individual(
                individual,
                &training,
                target_index,
                EvaluationContext::Training,
                fitness_function.as_ref(),
            );
            ind.fitness = Some(fitness);
        });
        #[cfg(feature = "vectorized")]
        new_population.par_iter_mut().for_each_init(
            || (
                Array1::<Fprec>::zeros(training_data.nrows()),
                Vec::<Array1<Fprec>>::new(),
                HashMemo::default(),
            ),
            |(scratch, pool, hash_memo), ind| {
            let individual = &ind.tree;
            let fitness = evaluate_individual(
                individual,
                training_data.view(),
                &target_vec,
                EvaluationContext::Training,
                params.fitness_function.as_ref(),
                scratch,
                pool,
                hash_memo,
            );
            ind.fitness = Some(fitness);
        });

        let cache_ratio = get_cache_hit_ratio();
        let diversity = calculate_diversity(&population);
        let gen_elapsed = gen_start.elapsed();

        if let Some(ref logger) = params.csv_logger {
            let metrics = CsvMetrics {
                best_fitness: Some(best_fitness.clone()),
                diversity: Some(diversity),
                training_fitness: Some(best_fitness.clone()),
                validation_fitness: Some(val_results.clone()),
                generation_time: Some(gen_elapsed),
                cache_hit_ratio: Some(cache_ratio),
                best_individual: Some(population[0].tree.describe()),
                population_size: Some(params.population_size),
                generation: Some(generation),
            };

            // Log only at specified generation steps and always the last generation
            if let Ok(mut logger) = logger.lock() && (generation % params.generation_logging_step == 0 || generation == params.generations - 1) {
                if let Err(e) = logger.log_generation(generation, &metrics) {
                    eprintln!("Errore nel salvataggio CSV: {}", e);
                }
            }
        }
        
        seen_hashes.clear();
        
        let mut combined_population = Vec::new();
        combined_population.extend(new_population);
        let mut removed: usize = 0;
        if params.age_limit > 0 {
            for ind in population.iter() {
                if ind.ttl > 0 {
                    combined_population.push(ind.clone());
                } else {
                    removed += 1;
                }
            }
        } else {
            combined_population.extend(population.clone());
        }


        params.notifier.notify(EvolutionEvent::GenerationComplete {
            generation,
            best_fitness: best_fitness.clone(),
            best_validation: val_results.clone(),
            best_individual: population[0].tree.describe().clone(),
            cache_hit_ratio: cache_ratio,
            diversity,
            elapsed: gen_start.elapsed(),
            removed,
        });
        
        if is_multi {
            population_pareto_sort(&mut combined_population, params.n_cores);
        } else {
            combined_population.sort_by(|a, b| {
                let wf = vec![Fprec::INFINITY];
                let a_fitness = a.fitness.as_ref().unwrap_or(&wf);
                let b_fitness = b.fitness.as_ref().unwrap_or(&wf);
                a_fitness
                    .partial_cmp(&b_fitness)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        population = combined_population[..params.population_size].to_vec();

        if params.age_limit > 0 {
            for ind in population.iter_mut() {
                ind.ttl -= 1;
            }
            // Keep the best individual TTL preserved
            population[0].ttl = params.age_limit;
        }
    }

    let best_individual = &population[0].tree;
    let best_fitness = population[0].fitness.as_ref().unwrap_or(&worst_fitness);
    let mut best_validation = Vec::new();
    #[cfg(not(feature = "vectorized"))]
    for val_metric in val_metrics.iter() {
        best_validation.push(evaluate_individual(
            &best_individual,
            &validation,
            target_index,
            EvaluationContext::Validation,
            val_metric.as_ref(),
        ));
    }
    #[cfg(feature = "vectorized")]
    for val_metric in params.val_metrics.iter() {
        best_validation.push(crate::evolution::evaluate_individual(
            &best_individual,
            validation_data.view(),
            &target_validation_vec,
            EvaluationContext::Validation,
            val_metric.as_ref(),
            &mut validation_scratch,
            &mut validation_pool,
            &mut validation_hash_memo,
        ));
    }

    let final_diversity = calculate_diversity(&population);
    let best_simp = simplify_individual(best_individual);
    let best_simp_str = best_simp.describe();

    params.notifier.notify(EvolutionEvent::EvolutionComplete {
        final_fitness: best_fitness.clone(),
        final_validation: best_validation.clone(),
        final_diversity,
        best_individual: best_individual.describe(),
        total_elapsed: start_time.elapsed(),
        best_individual_simp: best_simp_str,
    });

    Ok(())
}

fn population_pareto_sort(population: &mut Vec<Individual>, n_cores: usize) {
    // Prima calcola i fronti di Pareto
    let fronts = if population.len() > 5000 && n_cores > 4 {
        calculate_pareto_fronts_parallel(population)
    } else {
        calculate_pareto_fronts(population)
    };

    let mut individual_to_front = std::collections::HashMap::new();
    for (front_idx, front_indices) in fronts.iter().enumerate() {
        for &individual_idx in front_indices {
            let individual_hash = population[individual_idx].tree.calculate_hash();
            individual_to_front.insert(individual_hash, front_idx);
        }
    }

    let mut front_of = vec![usize::MAX; population.len()];
    for (front_idx, front_indices) in fronts.iter().enumerate() {
        for &individual_idx in front_indices {
            front_of[individual_idx] = front_idx;
        }
    }

    let wf = vec![Fprec::INFINITY];
    let mut order: Vec<usize> = (0..population.len()).collect();
    order.sort_by(|&a, &b| {
        let front_cmp = front_of[a].cmp(&front_of[b]);
        if front_cmp == std::cmp::Ordering::Equal {
            let a_fitness = population[a].fitness.as_ref().unwrap_or(&wf);
            let b_fitness = population[b].fitness.as_ref().unwrap_or(&wf);
            a_fitness
                .partial_cmp(b_fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        } else {
            front_cmp
        }
    });

    // Applica la permutazione riordinando `population` in place.
    apply_permutation(population, &order);
}

fn apply_permutation<T>(items: &mut Vec<T>, order: &[usize]) {
    debug_assert_eq!(items.len(), order.len());

    let mut pos: Vec<usize> = vec![0; order.len()];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        pos[old_idx] = new_idx;
    }
    for i in 0..items.len() {
        while pos[i] != i {
            let target = pos[i];
            items.swap(i, target);
            pos.swap(i, target);
        }
    }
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

pub fn calculate_pareto_fronts_parallel(population: &Vec<Individual>) -> Vec<Vec<usize>> {
    let n = population.len();
    let mut fronts = Vec::new();

    let domination_matrix = Arc::new(
        (0..n).into_par_iter()
            .map(|i| {
                (0..n).into_par_iter()
                    .map(|j| {
                        if i == j {
                            false
                        } else if let (Some(fitness_i), Some(fitness_j)) = 
                            (&population[i].fitness, &population[j].fitness) {
                            dominates(fitness_j, fitness_i)
                        } else {
                            false
                        }
                    })
                    .collect::<Vec<bool>>()
            })
            .collect::<Vec<Vec<bool>>>()
    );

    let mut remaining: Vec<usize> = (0..n).collect();
    
    while !remaining.is_empty() {
        let domination_counts: Vec<(usize, usize)> = remaining
            .par_iter()
            .map(|&idx| {
                let count = remaining.iter()
                    .filter(|&&other_idx| other_idx != idx && domination_matrix[idx][other_idx])
                    .count();
                (idx, count)
            })
            .collect();

        // Trova tutti gli individui con domination count = 0 (fronte corrente)
        let current_front: Vec<usize> = domination_counts
            .into_iter()
            .filter_map(|(idx, count)| if count == 0 { Some(idx) } else { None })
            .collect();

        if current_front.is_empty() {
            // Fallback: aggiungi tutti i rimanenti
            fronts.push(remaining);
            break;
        }

        // Rimuovi il fronte corrente dai rimanenti
        remaining.retain(|&idx| !current_front.contains(&idx));
        fronts.push(current_front);
    }

    fronts
}

fn tournament(rng: &mut impl Rng, pop_size: usize) -> usize {
    assert!(pop_size > 0);

    let nums = sample(rng, pop_size, min(7,pop_size));
    let selected = nums.iter().min().unwrap();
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
#[cfg(not(feature = "vectorized"))]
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
    data: ArrayView2<'_, Fprec>,
    target: &Vec<Fprec>,
    context: EvaluationContext,
    fitness_fn: &dyn FitnessFunction,
    out: &mut Array1<Fprec>,
    pool: &mut Vec<Array1<Fprec>>,
    hash_memo: &mut HashMemo,
) -> Vec<Fprec> {
    let predictions = individual.eval_batch_vectorized(data, context, out, pool, hash_memo);
    let pred_slice = out
        .as_slice()
        .expect("vectorized predictions should be contiguous");

    fitness_fn.evaluate(pred_slice, target, individual)
}

pub fn simplify_individual(node: &Node) -> Node {
    let simplifier = Simplifier::new()
        .with_max_passes(200)
        .with_aggressive(false);

    simplifier.simplify(node)
}
