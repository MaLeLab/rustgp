use crate::result::{EvolutionResult, TerminationReason};
use std::cmp::min;
use crate::nodes::{Coefficients, Individual};
use crate::fitness::FitnessFunction;
use crate::nodes::VectorizedEval;
use crate::nodes::{EvaluationContext, Node, dominates, EvalCache, Simplifier};
use crate::operations::{crossover, mutate, ramped_half_and_half};
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use crate::logger::CsvMetrics;
use ndarray::{Array1, Array2, ArrayView2};
use rand::seq::index::sample;
use crate::config::EvolutionParams;
use crate::linear::linear_scale;
use crate::nodes::core::{extract_constants, HashMemo, apply_constants};
use crate::optimization::optimize_constants;
use crate::ui::EvolutionEvent;

pub(crate) fn evolve(
    training_data: &Array2<f32>,
    target_vec: &[f32],
    validation_data: &Array2<f32>,
    target_validation_vec: &[f32],
    params: EvolutionParams,
    mut rng: &mut StdRng,
    cache_size: usize,
) -> Result<EvolutionResult, Box<dyn std::error::Error + Send + Sync>> {
    let params = params.validate()?;
    let start_time = Instant::now();
    let cache = EvalCache::new(cache_size);
    params.notifier.notify(EvolutionEvent::PopulationInitStart {
        total_size: params.population_size
    });


    let mut validation_scratch = Array1::<f32>::zeros(validation_data.nrows());
    let mut validation_pool: Vec<Array1<f32>> = Vec::new();
    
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
                tobe.push(new_individual(candidate, &params));
            }
        }
        let seeds: Vec<u64> = (0..tobe.len()).map(|_| rng.random::<u64>()).collect();
        tobe.par_iter_mut().enumerate().for_each_init(
            || (
                Array1::<f32>::zeros(training_data.nrows()),
                Vec::<Array1<f32>>::new(),
                HashMemo::default(),
            ),
            |(scratch, pool, hash_memo), (index, mut ind)| {
                let mut rng_train = StdRng::seed_from_u64(seeds[index]);
                evaluate_train(&params, &target_vec, training_data, scratch, pool, hash_memo, &cache, &mut ind, &mut rng_train);
                let current = created_individuals.fetch_add(1, Ordering::Relaxed) + 1;

                params.notifier.notify(EvolutionEvent::PopulationInitProgress {
                    current,
                    total: params.population_size,
                });
            }
        );
        population.extend(tobe);
    }

    population_pareto_sort(&mut population, params.fitness_function.n_objectives());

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

    let mut termination_reason = TerminationReason::MaxGenerations;
    let mut generations_completed = 0;

    for generation in 0..params.generations {
        if params.max_time.is_some_and(|t| start_time.elapsed() >= t) {
            termination_reason = TerminationReason::MaxTime;
            break;
        }

        let gen_start = Instant::now();
        let best_fitness = population[0].fitness.clone().expect("No fitness found for best individual");
        let best_descr = scaled_tree(population[0].tree.clone(), population[0].coefficients).describe();
        let mut val_results = Vec::new();
        
        for val_metric in params.val_metrics.iter() {
            let mut validation_hash_memo = HashMemo::default();
            let tree = &population[0].tree;
            let coefficients = population[0].coefficients;
            let (f, _) = evaluate_individual(
                tree,
                validation_data.view(),
                &target_validation_vec,
                EvaluationContext::Validation,
                val_metric.as_ref(),
                &mut validation_scratch,
                &mut validation_pool,
                &mut validation_hash_memo,
                &cache,
                coefficients,
            );
            val_results.push(f);
        }

        let mut new_population: Vec<Individual> = Vec::with_capacity(params.population_size*2+1);
        let mut seen_hashes: HashSet<u64> = HashSet::new();

        while new_population.len() < params.population_size {
            let what: f32 = rng.random();
            let cross_prob_threshold = params.crossover_probability;
            let mutation_prob_threshold  = params.crossover_probability + params.mutation_probability;
            if what < cross_prob_threshold {
                let selected_first = tournament(&mut rng, params.population_size, params.tournament_size);
                let selected_second = tournament(&mut rng, params.population_size, params.tournament_size);
                let mut first = population[selected_first].tree.clone();
                let mut second = population[selected_second].tree.clone();
                let (mut first_offspring, mut second_offspring) =
                    crossover(&mut rng, &mut first, &mut second, params.max_depth, params.depth_wise_sampling);
                if is_new(&first_offspring, &mut seen_hashes) {
                    if params.simplify {
                        first_offspring = simplify_individual(&first_offspring);
                    }
                    new_population.push(new_individual(first_offspring, &params));
                }
                if is_new(&second_offspring, &mut seen_hashes) {
                    if params.simplify {
                        second_offspring = simplify_individual(&second_offspring);
                    }
                    new_population.push(new_individual(second_offspring, &params));
                }
            } else if what < mutation_prob_threshold {
                let selected = tournament(&mut rng, params.population_size, params.tournament_size);
                let mut individual = population[selected].tree.clone();
                individual = mutate(&mut rng, &mut individual, &params.variables, params.fset.as_deref(), params.max_depth, params.depth_wise_sampling);
                if is_new(&individual, &mut seen_hashes) {
                    new_population.push(new_individual(individual, &params));
                }
            } else {
                let individual = ramped_half_and_half(&mut rng, params.init_min_depth, params.init_max_depth, &params.variables, params.fset.as_deref());
                new_population.push(new_individual(individual, &params));
            }
        }

        let seeds: Vec<u64> = (0..new_population.len()).map(|_| rng.random::<u64>()).collect();
        new_population.par_iter_mut().enumerate().for_each_init(
            || (
                Array1::<f32>::zeros(training_data.nrows()),
                Vec::<Array1<f32>>::new(),
                HashMemo::default(),
            ),
            |(scratch, pool, hash_memo), (index, mut ind)| {
                let mut rng_train = StdRng::seed_from_u64(seeds[index]);
                evaluate_train(&params, &target_vec, training_data, scratch, pool, hash_memo, &cache, &mut ind, &mut rng_train);
        });

        let cache_ratio = cache.hit_ratio();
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
                best_individual: Some(best_descr.clone()),
                population_size: Some(params.population_size),
                generation: Some(generation),
            };

            // Log only at specified generation steps and always the last generation
            if let Ok(mut logger) = logger.lock() && (generation % params.generation_logging_step == 0 || generation == params.generations - 1) {
                logger.log_generation(generation, &metrics)?;
            }
        }
        
        seen_hashes.clear();

        let mut removed: usize = 0;
        if params.age_limit > 0 {
            population.retain(|ind|ind.ttl>0);
            removed = params.population_size - population.len();
        }
        new_population.extend(population);


        params.notifier.notify(EvolutionEvent::GenerationComplete {
            generation,
            best_fitness: best_fitness.clone(),
            best_validation: val_results.clone(),
            best_individual: best_descr,
            cache_hit_ratio: cache_ratio,
            diversity,
            elapsed: gen_start.elapsed(),
            removed,
        });

        population_pareto_sort(&mut new_population, params.fitness_function.n_objectives());
        new_population.truncate(params.population_size);
        population = new_population;

        if params.age_limit > 0 {
            for ind in population.iter_mut() {
                ind.ttl -= 1;
            }
            // Keep the best individual TTL preserved
            population[0].ttl = params.age_limit;
        }
        generations_completed += 1;
    }

    let mut best_individual = population[0].tree.clone();
    let best_fitness = population[0].fitness.clone().expect("No fitness found for best individual");
    let best_coefficients = population[0].coefficients;
    let mut best_validation = Vec::new();

    for val_metric in params.val_metrics.iter() {
        let mut validation_hash_memo = HashMemo::default();

        let (f, _ ) = evaluate_individual(
            &best_individual,
            validation_data.view(),
            &target_validation_vec,
            EvaluationContext::Validation,
            val_metric.as_ref(),
            &mut validation_scratch,
            &mut validation_pool,
            &mut validation_hash_memo,
            &cache,
            best_coefficients
        );
        best_validation.push(f);
    }

    let final_diversity = calculate_diversity(&population);
    best_individual = scaled_tree(best_individual, best_coefficients);
    let best_simp = simplify_individual(&best_individual);
    let best_simp_str = best_simp.describe();

    let elapsed = start_time.elapsed();

    let result = EvolutionResult {
        feature_count: training_data.ncols(),
        feature_names: params.variables.names,
        best: best_simp_str.clone(),
        fitness: best_fitness.clone(),
        tree: best_individual.clone(),
        termination_reason,
        generations_completed,
        elapsed,
    };

    params.notifier.notify(EvolutionEvent::EvolutionComplete {
        final_fitness: best_fitness.clone(),
        final_validation: best_validation.clone(),
        final_diversity,
        best_individual: best_individual.describe(),
        total_elapsed: start_time.elapsed(),
        best_individual_simp: best_simp_str,
        termination_reason,
        generations_completed,
    });

    Ok(result)
}

fn individual_comparator(a: &Individual, b: &Individual) -> std::cmp::Ordering {
    let a_fitness = a.fitness.as_ref().expect("Individual with no fitness");
    let b_fitness = b.fitness.as_ref().expect("Individual with no fitness");
    a_fitness
        .partial_cmp(b_fitness)
        .expect("Fitness comparison failed")
}

fn population_pareto_sort(population: &mut Vec<Individual>, n_objectives: usize) {
    assert!(n_objectives > 0);

    population.sort_by(individual_comparator);

    if n_objectives == 1 {
        return
    }

    let mut fronts: Vec<usize> = Vec::with_capacity(population.len());
    let mut front_elements = Vec::new();
    for individual in population.iter() {
        let fitness = individual.fitness.as_ref().expect("Individual with no fitness");
        let front = if n_objectives == 2 {
            front_of_last_dominates(&front_elements, fitness)
        } else {
            front_of_all_dominated(&front_elements, fitness)
        };

        if front == front_elements.len() {
            front_elements.push(vec![fitness]);
        } else {
            front_elements[front].push(fitness);
        }
        fronts.push(front);

    }
    sort_by_front(population, &fronts, front_elements.len());

}

fn front_of_last_dominates(front_elements: &[Vec<&[f32]>], fitness: &[f32]) -> usize{
    front_elements.partition_point(|front| dominates(
        front.last().expect("No last element of front"),
        fitness)
    )
}

fn front_of_all_dominated(front_elements: &[Vec<&[f32]>], fitness: &[f32]) -> usize {
    front_elements.partition_point(|front|{
        front.iter().any(|f| dominates(f, fitness))
    })
}

fn sort_by_front(population: &mut Vec<Individual>, front_of: &[usize], front_number: usize) {
    debug_assert_eq!(front_of.len(), population.len());

    let mut front_dimensions = vec![0; front_number];
    for front in front_of.iter() {
        front_dimensions[*front] += 1;
    }
    let mut start_at: Vec<usize> = vec![0; front_number];
    for i in 1..front_number {
        start_at[i] = start_at[i-1] + front_dimensions[i-1];
    }
    let mut order = vec![0; population.len()];
    for i in 0..population.len() {
        order[start_at[front_of[i]]] = i;
        start_at[front_of[i]] += 1;
    }
    apply_permutation(population, &order);
}

fn apply_permutation(items: &mut Vec<Individual>, order: &[usize]) {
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


fn tournament(rng: &mut impl Rng, pop_size: usize, tournament_size: usize) -> usize {
    assert!(pop_size > 0);

    let nums = sample(rng, pop_size, min(tournament_size,pop_size));
    let selected = nums.iter().min().unwrap();
    selected
}

fn calculate_diversity(population: &Vec<Individual>) -> f32 {
    let mut unique_hashes = HashSet::new();

    for individual in population {
        let hash = individual.tree.calculate_hash();
        unique_hashes.insert(hash);
    }

    let diversity_percentage = (unique_hashes.len() as f32 / population.len() as f32) * 100.0;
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

fn evaluate_train(
    params: &EvolutionParams,
    target_vec: &[f32],
    training_data: &Array2<f32>,
    scratch: &mut Array1<f32>,
    pool: &mut Vec<Array1<f32>>,
    hash_memo: &mut HashMemo,
    cache: &EvalCache,
    ind: &mut Individual,
    rng: &mut impl Rng) {

    let p = if params.optimize_constants && rng.random::<f32>() < params.optimize_probability{
        let mut constants = Vec::<f32>::new();
        extract_constants(&ind.tree, &mut constants);
        if !constants.is_empty() {
            let coefficients = ind.coefficients;
            let objective = |c: &[f32]| {
                apply_constants(&mut ind.tree, c, &mut 0usize);
                hash_memo.clear();
                let (fitness, coeff) = evaluate_individual(
                    &ind.tree,
                    training_data.view(),
                    target_vec,
                    EvaluationContext::Training,
                    params.fitness_function.as_ref(),
                    scratch,
                    pool,
                    hash_memo,
                    cache,
                    coefficients,
                );
                (fitness[0], (fitness, coeff))
            };
            let (fitness, coeff) = optimize_constants(rng, &mut constants, objective, &params.de_config);
            apply_constants(&mut ind.tree, &constants, &mut 0usize);
            hash_memo.clear();
            Some((fitness, coeff))
        } else {
            None
        }
    } else {
        None
    };

   let (fitness, coeff) = match p {
       Some((fitness, coeff)) => {
           (fitness, coeff)
       },
       None => {
           let individual = &ind.tree;
           let coefficients = ind.coefficients;
           let (fitness, coeff) = evaluate_individual(
               individual,
               training_data.view(),
               target_vec,
               EvaluationContext::Training,
               params.fitness_function.as_ref(),
               scratch,
               pool,
               hash_memo,
               cache,
               coefficients,
           );
           (fitness, coeff)
       }
    };
   ind.fitness = Some(fitness);
   ind.coefficients = coeff;

}

fn evaluate_individual(
    individual: &Node,
    data: ArrayView2<'_, f32>,
    target: &[f32],
    context: EvaluationContext,
    fitness_fn: &dyn FitnessFunction,
    out: &mut Array1<f32>,
    pool: &mut Vec<Array1<f32>>,
    hash_memo: &mut HashMemo,
    cache: &EvalCache,
    mut coefficients: Option<Coefficients>,
) -> (Vec<f32>, Option<Coefficients>) {
    let _ = individual.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

    if let Some(mut c) = coefficients {
        if context == EvaluationContext::Training{
            let pred_slice = out
                .as_slice()
                .expect("vectorized predictions should be contiguous");
            let (a, b) = linear_scale(pred_slice, target);
            c= Coefficients{a, b};
            coefficients = Some(c);
        }
        out.mapv_inplace(|x| x*c.b + c.a);
    }

    let pred_slice = out
        .as_slice()
        .expect("vectorized predictions should be contiguous");
    (fitness_fn.evaluate(pred_slice, target, individual), coefficients)
}

pub(crate) fn simplify_individual(node: &Node) -> Node {
    let simplifier = Simplifier::new()
        .with_max_passes(200)
        .with_aggressive(false);

    simplifier.simplify(node)
}

fn scaled_tree(tree: Node, coefficients: Option<Coefficients>) -> Node {
    if let Some(c) = coefficients {
        return Node::Sum(
            Box::new(Node::Constant(c.a)),
            Box::new(Node::Mul(
                Box::new(Node::Constant(c.b)),
                Box::new(tree)
            ))
        );
    }
    tree
}

fn new_individual(individual: Node, params: &EvolutionParams) -> Individual {
    let coefficients = if params.linear_scaling {
        Some(Coefficients{a: 0.0, b: 1.0})
    } else {
        None
    };
    Individual {
        tree: individual,
        fitness: None,
        ttl: params.age_limit,
        coefficients,
    }
}