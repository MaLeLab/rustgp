use rand::Rng;
use crate::config::DifferentialEvolutionConfig;

pub(crate) fn optimize_constants<O,P>(rng: &mut impl Rng, constants: &mut [f32], mut objective: O, de_config: &DifferentialEvolutionConfig) -> P
where O: FnMut(&[f32]) -> (f32, P) {
    debug_assert!(!constants.is_empty());
    /*  
     *  Differential evolution (DE)
     *  We implement a steady state classical diffential evolution.
     *  For every individuals X we extract three vectors a, b, and c from the population.
     *  We compute a + F(b-c) as the donor vector (F is a constant usually in [0, 2]), then
     *  we perfom a differential crossover to obtain a trial vector V. We keep the one beyween
     *  X and V with the best fitness.
     *  We use a steady state algorithm to reduce allocations and to be able to use immediately
     *  the newly created individuals.
     *  We use DE because it is quite simple and works reasonably well in many continuous cases.
     */
    let individual_len = constants.len();
    let mut pop: Vec<f32> = vec![0.0; de_config.pop_size * individual_len];
    let mut fit: Vec<f32> = vec! [0.0; de_config.pop_size];
    let mut payloads: Vec<P> = Vec::with_capacity(de_config.pop_size);
    let (initial_fit, payload) = objective(constants);
    // Allow easy iteration over all individuals by breaking the matrix in a series of equally-sized chunks
    let mut mut_individuals = pop.chunks_exact_mut(individual_len);
    // Initialize the first individuals as the existing constants
    mut_individuals.next().unwrap().copy_from_slice(&constants);
    fit[0] = initial_fit;
    payloads.push(payload);
    for (i, ind) in mut_individuals.enumerate() {
        for (gene, seed_gene) in ind.iter_mut().zip(constants.iter()) {
            let perturbation: f32 = de_config.perturbation * 2.0 * (rng.random::<f32>()-0.5);
            *gene = *seed_gene + perturbation;
        }
        let (f, p) = objective(ind);
        fit[i+1] = f;
        payloads.push(p);
    }
    let mut trial = vec![0.0; individual_len];
    for i in 0..de_config.trials {
        let idx = i%de_config.pop_size;
        let x = &pop[idx*individual_len .. (idx+1)*individual_len];
        let idx_a = loop {let i = rng.random_range(0..de_config.pop_size); if i != idx {break i;}};
        let a = &pop[idx_a*individual_len .. (idx_a+1)*individual_len];
        let idx_b = loop {let i = rng.random_range(0..de_config.pop_size); if i != idx && i != idx_a {break i;}};
        let b = &pop[idx_b*individual_len .. (idx_b+1)*individual_len];
        let idx_c = loop {let i = rng.random_range(0..de_config.pop_size); if i != idx && i != idx_a && i != idx_b {break i;}};
        let c = &pop[idx_c*individual_len .. (idx_c+1)*individual_len];
        let i_forced = rng.random_range(0..individual_len);
        for (((((t, &a), &b), &c), &x), i) in trial.iter_mut().zip(a).zip(b).zip(c).zip(x).zip(0..individual_len) {
            *t = if i == i_forced || rng.random::<f32>() < de_config.cross_prob { a + de_config.f * (b - c) } else { x };
        }
        let new_fit = objective(&trial);
        if  new_fit.0 <= fit[idx] {
            pop[idx*individual_len .. (idx+1)*individual_len].copy_from_slice(&trial);
            (fit[idx], payloads[idx]) = new_fit;
        }
    }

    let mut best_fit = fit[0];
    let mut best_idx = 0;
    for idx in 1..de_config.pop_size {
        if fit[idx] < best_fit {
            best_fit = fit[idx];
            best_idx = idx;
        }
    }
    constants.copy_from_slice(&pop[best_idx*individual_len .. (best_idx+1)*individual_len]);
    payloads.swap_remove(best_idx)
}