use std::sync::Arc;
use crate::result::TerminationReason;

#[derive(Debug, Clone)]
pub enum EvolutionEvent {
    PopulationInitStart { total_size: usize },
    PopulationInitProgress { current: usize, total: usize },
    PopulationInitComplete {
        diversity: f32,
        elapsed: std::time::Duration
    },
    GenerationStart { generation: usize, total_generations: usize },
    GenerationComplete {
        generation: usize,
        best_fitness: Vec<f32>,
        best_validation: Vec<Vec<f32>>,
        best_individual: String,
        cache_hit_ratio: f32,
        diversity: f32,
        elapsed: std::time::Duration,
        removed: usize,
    },
    EvolutionComplete {
        final_fitness: Vec<f32>,
        final_validation: Vec<Vec<f32>>,
        final_diversity: f32,
        best_individual: String,
        total_elapsed: std::time::Duration,
        best_individual_simp: String,
        termination_reason: TerminationReason,
        generations_completed: usize,
    },
}

pub trait EvolutionObserver: Send + Sync {
    fn notify(&self, event: EvolutionEvent);
}

#[derive(Clone)]
pub struct EvolutionNotifier {
    observers: Vec<Arc<dyn EvolutionObserver>>,
}

impl EvolutionNotifier {
    pub fn new() -> Self {
        Self {
            observers: Vec::new(),
        }
    }

    pub fn add_observer(&mut self, observer: Arc<dyn EvolutionObserver>) {
        self.observers.push(observer);
    }

    pub fn notify(&self, event: EvolutionEvent) {
        for observer in &self.observers {
            observer.notify(event.clone());
        }
    }
}

impl Default for EvolutionNotifier {
    fn default() -> Self {
        Self::new()
    }
}
