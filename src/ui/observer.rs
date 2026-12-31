use std::sync::Arc;
use crate::result::TerminationReason;

/// Notification emitted during initialization, a generation or final evaluation.
#[derive(Debug, Clone)]
pub enum EvolutionEvent {
    /// Initialization is about to begin.
    PopulationInitStart {
        /// Requested population size.
        total_size: usize
    },
    /// A worker has evaluated another initial individual.
    PopulationInitProgress {
        /// Number evaluated so far. Concurrent notifications may arrive out of order.
        current: usize,
        /// Requested population size.
        total: usize
    },
    /// The initial population has been evaluated and ranked.
    PopulationInitComplete {
        /// Percentage of distinct tree hashes.
        diversity: f32,
        /// Time spent initializing the population.
        elapsed: std::time::Duration
    },
    /// The generation loop is about to begin.
    GenerationStart {
        /// Starting generation index, currently zero.
        generation: usize,
        /// Configured generation limit.
        total_generations: usize
    },
    /// Offspring have been evaluated. The reported leader precedes survivor selection.
    GenerationComplete {
        /// Zero-based generation index.
        generation: usize,
        /// Training objectives of the leading parent.
        best_fitness: Vec<f32>,
        /// Objective vectors for that parent in validation metric order.
        best_validation: Vec<Vec<f32>>,
        /// Expression of the leading parent, including fitted scaling.
        best_individual: String,
        /// Cumulative cache hit percentage.
        cache_hit_ratio: f32,
        /// Percentage of distinct tree hashes in the parent population.
        diversity: f32,
        /// Time since this generation began, measured before survivor selection.
        elapsed: std::time::Duration,
        /// Parents discarded because their lifetime expired.
        removed: usize,
    },
    /// Final scores and stopping information are available.
    EvolutionComplete {
        /// Training objectives of the selected model.
        final_fitness: Vec<f32>,
        /// Validation objective vectors in metric order.
        final_validation: Vec<Vec<f32>>,
        /// Percentage of distinct tree hashes in the final population.
        final_diversity: f32,
        /// Final expression including any linear scaling, before display simplification.
        best_individual: String,
        /// Time since initialization began.
        total_elapsed: std::time::Duration,
        /// Simplified expression for display.
        best_individual_simp: String,
        /// Condition that stopped evolution.
        termination_reason: TerminationReason,
        /// Completed generations, excluding initialization.
        generations_completed: usize,
    },
}

/// Receives events during initialization, evolution and final evaluation.
///
/// Initialization can report progress from several worker threads at once.
/// Synchronize shared state and keep handlers short, as the caller waits
/// for each notification to finish.
///
/// # Example
///
/// Collect the stopping condition and generation count in a custom observer.
///
/// ```
/// use rustgp::ui::{EvolutionEvent, EvolutionNotifier, EvolutionObserver};
/// use rustgp::{fit_data, Config, TerminationReason};
/// use std::sync::{mpsc, Arc};
///
/// struct Reporter(mpsc::Sender<(TerminationReason, usize)>);
///
/// impl EvolutionObserver for Reporter {
///     fn notify(&self, event: EvolutionEvent) {
///         if let EvolutionEvent::EvolutionComplete {
///             termination_reason, generations_completed, ..
///         } = event {
///             let _ = self.0.send((termination_reason, generations_completed));
///         }
///     }
/// }
///
/// let (tx, rx) = mpsc::channel();
/// let mut notifier = EvolutionNotifier::new();
/// notifier.add_observer(Arc::new(Reporter(tx)));
/// let config = Config {
///     pop: Some(16),
///     generations: Some(2),
///     cores: Some(1),
///     fset: Some(vec!["add".into(), "mul".into()]),
///     ..Config::default()
/// };
/// let x = vec![vec![1.0], vec![2.0], vec![3.0]];
/// fit_data(&x, &[2.0, 4.0, 6.0], None, None, &config, notifier)?;
/// assert_eq!(rx.try_recv()?, (TerminationReason::MaxGenerations, 2));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait EvolutionObserver: Send + Sync {
    /// Handles one event on the thread that emitted it.
    fn notify(&self, event: EvolutionEvent);
}

/// Dispatches evolution events to registered observers.
///
/// Cloning a notifier copies its list of shared observers. Subsequent
/// registrations affect only the notifier on which they are made.
///
/// # Example
///
/// Register the built-in progress display before calling [`crate::fit_data`].
/// To run silently, pass an empty notifier instead.
///
/// ```
/// use rustgp::ui::{EvolutionNotifier, ProgressBarObserver};
/// use std::sync::Arc;
///
/// let mut notifier = EvolutionNotifier::new();
/// let progress = ProgressBarObserver::new(false, false);
/// notifier.add_observer(Arc::new(progress));
/// ```
#[derive(Clone)]
pub struct EvolutionNotifier {
    observers: Vec<Arc<dyn EvolutionObserver>>,
}

impl EvolutionNotifier {
    /// Creates a notifier with no observers, suitable for a silent run.
    pub fn new() -> Self {
        Self {
            observers: Vec::new(),
        }
    }

    /// Appends an observer. Registering it twice delivers each event twice.
    pub fn add_observer(&mut self, observer: Arc<dyn EvolutionObserver>) {
        self.observers.push(observer);
    }

    /// Synchronously delivers a clone of the event to each observer in registration order.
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
