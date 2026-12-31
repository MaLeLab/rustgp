use crate::ui::observer::{EvolutionEvent, EvolutionObserver};

/// An observer that discards every event.
pub struct EmptyObserver {
    _no_progress: bool,
    _stdout: bool,
}

impl EmptyObserver {
    /// Creates a silent observer. Both flags are accepted for compatibility and have no effect.
    pub fn new(_no_progress: bool, _stdout: bool) -> Self {
        Self {
            _no_progress,
            _stdout,
        }
    }
}

impl EvolutionObserver for EmptyObserver {
    fn notify(&self, _event: EvolutionEvent) {

    }
}