use crate::ui::observer::{EvolutionEvent, EvolutionObserver};

pub struct EmptyObserver {
    _no_progress: bool,
    _stdout: bool,
}

impl EmptyObserver {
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