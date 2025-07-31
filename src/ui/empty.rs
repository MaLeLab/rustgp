use crate::ui::observer::{EvolutionEvent, EvolutionObserver};

pub struct EmptyObserver {
    no_progress: bool,
    stdout: bool,
}

impl EmptyObserver {
    pub fn new(no_progress: bool, stdout: bool) -> Self {
        Self {
            no_progress,
            stdout,
        }
    }
}

impl EvolutionObserver for EmptyObserver {
    fn notify(&self, event: EvolutionEvent) {

    }
}