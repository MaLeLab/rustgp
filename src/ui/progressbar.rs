use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use crate::types::Fprec;
use crate::ui::observer::{EvolutionEvent, EvolutionObserver};
use std::sync::{Arc, Mutex};
use crate::utils::format_fitness_value;

pub struct ProgressBarObserver {
    no_progress: bool,
    stdout: bool,
    init_pb: Arc<Mutex<Option<ProgressBar>>>,
    evolution_pb: Arc<Mutex<Option<ProgressBar>>>,
}

impl ProgressBarObserver {
    pub fn new(no_progress: bool, stdout: bool) -> Self {
        Self {
            no_progress,
            stdout,
            init_pb: Arc::new(Mutex::new(None)),
            evolution_pb: Arc::new(Mutex::new(None)),
        }
    }

    fn create_draw_target(&self) -> ProgressDrawTarget {
        if self.no_progress {
            ProgressDrawTarget::hidden()
        } else if self.stdout {
            ProgressDrawTarget::stdout()
        } else {
            ProgressDrawTarget::stderr()
        }
    }
}

impl EvolutionObserver for ProgressBarObserver {
    fn notify(&self, event: EvolutionEvent) {
        if self.no_progress {
            // Gestione modalità no-progress
            match event {
                EvolutionEvent::PopulationInitComplete { diversity, elapsed } => {
                    println!("✅ Popolazione iniziale creata e valutata!");
                    println!("🌈 Diversità iniziale: {:.1}%", diversity);
                    println!("⏱️  Tempo inizializzazione: {:.2}s", elapsed.as_secs_f64());
                }
                EvolutionEvent::GenerationStart { generation: _, total_generations: _ } => {
                    println!("\n🚀 === INIZIO EVOLUZIONE ===");
                }
                EvolutionEvent::GenerationComplete {
                    generation,
                    best_fitness,
                    best_validation,
                    best_individual,
                    cache_hit_ratio,
                    diversity,
                    elapsed: _,
                } => {
                    let fitness_display = format_fitness_value(&best_fitness);
                    let fitness_val_display = format_fitness_value(&best_validation);
                    println!(
                        "gen: {} | {} | {} | Cache: {:.1}% | Div: {:.1}%",
                        generation, fitness_display, fitness_val_display, cache_hit_ratio, diversity
                    );
                }
                EvolutionEvent::EvolutionComplete {
                    final_fitness,
                    final_validation,
                    final_diversity,
                    best_individual,
                    total_elapsed,
                } => {
                    println!("\n🎯 === RISULTATI FINALI ===");
                    println!(
                        "⏱️  Tempo totale: {}h {}m {:.2}s",
                        total_elapsed.as_secs() / 3600,
                        (total_elapsed.as_secs() % 3600) / 60,
                        total_elapsed.as_secs_f64() % 60.0
                    );
                    println!("🏆 Migliore fitness: {}", format_fitness_value(&final_fitness));
                    println!("🏆 Migliore validation: {}", format_fitness_value(&final_validation));
                    println!("🌈 Diversità finale: {:.1}%", final_diversity);
                    println!("🧮 Migliore individuo: {}", best_individual);
                }
                _ => {}
            }
            return;
        }

        // Gestione modalità con progress bar
        match event {
            EvolutionEvent::PopulationInitStart { total_size } => {
                let pb = ProgressBar::new(total_size as u64);
                pb.set_draw_target(self.create_draw_target());
                if let Ok(style) = ProgressStyle::with_template(
                    "🔬 Creazione popolazione: [{bar:30.cyan/blue}] {pos}/{len} individui ({eta})",
                ) {
                    pb.set_style(style.progress_chars("█▉▊▋▌▍▎▏ "));
                }
                *self.init_pb.lock().unwrap() = Some(pb);
            }
            EvolutionEvent::PopulationInitProgress { current, total: _ } => {
                if let Some(pb) = self.init_pb.lock().unwrap().as_ref() {
                    pb.set_position(current as u64);
                }
            }
            EvolutionEvent::PopulationInitComplete { diversity, elapsed } => {
                if let Some(pb) = self.init_pb.lock().unwrap().as_ref() {
                    pb.finish_and_clear();
                }
                println!("✅ Popolazione iniziale creata e valutata!");
                println!("🌈 Diversità iniziale: {:.1}%", diversity);
                println!("⏱️  Tempo inizializzazione: {:.2}s", elapsed.as_secs_f64());
            }
            EvolutionEvent::GenerationStart { generation: _, total_generations } => {
                let pb = ProgressBar::new(total_generations as u64);
                pb.set_draw_target(self.create_draw_target());
                if let Ok(style) = ProgressStyle::with_template(
                    "🧬 Gen: {pos:>3}/{len} [{bar:35.green/red}] Best: {msg} | Tempo: {elapsed_precise}",
                ) {
                    pb.set_style(style.progress_chars("██▇▆▅▄▃▂  "));
                }
                println!("\n🚀 === INIZIO EVOLUZIONE ===");
                *self.evolution_pb.lock().unwrap() = Some(pb);
            }
            EvolutionEvent::GenerationComplete {
                generation,
                best_fitness,
                best_validation,
                best_individual,
                cache_hit_ratio,
                diversity,
                elapsed: _,
            } => {
                let fitness_display = format_fitness_value(&best_fitness);
                let fitness_val_display = format_fitness_value(&best_validation);
                
                if let Some(pb) = self.evolution_pb.lock().unwrap().as_ref() {
                    pb.set_message(format!(
                        "{} | {} | Cache: {:.1}% | Div: {:.1}%",
                        fitness_display, fitness_val_display, cache_hit_ratio, diversity
                    ));
                    pb.set_position(generation as u64);
                }
            }
            EvolutionEvent::EvolutionComplete {
                final_fitness,
                final_validation,
                final_diversity,
                best_individual,
                total_elapsed,
            } => {
                if let Some(pb) = self.evolution_pb.lock().unwrap().as_ref() {
                    pb.finish_with_message("Evolution completed!");
                }
                println!("\n🎯 === RISULTATI FINALI ===");
                println!(
                    "⏱️  Tempo totale: {}h {}m {:.2}s",
                    total_elapsed.as_secs() / 3600,
                    (total_elapsed.as_secs() % 3600) / 60,
                    total_elapsed.as_secs_f64() % 60.0
                );
                println!("🏆 Migliore fitness: {}", format_fitness_value(&final_fitness));
                println!("🏆 Migliore validation: {}", format_fitness_value(&final_validation));
                println!("🌈 Diversità finale: {:.1}%", final_diversity);
                println!("🧮 Migliore individuo: {}", best_individual);
            }
            _ => {}
        }
    }
}

