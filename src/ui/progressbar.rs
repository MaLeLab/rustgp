use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};

use std::sync::{Arc, Mutex};
use crossterm::style::Stylize;
use crate::ui::{EvolutionEvent, EvolutionObserver};
use crate::{footer, header, surround};
use crate::logger::format_fitness_value;
use crate::utils::{b, k, v};

/// Displays population initialization, evolution progress and a final summary.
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
pub struct ProgressBarObserver {
    no_progress: bool,
    stdout: bool,
    init_pb: Arc<Mutex<Option<ProgressBar>>>,
    evolution_pb: Arc<Mutex<Option<ProgressBar>>>,
}

impl ProgressBarObserver {
    /// Creates a terminal progress reporter.
    ///
    /// Set `no_progress` to print plain status lines instead of progress bars.
    /// Set `stdout` to draw bars on standard output instead of standard error.
    /// Status lines and summaries always go to standard output.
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
            // Handle no-progress mode
            match event {
                EvolutionEvent::PopulationInitComplete { diversity, elapsed } => {
                    println!("Initial population created and evaluated!");
                    println!("Initial diversity: {:.1}%", diversity);
                    println!("⏱Initialization time: {:.2}s", elapsed.as_secs_f64());
                }
                EvolutionEvent::GenerationStart { generation: _, total_generations: _ } => {
                    println!("\n=== EVOLUTION START ===");
                }
                EvolutionEvent::GenerationComplete {
                    generation,
                    best_fitness,
                    best_validation,
                    best_individual: _,
                    cache_hit_ratio,
                    diversity,
                    elapsed: _,
                    removed: _,
                } => {
                    let fitness_display = format_fitness_value(&best_fitness);
                    let fitness_val_display = best_validation.iter().map(|v| format_fitness_value(v)).collect::<Vec<_>>().join(" ");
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
                    best_individual_simp: _,
                    termination_reason: _,
                    generations_completed: _

                } => {
                    println!("\n=== FINAL RESULTS ===");
                    println!(
                        " Total time: {}h {}m {:.2}s",
                        total_elapsed.as_secs() / 3600,
                        (total_elapsed.as_secs() % 3600) / 60,
                        total_elapsed.as_secs_f64() % 60.0
                    );
                    println!("Best fitness: {}", format_fitness_value(&final_fitness));
                    println!("Best validation: {}", final_validation.iter().map(|v| format_fitness_value(v)).collect::<Vec<_>>().join(" "));
                    println!("Final diversity: {:.1}%", final_diversity);
                    println!("Best individual: {}", best_individual);
                }
                _ => {}
            }
            return;
        }

        // Handle progress bar mode
        match event {
            EvolutionEvent::PopulationInitStart { total_size } => {
                let pb = ProgressBar::new(total_size as u64);
                pb.set_draw_target(self.create_draw_target());
                if let Ok(style) = ProgressStyle::with_template(
                    "Creating population: [{bar:30.cyan/blue}] {pos}/{len} individuals ({eta})",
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
                println!("{}", b(&header!("Initial population")));
                println!("{}",surround!("Initial population created and evaluated!".green()));
                println!("{}",surround!(k("  Initial diversity:"), v(format!("{:.1}%", diversity))));
                println!("{}",surround!(k("  Initialization time:"), v(format!("{:.2}s", elapsed.as_secs_f64()))));
                println!("{}", b(&footer!()));
            }
            EvolutionEvent::GenerationStart { generation: _, total_generations } => {
                let pb = ProgressBar::new(total_generations as u64);
                pb.set_draw_target(self.create_draw_target());
                if let Ok(style) = ProgressStyle::with_template(
                    "Gen: {pos:>3}/{len} [{bar:35.green/red}] Best: {msg} | Time: {elapsed_precise}",
                ) {
                    pb.set_style(style.progress_chars("██▇▆▅▄▃▂  "));
                }
                println!("\n{}","=== EVOLUTION START ===".green().bold());
                *self.evolution_pb.lock().unwrap() = Some(pb);
            }
            EvolutionEvent::GenerationComplete {
                generation,
                best_fitness,
                best_validation,
                best_individual: _,
                cache_hit_ratio,
                diversity,
                elapsed: _,
                removed
            } => {
                let fitness_display = format_fitness_value(&best_fitness);
                let fitness_val_display = best_validation.iter().map(|v| format_fitness_value(v)).collect::<Vec<_>>().join(" ");
                
                if let Some(pb) = self.evolution_pb.lock().unwrap().as_ref() {
                    pb.set_message(format!(
                        "{} | {} | Cache: {:.1}% | Div: {:.1}% | Removed: {}",
                        fitness_display, fitness_val_display, cache_hit_ratio, diversity, removed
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
                best_individual_simp,
                termination_reason: _,
                generations_completed: _
            } => {
                if let Some(pb) = self.evolution_pb.lock().unwrap().as_ref() {
                    pb.finish_with_message("Evolution completed!");
                }
                println!("\n\n{}", b(&header!("Final results")));
                println!("{}", surround!(
                    k("  Total time:"),
                    v(format!("{}h {}m {:.2}s",
                        total_elapsed.as_secs() / 3600,
                        (total_elapsed.as_secs() % 3600) / 60,
                        total_elapsed.as_secs_f64() % 60.0
                    ))
                ));
                println!("{}",surround!(k("  Best fitness:"), v(format_fitness_value(&final_fitness))));
                let final_valid = final_validation.iter().map(|v| format_fitness_value(v)).collect::<Vec<_>>().join(" ");
                println!("{}",surround!(k("  Best validation:"), v(final_valid.clone())));
                println!("{}",surround!(k("  Final diversity:"), v(format!("{:.1}%", final_diversity))));
                println!("{}", b(&footer!()));
                println!("{} {}",k("  Best individual   (original):"), v(best_individual));
                println!("{} {}",k("  Best individual (simplified):"), v(best_individual_simp));
            }
        }
    }
}