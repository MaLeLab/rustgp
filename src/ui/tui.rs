use crate::ui::{EvolutionEvent, EvolutionObserver};
use crate::logger::format_fitness_value;
use anyhow::Result;
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    symbols,
    Terminal,
    widgets::{
        Axis, Block, Borders, Chart, Dataset, Gauge, List, ListItem, Paragraph, Wrap,
    },
};
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// One generation of history displayed by [`TuiObserver`].
#[derive(Clone)]
pub struct FitnessData {
    /// Zero-based generation index.
    pub generation: usize,
    /// Training objectives of the leading individual at the start of this generation.
    pub train_fitness: Vec<f32>,
    /// One objective vector per validation metric, in configuration order.
    pub validation_fitness: Vec<Vec<f32>>,
    /// Percentage of distinct tree hashes in the population.
    pub diversity: f32,
    /// Cumulative percentage of evaluation cache requests that were hits.
    pub cache_ratio: f32,
    /// Expression for the individual whose fitness is displayed.
    pub best_individual: String, // Added best individual per generation
}

/// Interactive terminal display of population progress, fitness history and the leading expression.
pub struct TuiObserver {
    terminal: Arc<Mutex<Terminal<CrosstermBackend<io::Stdout>>>>,
    fitness_history: Arc<Mutex<VecDeque<FitnessData>>>,
    current_generation: Arc<Mutex<usize>>,
    total_generations: Arc<Mutex<usize>>,
    population_progress: Arc<Mutex<(usize, usize)>>, // (current, total)
    status_message: Arc<Mutex<String>>,
    best_individual: Arc<Mutex<String>>,
    running: Arc<Mutex<bool>>,
    evolution_completed: Arc<Mutex<bool>>,
    evolution_started: Arc<Mutex<bool>>, // New flag to track evolution start
    max_history: usize,
}

impl TuiObserver {
    /// Enables raw mode and mouse capture and starts rendering on the alternate screen.
    ///
    /// Dropping the observer attempts to restore the terminal. Pressing `q` or
    /// Escape stops the display without cancelling evolution.
    ///
    /// # Errors
    ///
    /// Returns an error if the terminal cannot be initialized.
    pub fn new() -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;

        let observer = TuiObserver {
            terminal: Arc::new(Mutex::new(terminal)),
            fitness_history: Arc::new(Mutex::new(VecDeque::new())),
            current_generation: Arc::new(Mutex::new(0)),
            total_generations: Arc::new(Mutex::new(0)),
            population_progress: Arc::new(Mutex::new((0, 0))),
            status_message: Arc::new(Mutex::new("Initializing...".to_string())),
            best_individual: Arc::new(Mutex::new("N/A".to_string())),
            running: Arc::new(Mutex::new(true)),
            evolution_completed: Arc::new(Mutex::new(false)),
            evolution_started: Arc::new(Mutex::new(false)),
            max_history: 100,
        };

        // Start render thread
        observer.start_render_thread()?;

        Ok(observer)
    }

    fn start_render_thread(&self) -> Result<()> {
        let terminal = self.terminal.clone();
        let fitness_history = Arc::clone(&self.fitness_history);
        let current_generation = Arc::clone(&self.current_generation);
        let total_generations = Arc::clone(&self.total_generations);
        let population_progress = Arc::clone(&self.population_progress);
        let status_message = Arc::clone(&self.status_message);
        let best_individual = Arc::clone(&self.best_individual);
        let running = Arc::clone(&self.running);
        let evolution_completed = Arc::clone(&self.evolution_completed);
        let evolution_started = Arc::clone(&self.evolution_started);

        thread::spawn(move || {
            let mut last_render = std::time::Instant::now();

            while *running.lock().unwrap() {
                // Check keyboard events
                if crossterm::event::poll(Duration::from_millis(16)).unwrap_or(false) {
                    if let Ok(Event::Key(key)) = event::read() {
                        if key.code == KeyCode::Char('q') || key.code == KeyCode::Esc {
                            *running.lock().unwrap() = false;
                            break;
                        }
                    }
                }

                // Limit refresh rate
                if last_render.elapsed() >= Duration::from_millis(100) {
                    let mut terminal = terminal.lock().unwrap();
                    let _ = terminal.draw(|f| {
                        draw_ui(
                            f,
                            &fitness_history,
                            &current_generation,
                            &total_generations,
                            &population_progress,
                            &status_message,
                            &best_individual,
                            &evolution_completed,
                            &evolution_started,
                        );
                    });
                    last_render = std::time::Instant::now();
                }

                thread::sleep(Duration::from_millis(16));
            }
        });

        Ok(())
    }

    /// Marks the run as complete and blocks until the display closes with `q` or Escape.
    pub fn wait_for_user_input(&self) -> Result<()> {
        // Set completion flag to modify interface
        *self.evolution_completed.lock().unwrap() = true;

        // Continue waiting while render thread is active
        while *self.running.lock().unwrap() {
            thread::sleep(Duration::from_millis(100));
        }

        Ok(())
    }

    fn cleanup(&self) -> Result<()> {
        *self.running.lock().unwrap() = false;
        thread::sleep(Duration::from_millis(200)); // Wait for thread to terminate
        
        disable_raw_mode()?;
        execute!(
            io::stdout(),
            LeaveAlternateScreen,
            DisableMouseCapture
        )?;
        Ok(())
    }
}

impl Drop for TuiObserver {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

impl EvolutionObserver for TuiObserver {
    fn notify(&self, event: EvolutionEvent) {
        match event {
            EvolutionEvent::PopulationInitStart { total_size } => {
                *self.population_progress.lock().unwrap() = (0, total_size);
                *self.status_message.lock().unwrap() = "Initializing population...".to_string();
                *self.evolution_started.lock().unwrap() = false;
            }
            EvolutionEvent::PopulationInitProgress { current, total } => {
                *self.population_progress.lock().unwrap() = (current, total);
                *self.status_message.lock().unwrap() = format!("Initializing population... {}/{}", current, total);
            }
            EvolutionEvent::PopulationInitComplete { diversity, elapsed: _ } => {
                *self.status_message.lock().unwrap() = format!(
                    "Population ready - Diversity: {:.1}%",
                    diversity
                );
                *self.evolution_started.lock().unwrap() = true;
            }
            EvolutionEvent::GenerationStart { generation, total_generations } => {
                *self.current_generation.lock().unwrap() = generation;
                *self.total_generations.lock().unwrap() = total_generations;
                *self.status_message.lock().unwrap() = format!(
                    "Generation {}/{} in progress...", 
                    generation, 
                    total_generations
                );
                *self.evolution_started.lock().unwrap() = true;
            }
            EvolutionEvent::GenerationComplete {
                generation,
                best_fitness,
                best_validation,
                best_individual,
                cache_hit_ratio,
                diversity,
                elapsed: _,
                removed: _,
            } => {
                // Update current generation
                *self.current_generation.lock().unwrap() = generation;
                
                *self.best_individual.lock().unwrap() = best_individual.clone();
                
                // Update fitness history
                let mut history = self.fitness_history.lock().unwrap();
                history.push_back(FitnessData {
                    generation,
                    train_fitness: best_fitness.clone(),
                    validation_fitness: best_validation.clone(),
                    diversity,
                    cache_ratio: cache_hit_ratio,
                    best_individual: best_individual.clone(), // Store in history too
                });

                // Keep only last N points
                if history.len() > self.max_history {
                    history.pop_front();
                }

                // Update status message
                *self.status_message.lock().unwrap() = format!(
                    "Generation {} completed - Train: {} | Val: {}", 
                    generation,
                    format_fitness_value(&best_fitness),
                    best_validation.iter().map(|v| format_fitness_value(v)).collect::<Vec<_>>().join(" ")
                );
            }
            EvolutionEvent::EvolutionComplete {
                best_individual,
                final_fitness: _,
                final_validation: _,
                final_diversity: _,
                total_elapsed,
                best_individual_simp: _,
                termination_reason: _,
                generations_completed: _
            } => {
                // Update with final best individual
                *self.best_individual.lock().unwrap() = best_individual.clone();
                *self.status_message.lock().unwrap() = format!(
                    "🏆 Evolution completed in {:.2}s - Press 'q' or 'ESC' to exit",
                    total_elapsed.as_secs_f64()
                );
                *self.evolution_completed.lock().unwrap() = true;
            }
        }
    }
}

fn draw_ui(
    f: &mut ratatui::Frame,
    fitness_history: &Arc<Mutex<VecDeque<FitnessData>>>,
    current_generation: &Arc<Mutex<usize>>,
    total_generations: &Arc<Mutex<usize>>,
    population_progress: &Arc<Mutex<(usize, usize)>>,
    status_message: &Arc<Mutex<String>>,
    best_individual: &Arc<Mutex<String>>,
    evolution_completed: &Arc<Mutex<bool>>,
    evolution_started: &Arc<Mutex<bool>>,
) {
    // Main layout: progress bar + charts + statistics
    let main_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),  // Progress bar
            Constraint::Min(12),    // Charts (larger space)
            Constraint::Length(8),  // Statistics and best individual
        ])
        .split(f.area());

    // Progress bar (always visible)
    draw_progress_bar(
        f,
        main_chunks[0],
        current_generation,
        total_generations,
        population_progress,
        status_message,
        evolution_completed,
        evolution_started,
    );

    // Charts (more prominent)
    draw_charts(f, main_chunks[1], fitness_history, total_generations);

    // Statistics (always visible)
    draw_bottom_stats(f, main_chunks[2], fitness_history, best_individual, evolution_completed);
}

fn draw_progress_bar(
    f: &mut ratatui::Frame,
    area: Rect,
    current_generation: &Arc<Mutex<usize>>,
    total_generations: &Arc<Mutex<usize>>,
    population_progress: &Arc<Mutex<(usize, usize)>>,
    status_message: &Arc<Mutex<String>>,
    evolution_completed: &Arc<Mutex<bool>>,
    evolution_started: &Arc<Mutex<bool>>,
) {
    let current = *current_generation.lock().unwrap();
    let total = *total_generations.lock().unwrap();
    let (pop_current, pop_total) = *population_progress.lock().unwrap();
    let status = status_message.lock().unwrap().clone();
    let is_completed = *evolution_completed.lock().unwrap();
    let is_started = *evolution_started.lock().unwrap();

    let (progress, progress_text) = if is_completed {
        (100.0, "100%".to_string())
    } else if is_started && total > 0 {
        // During evolution, use generations
        let prog = (current as f64 / total as f64) * 100.0;
        (prog, format!("{:.1}%", prog))
    } else if pop_total > 0 {
        // During initialization, use population
        let prog = (pop_current as f64 / pop_total as f64) * 100.0;
        (prog, format!("{:.1}%", prog))
    } else {
        (0.0, "0%".to_string())
    };

    let (gauge_style, title_text) = if is_completed {
        (
            Style::default().fg(Color::LightGreen),
            "🏆 Evolution Completed"
        )
    } else if is_started {
        (
            Style::default().fg(Color::Blue),
            "🧬 Evolution In Progress"
        )
    } else {
        (
            Style::default().fg(Color::Yellow),
            "⚙️ Initialization"
        )
    };

    let gauge = Gauge::default()
        .block(Block::default()
            .borders(Borders::ALL)
            .title(title_text)
            .title_style(Style::default().fg(Color::White).add_modifier(Modifier::BOLD))
        )
        .gauge_style(gauge_style)
        .percent(progress as u16)
        .label(format!("{} - {}", status, progress_text))
        .use_unicode(true);

    f.render_widget(gauge, area);
}

fn draw_charts(
    f: &mut ratatui::Frame,
    area: Rect,
    fitness_history: &Arc<Mutex<VecDeque<FitnessData>>>,
    total_generations: &Arc<Mutex<usize>>,
) {
    let history = fitness_history.lock().unwrap();
    let max_generations = *total_generations.lock().unwrap();

    if history.is_empty() {
        let placeholder = Paragraph::new("⏳ Waiting for evolution data...")
            .block(Block::default()
                .borders(Borders::ALL)
                .title("📊 Evolution Monitoring")
                .title_style(Style::default().fg(Color::White).add_modifier(Modifier::BOLD))
                .border_style(Style::default().fg(Color::Gray))
            )
            .alignment(Alignment::Center)
            .style(Style::default().fg(Color::Gray));
        f.render_widget(placeholder, area);
        return;
    }

    // Prepare data for charts
    let mut train_data = Vec::new();
    let mut validation_data_sets: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut diversity_data = Vec::new();

    // Determina quante metriche di validazione ci sono dalla prima entry
    let num_validation_metrics = history.front()
        .map(|data| data.validation_fitness.len())
        .unwrap_or(0);

    // Inizializza i vettori per ogni metrica di validazione
    for _ in 0..num_validation_metrics {
        validation_data_sets.push(Vec::new());
    }

    for data in history.iter() {
        let x = data.generation as f64;
        let train_y = data.train_fitness.first().copied().unwrap_or(f32::INFINITY);

        if train_y != f32::INFINITY && train_y.is_finite() {
            train_data.push((x, train_y as f64));
        }

        // Gestisce multiple metriche di validazione
        for (i, val_fitness_vec) in data.validation_fitness.iter().enumerate() {
            if i < validation_data_sets.len() {
                let val_y = val_fitness_vec.first().copied().unwrap_or(f32::INFINITY);
                if val_y != f32::INFINITY && val_y.is_finite() {
                    validation_data_sets[i].push((x, val_y as f64));
                }
            }
        }

        diversity_data.push((x, data.diversity as f64));
    }

    // Layout for charts (fitness + diversity)
    let chart_areas = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(75), Constraint::Percentage(25)])
        .split(area);

    // FIXED X AXIS: use total generations if available, otherwise default value
    let fixed_x_bounds = if max_generations > 0 {
        [0.0, max_generations as f64]
    } else {
        [0.0, 100.0] // Default to 100 generations if not yet known
    };

    // Fitness chart (larger and more prominent)
    if !train_data.is_empty() || validation_data_sets.iter().any(|v| !v.is_empty()) {
        let mut datasets = Vec::new();

        if !train_data.is_empty() {
            datasets.push(
                Dataset::default()
                    .name("🎯 Training")
                    .marker(symbols::Marker::Dot)
                    .style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
                    .data(&train_data),
            );
        }

        // Aggiunge ogni metrica di validazione come dataset separato
        let validation_colors = [Color::Magenta, Color::Yellow, Color::Green, Color::Red, Color::Blue];
        for (i, val_data) in validation_data_sets.iter().enumerate() {
            if !val_data.is_empty() {
                let color = validation_colors.get(i).copied().unwrap_or(Color::White);
                let name = if validation_data_sets.len() == 1 {
                    "✅ Validation".to_string()
                } else {
                    format!("✅ Val-{}", i + 1)
                };

                datasets.push(
                    Dataset::default()
                        .name(name)
                        .marker(symbols::Marker::Dot)
                        .style(Style::default().fg(color).add_modifier(Modifier::BOLD))
                        .data(val_data),
                );
            }
        }

        // Calcola i bounds Y considerando tutti i dati
        let mut all_y_values: Vec<f64> = train_data.iter().map(|(_, y)| *y).collect();
        for val_data in &validation_data_sets {
            all_y_values.extend(val_data.iter().map(|(_, y)| *y));
        }

        let (min_y, max_y) = if !all_y_values.is_empty() {
            let min = all_y_values.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            let max = all_y_values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let padding = (max - min) * 0.1;
            (min - padding, max + padding)
        } else {
            (0.0, 1.0)
        };

        let chart = Chart::new(datasets)
            .block(Block::default()
                .borders(Borders::ALL)
                .title("📈 Fitness Evolution")
                .title_style(Style::default().fg(Color::White).add_modifier(Modifier::BOLD))
                .border_style(Style::default().fg(Color::Blue))
            )
            .x_axis(
                Axis::default()
                    .title("Generation")
                    .style(Style::default().fg(Color::White))
                    .bounds(fixed_x_bounds) // FIXED X AXIS
            )
            .y_axis(
                Axis::default()
                    .title("Fitness")
                    .style(Style::default().fg(Color::White))
                    .bounds([min_y, max_y])
            );

        f.render_widget(chart, chart_areas[0]);
    }

    // Diversity chart (more prominent)
    if !diversity_data.is_empty() {
        let diversity_dataset = Dataset::default()
            .name("🌈 Diversity")
            .marker(symbols::Marker::Dot)
            .style(Style::default().fg(Color::Green).add_modifier(Modifier::BOLD))
            .data(&diversity_data);

        let chart = Chart::new(vec![diversity_dataset])
            .block(Block::default()
                .borders(Borders::ALL)
                .title("🌈 Diversity")
                .title_style(Style::default().fg(Color::White).add_modifier(Modifier::BOLD))
                .border_style(Style::default().fg(Color::Green))
            )
            .x_axis(
                Axis::default()
                    .title("Gen")
                    .style(Style::default().fg(Color::White))
                    .bounds(fixed_x_bounds) // FIXED X AXIS
            )
            .y_axis(
                Axis::default()
                    .title("%")
                    .style(Style::default().fg(Color::White))
                    .bounds([0.0, 100.0]) // Also diversity Y axis is fixed
            );

        f.render_widget(chart, chart_areas[1]);
    }
}


fn draw_bottom_stats(
    f: &mut ratatui::Frame,
    area: Rect,
    fitness_history: &Arc<Mutex<VecDeque<FitnessData>>>,
    best_individual: &Arc<Mutex<String>>,
    evolution_completed: &Arc<Mutex<bool>>,
) {
    let bottom_areas = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);

    // Statistics on the left
    let history = fitness_history.lock().unwrap();
    let is_completed = *evolution_completed.lock().unwrap();

    let current_stats = if let Some(latest) = history.back() {
        vec![
            ListItem::new(format!("🔢 Generation: {}", latest.generation)),
            ListItem::new(format!("🎯 Training: {}", format_fitness_value(&latest.train_fitness))),
            ListItem::new(format!("✅ Validation: {}", &latest.validation_fitness.iter().map(|v| format_fitness_value(v)).collect::<Vec<_>>().join(" "))),
            ListItem::new(format!("🌈 Diversity: {:.1}%", latest.diversity)),
            ListItem::new(format!("💾 Cache Hit: {:.1}%", latest.cache_ratio)),
        ]
    } else {
        vec![ListItem::new("📊 No data available")]
    };

    let stats_title = if is_completed {
        "📊 Final Statistics"
    } else {
        "📊 Current Statistics"
    };

    let stats_list = List::new(current_stats)
        .block(Block::default()
            .borders(Borders::ALL)
            .title(stats_title)
            .title_style(Style::default().fg(Color::White).add_modifier(Modifier::BOLD))
            .border_style(Style::default().fg(Color::Yellow))
        )
        .style(Style::default().fg(Color::White));

    f.render_widget(stats_list, bottom_areas[0]);

    // Best individual on the right (now updated every generation!)
    let best_expr = best_individual.lock().unwrap().clone();
    let best_title = if is_completed {
        "🏆 Final Best Solution"
    } else {
        "🏆 Current Best"
    };

    let best_paragraph = Paragraph::new(best_expr)
        .block(Block::default()
            .borders(Borders::ALL)
            .title(best_title)
            .title_style(Style::default().fg(Color::White).add_modifier(Modifier::BOLD))
            .border_style(Style::default().fg(Color::Magenta))
        )
        .wrap(Wrap { trim: true })
        .style(Style::default().fg(Color::Yellow));

    f.render_widget(best_paragraph, bottom_areas[1]);
}