use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;
use crate::types::Fprec;
use crate::utils::format_fitness_value;

#[derive(Debug, Clone)]
pub struct CsvMetrics {
    pub best_fitness: Option<Vec<Fprec>>,
    pub diversity: Option<Fprec>,
    pub training_fitness: Option<Vec<Fprec>>,
    pub validation_fitness: Option<Vec<Vec<Fprec>>>,
    pub generation_time: Option<Duration>,
    pub cache_hit_ratio: Option<Fprec>,
    pub best_individual: Option<String>,
    pub population_size: Option<usize>,
    pub generation: Option<usize>,
}

pub struct CsvLogger {
    file_path: PathBuf,
    metrics_to_save: Vec<String>,
    header_written: bool,
}

impl CsvLogger {
    pub fn new(file_path: PathBuf, metrics_to_save: Vec<String>) -> Result<Self, Box<dyn std::error::Error>> {
        // Crea il file se non esistente
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&file_path)?;

        let mut logger = CsvLogger {
            file_path,
            metrics_to_save,
            header_written: false,
        };

        // Scrivi l'header
        logger.write_header()?;
        
        Ok(logger)
    }

    fn write_header(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(true)
            .open(&self.file_path)?;

        let mut header = vec!["generation".to_string()];
        
        for metric in &self.metrics_to_save {
            match metric.as_str() {
                "best_fitness" => header.push("best_fitness".to_string()),
                "diversity" => header.push("diversity".to_string()),
                "training_fitness" => header.push("training_fitness".to_string()),
                "validation_fitness" => header.push("validation_fitness".to_string()),
                "generation_time" => header.push("generation_time_ms".to_string()),
                "cache_hit_ratio" => header.push("cache_hit_ratio".to_string()),
                "best_individual" => header.push("best_individual".to_string()),
                "population_size" => header.push("population_size".to_string()),
                "generation" => header.push("generation".to_string()),
                _ => {} // Ignora metriche non riconosciute
            }
        }

        writeln!(file, "{}", header.join(","))?;
        self.header_written = true;
        Ok(())
    }

    pub fn log_generation(&mut self, generation: usize, metrics: &CsvMetrics) -> Result<(), Box<dyn std::error::Error>> {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(true)
            .open(&self.file_path)?;

        let mut row = vec![generation.to_string()];

        for metric in &self.metrics_to_save {
            match metric.as_str() {
                "best_fitness" => {
                    let value = metrics.best_fitness.as_ref()
                        .map(|f| format_fitness_value(f))
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "diversity" => {
                    let value = metrics.diversity
                        .map(|d| format!("{:.4}", d))
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "training_fitness" => {
                    let value = metrics.training_fitness.as_ref()
                        .map(|f| format_fitness_value(f))
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "validation_fitness" => {
                    let value = metrics.validation_fitness.as_ref()
                        .map(|f| f.iter().map(|v| format_fitness_value(v)).collect::<Vec<_>>().join(";"))
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "generation_time" => {
                    let value = metrics.generation_time
                        .map(|t| t.as_millis().to_string())
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "cache_hit_ratio" => {
                    let value = metrics.cache_hit_ratio
                        .map(|r| format!("{:.2}", r))
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "best_individual" => {
                    let value = metrics.best_individual.as_ref()
                        .map(|s| format!("\"{}\"", s.replace("\"", "\"\""))) // Escape quotes
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "population_size" => {
                    let value = metrics.population_size.as_ref()
                        .map(|p| format!("{}", p)).
                        unwrap_or_else(|| "N/A".to_string());
                    row.push(value);
                },
                "generation" => {
                    let value = metrics.generation.as_ref()
                        .map(|g| format!("{}", g))
                        .unwrap_or_else(|| "N/A".to_string());
                    row.push(value);   
                }
                _ => {} // Ignora metriche non riconosciute
            }
        }

        writeln!(file, "{}", row.join(","))?;
        Ok(())
    }

    pub fn validate_metrics(metrics: &[String]) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        let valid_metrics = vec![
            "best_fitness",
            "diversity", 
            "training_fitness",
            "validation_fitness",
            "generation_time",
            "cache_hit_ratio",
            "best_individual",
            "population_size",
            "generation"
        ];

        let mut validated = Vec::new();
        for metric in metrics {
            if valid_metrics.contains(&metric.as_str()) {
                validated.push(metric.clone());
            } else {
                return Err(Box::from(anyhow::anyhow!("Metrica non riconosciuta: {}. Metriche valide: {}", metric, valid_metrics.join(", "))));
            }
        }

        if validated.is_empty() {
            return Err(Box::from(anyhow::anyhow!("Devi specificare almeno una metrica da salvare")));
        }

        Ok(validated)
    }
}