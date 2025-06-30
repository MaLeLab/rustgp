#![allow(dead_code)]
mod nodes;
mod operations;
mod dataset;
mod types;

use anyhow::{Result, Context};
use rand::prelude::*;
use crate::nodes::VectorizedEval;
use crate::nodes::ScalarEval;
use crate::nodes::{Node, clear_cache};
use indicatif::{ProgressBar, ProgressStyle};
use std::time::Instant;
use clap::Parser;
use std::path::PathBuf;
use ndarray::{Array2};
use dataset::{detect_separator, read_data_file};
use rayon::prelude::*;
use crate::nodes::vectorized::vectorize_data;
use rand::SeedableRng;
use crate::nodes::{EvaluationContext, NodeBox};
use crate::types::Fprec;

#[derive(Parser)]
#[command(name = "genetic_programming")]
#[command(about = "Genetic Programming per Symbolic Regression")]
struct Args {
    #[arg(short, long)]
    dataset: PathBuf,
    #[arg(short = 'v', long, value_delimiter = ',')]
    variables: Vec<usize>,
    #[arg(short, long)]
    target: usize,
    #[arg(short = 'H', long)]
    header: bool,
    #[arg(short, long)]
    separator: Option<char>,
    #[arg(short = 'p', long, default_value_t = 500)]
    pop: usize,
    #[arg(short = 'g', long, default_value_t = 200)]
    generations: usize,
    #[arg(short = 'c', long, help = "Numero di core da utilizzare (default: tutti disponibili)")]
    cores: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(short = 'r' , long, value_delimiter = ':', help = "Range di valori per le righe di training (default: tutti)")]
    range: Option<Vec<usize>>,
    #[arg(short = 'w', long, value_delimiter = ':', help = "Valori di validazione (default: tutti)")]
    validation: Option<Vec<usize>>,
}

#[derive(Clone)]
struct Individual {
    tree: Node,
    fitness: Option<Fprec>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.variables.is_empty() {
        return Err(Box::from(anyhow::anyhow!("Devi specificare almeno una colonna variabile con --variables")));
    }

    let available_cores = num_cpus::get();
    let cores_to_use = match args.cores {
        Some(requested) => requested.min(available_cores),
        None => available_cores,
    };

    rayon::ThreadPoolBuilder::new()
        .num_threads(cores_to_use)
        .build_global()
        .context("Errore nella configurazione del thread pool")?;

    println!("🖥️  Core disponibili: {}", available_cores);
    println!("⚡ Core utilizzati: {}", cores_to_use);

    let separator = args.separator.unwrap_or_else(|| detect_separator(&args.dataset));

    println!("📂 Lettura file: {}", args.dataset.display());
    println!("🔧 Separatore: {}", match separator {
        '\t' => "TAB".to_string(),
        ',' => "COMMA".to_string(),
        _ => format!("'{}'", separator)
    });
    println!("📋 Header: {}", if args.header { "sì" } else { "no" });
    println!("📊 Colonne variabili: {:?}", args.variables);
    println!("🎯 Colonna target: {}", args.target);


    let (data, _) = read_data_file(
        &args.dataset,
        separator,
        args.header,
        &args.variables,
        args.target
    )?;

    let range = args.range.unwrap_or([0,data.len()-1].to_vec());
    let vrange = args.validation.unwrap_or([0,data.len()-1].to_vec());
    if range[0] > range[1] || range[1] >= data.len() || range.len() != 2 {
        return Err(Box::from(anyhow::anyhow!("Range di valori non valido")));
    }
    if vrange[0] > vrange[1] || vrange[1] >= data.len() || vrange.len() != 2 {
        return Err(Box::from(anyhow::anyhow!("Range di validazione non valido")));
    }
    let training = data[range[0]..range[1]].to_vec();
    let validation = data[vrange[0]..vrange[1]].to_vec();
    let generations = args.generations;

    println!("📊 Righe di training: {}", training.len());
    println!("📚 Addestramento da {} a {}", range[0], range[1]);
    println!("📊 Righe di validazione: {}", validation.len());
    println!("👌 Validazione da {} a {}", vrange[0], vrange[1]);
   
    let target_index = args.variables.len();

    let mut test_trees = vec![
        // Simple trees
        Node::Constant(5.0),
        Node::Variable(0, Some("x0".to_string())),
        Node::Sum(
            NodeBox::new(Node::Constant(2.0)),
            NodeBox::new(Node::Variable(0, Some("x0".to_string())))
        ),
        // Medium complexity
        Node::Mul(
            NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
            NodeBox::new(Node::Variable(1, Some("x1".to_string())))
        ),
        Node::Div(
            NodeBox::new(Node::Sin(NodeBox::new(Node::Variable(0, Some("x0".to_string()))))),
            NodeBox::new(Node::Constant(2.0))
        ),
        // Complex trees
        Node::Pow(
            NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
            NodeBox::new(Node::Constant(3.0))
        ),
        Node::Log(
            NodeBox::new(Node::Abs(NodeBox::new(Node::Variable(0, Some("x0".to_string())))))
        ),
        Node::Sum(
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
                NodeBox::new(Node::Variable(1, Some("x1".to_string())))
            )),
            NodeBox::new(Node::Constant(5.0))
        ),
        Node::Sub(
            NodeBox::new(Node::Exp(NodeBox::new(Node::Variable(0, Some("x0".to_string()))))),
            NodeBox::new(Node::Sin(NodeBox::new(Node::Variable(1, Some("x1".to_string())))))
        ),
        Node::Div(
            NodeBox::new(Node::Sqrt(NodeBox::new(Node::Abs(NodeBox::new(Node::Variable(0, Some("x0".to_string()))))))),
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Constant(1.0)),
                NodeBox::new(Node::Variable(1, Some("x1".to_string())))
            ))
        ),
        // Additional complex expressions
        Node::Max(
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
                NodeBox::new(Node::Constant(2.0))
            )),
            NodeBox::new(Node::Exp(NodeBox::new(Node::Variable(1, Some("x1".to_string())))))
        ),
        Node::Min(
            NodeBox::new(Node::Exp(NodeBox::new(Node::Variable(0, Some("x0".to_string()))))),
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Variable(1, Some("x1".to_string()))),
                NodeBox::new(Node::Constant(3.0))
            ))
        ),
        Node::Pow(
            NodeBox::new(Node::Max(
                NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
                NodeBox::new(Node::Variable(1, Some("x1".to_string())))
            )),
            NodeBox::new(Node::Constant(2.0))
        ),
        Node::Min(
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
                NodeBox::new(Node::Variable(1, Some("x1".to_string())))
            )),
            NodeBox::new(Node::Constant(10.0))
        ),
        Node::Max(
            NodeBox::new(Node::Exp(NodeBox::new(Node::Min(
                NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
                NodeBox::new(Node::Variable(1, Some("x1".to_string())))
            )))),
            NodeBox::new(Node::Sin(NodeBox::new(Node::Variable(1, Some("x1".to_string())))))
        ),
        // Trees with sine and cosine
        Node::Sum(
            NodeBox::new(Node::Sin(NodeBox::new(Node::Variable(0, Some("x0".to_string()))))),
            NodeBox::new(Node::Cos(NodeBox::new(Node::Variable(1, Some("x1".to_string())))))
        ),
        Node::Mul(
            NodeBox::new(Node::Sin(NodeBox::new(Node::Pow(
                NodeBox::new(Node::Variable(0, Some("x0".to_string()))),
                NodeBox::new(Node::Constant(2.0))
            )))),
            NodeBox::new(Node::Cos(NodeBox::new(Node::Variable(1, Some("x1".to_string())))))
        )
    ];

    let pb = ProgressBar::new(generations as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "🧬 Gen: {pos:>3}/{len} [{bar:35.green/red}] Best: {msg} | Tempo: {elapsed_precise}"
        )?
            .progress_chars("██▇▆▅▄▃▂  ")
    );

    println!("\n🚀 === INIZIO VALUTAZIONE VETTORIALE ===");
    let start_time = Instant::now();
    let (vect_data, target_vec) = {
        let vect_data = vectorize_data(&training)?;
        let target = training.iter().map(|row| row[target_index]).collect::<Vec<Fprec>>();
        (vect_data, target)
    };

    for generation in 0..generations {
        test_trees.par_iter_mut().for_each(|ind| {
            let individual = &ind;
            evaluate_individual_vectorized(individual, vect_data.clone(), &target_vec, EvaluationContext::Training);
        });
        pb.set_position(generation as u64);
    }
    let total_time = start_time.elapsed();
    println!("⏱️  Tempo totale: {:.2?}", total_time);
    clear_cache(EvaluationContext::Training);
    println!("\n🚀 === INIZIO VALUTAZIONE SCALARE ===");
    let start_time = Instant::now();
    for generation in 0..generations {
        test_trees.par_iter_mut().for_each(|ind| {
            let individual = &ind;
            evaluate_individual(individual, &training, target_index, EvaluationContext::Training);
        });
        pb.set_position(generation as u64);
    }
    let total_time = start_time.elapsed();
    println!("⏱️  Tempo totale: {:.2?}", total_time);
    
    Ok(())
    
}


fn evaluate_individual(individual: &Node, data: &Vec<Vec<Fprec>>, y_index: usize, context: EvaluationContext) -> Fprec {
    let results = individual.eval_batch(data, context);

    let mut total_error = 0.0;
    for (i, &value) in results.iter().enumerate() {
        let target = data[i][y_index];
        total_error += (value - target).powi(2);
    }
    if Fprec::is_nan(total_error) {
        total_error = Fprec::INFINITY;
    }
    total_error
}

#[cfg(feature = "vectorized")]
fn evaluate_individual_vectorized(individual: &Node, data: Array2<Fprec>, target: &Vec<Fprec>, context: EvaluationContext) -> Fprec {
    let results = individual.eval_batch_vectorized(data.view(), context);

    let mut total_error = 0.0;
    for (i, &value) in results.iter().enumerate() {
        total_error += (value - target[i]).powi(2);
    }
    if Fprec::is_nan(total_error) {
        total_error = Fprec::INFINITY;
    }
    total_error
}