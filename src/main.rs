mod nodes;
mod evo;

// use clap::Parser;
// use std::{fs, path::PathBuf};
// use std::collections::HashMap;
// use syn::{visit_mut::VisitMut, File, Expr};
use anyhow::Result;
use crate::nodes::Node;
use crate::evo::ramped_half_and_half;

fn main() -> Result<()> {

    let tree = Node::Mul(
        Box::new(Node::Sum(
            Box::new(Node::Variable(0, Some("x".to_string()))),
            Box::new(Node::Constant(2.0))
        )),
        Box::new(Node::Sub(
            Box::new(Node::Variable(1, Some("y".to_string()))),
            Box::new(Node::Constant(3.0))
        ))
    );

    println!("Espressione: {}", tree.describe());
    let data = vec![
        vec![5.0, 10.0],
        vec![2.0, 4.0],
    ];
    println!("Risultato: {:?}", tree.eval_batch(&data));
    
    let mut population:Vec<Node> = vec![];
    for _ in 0..10 {
        let n = ramped_half_and_half(2, 15);
        population.push(n);
    }
    for n in population {
        println!("{}", n.describe());
        println!("Risultato: {:?}", n.eval_batch(&data));
    }
    Ok(())
}
