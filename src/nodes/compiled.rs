#![cfg(feature = "compiled")]
use crate::nodes::cache::{create_vector_cache_key, get_vector_cache, put_vector_cache, EvaluationContext};
use ndarray::{Array1, Array2, ArrayView2, Zip};
use std::collections::HashMap;
use crate::nodes::core::Node;
use crate::types::Fprec;

#[derive(Debug, Clone)]
pub enum VectorInstruction {
    LoadVar(usize),
    LoadConst(Fprec),
    Add(usize, usize), // indici dello stack
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Sin(usize),
    Cos(usize),
    Exp(usize),
    Log(usize),
    Pow(usize, usize),
    Sqrt(usize),
    Abs(usize),
    ReLU(usize),
    Tanh(usize),
    Sigmoid(usize),
    Square(usize),
    Cube(usize),
    Min(usize, usize),
    Max(usize, usize),
    // Istruzioni speciali per la cache
    CacheLoad(u64, usize), // hash del nodo, stack_pos di fallback
    CacheStore(u64, usize), // hash del nodo, stack_pos del risultato
}


pub struct CompiledExpression {
    instructions: Vec<VectorInstruction>,
    max_stack_depth: usize,
    cache_points: HashMap<u64, usize>,
    node_hashes: Vec<u64>,
}

pub trait CompiledEval {
    fn compile(&self) -> CompiledExpression;
    fn eval_compiled(&self, data: ArrayView2<Fprec>, context: EvaluationContext) -> Vec<Fprec>;
    //fn eval_batch_compiled(&self, data: ArrayView2<Fprec>, context: EvaluationContext) -> Array1<Fprec>;
}

impl CompiledEval for Node {
    fn compile(&self) -> CompiledExpression {
        let mut instructions = Vec::new();
        let mut stack_counter = 0;
        let mut cache_points = HashMap::new();
        let mut node_hashes = Vec::new();

        let _final_stack_pos = self.compile_recursive(
            &mut instructions,
            &mut stack_counter,
            &mut cache_points,
            &mut node_hashes
        );

        CompiledExpression {
            instructions,
            max_stack_depth: stack_counter,
            cache_points,
            node_hashes,
        }

    }
    
    fn eval_compiled(&self, data: ArrayView2<Fprec>, context: EvaluationContext) -> Vec<Fprec> {
        if data.is_empty() {
            return Vec::new();
        }
        let compiled = self.compile();
        execute_instructions(&compiled, data, context).to_vec()
    }
    
    // fn eval_batch_compiled(&self, data: ArrayView2<Fprec>, context: EvaluationContext) -> Array1<Fprec> {
    //     let compiled = self.compile();
    //     execute_instructions(&compiled, data, context)
    // }
}

impl Node {
    fn compile_recursive(
        &self,
        instructions: &mut Vec<VectorInstruction>,
        stack_counter: &mut usize,
        cache_points: &mut HashMap<u64, usize>,
        node_hashes: &mut Vec<u64>,
    ) -> usize {
        let node_hash = self.calculate_hash();
        node_hashes.push(node_hash);

        if !self.is_leaf() {
            let cache_load_pos = instructions.len();
            cache_points.insert(node_hash, cache_load_pos);
            instructions.push(VectorInstruction::CacheLoad(node_hash, *stack_counter));
        }

        let result_stack_pos = match self {
            Node::Constant(val) => {
                instructions.push(VectorInstruction::LoadConst(*val));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Variable(index, _) => {
                instructions.push(VectorInstruction::LoadVar(*index));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Sum(left, right) => {
                let left_pos = left.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                let right_pos = right.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Add(left_pos, right_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Sub(left, right) => {
                let left_pos = left.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                let right_pos = right.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Sub(left_pos, right_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Mul(left, right) => {
                let left_pos = left.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                let right_pos = right.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Mul(left_pos, right_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Div(left, right) => {
                let left_pos = left.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                let right_pos = right.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Div(left_pos, right_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Sin(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Sin(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Cos(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Cos(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Exp(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Exp(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Log(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Log(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Sqrt(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Sqrt(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Abs(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Abs(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::ReLU(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::ReLU(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Tanh(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Tanh(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Sigmoid(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Sigmoid(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Square(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Square(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Cube(node) => {
                let node_pos = node.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Cube(node_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Pow(left, right) => {
                let left_pos = left.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                let right_pos = right.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Pow(left_pos, right_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Min(left, right) => {
                let left_pos = left.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                let right_pos = right.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Min(left_pos, right_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
            Node::Max(left, right) => {
                let left_pos = left.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                let right_pos = right.compile_recursive(instructions, stack_counter, cache_points, node_hashes);
                instructions.push(VectorInstruction::Max(left_pos, right_pos));
                let pos = *stack_counter;
                *stack_counter += 1;
                pos
            },
        };

        // Se non è una foglia, aggiungi istruzione di cache store
        if !self.is_leaf() {
            instructions.push(VectorInstruction::CacheStore(node_hash, result_stack_pos));
        }

        result_stack_pos
    }
}


fn execute_instructions(
    compiled: &CompiledExpression,
    data: ArrayView2<Fprec>,
    context: EvaluationContext,
) -> Array1<Fprec> {
    let mut stack: Vec<Array1<Fprec>> = Vec::with_capacity(compiled.max_stack_depth);
    let num_rows = data.nrows();

    for instruction in &compiled.instructions {
        match instruction {
            VectorInstruction::LoadConst(val) => {
                stack.push(Array1::from_elem(num_rows, *val));
            },
            VectorInstruction::LoadVar(index) => {
                if *index < data.ncols() {
                    stack.push(data.column(*index).to_owned());
                } else {
                    stack.push(Array1::zeros(num_rows));
                }
            },
            VectorInstruction::Add(left_idx, right_idx) => {
                let result = &stack[*left_idx] + &stack[*right_idx];
                stack.push(result);
            },
            VectorInstruction::Sub(left_idx, right_idx) => {
                let result = &stack[*left_idx] - &stack[*right_idx];
                stack.push(result);
            },
            VectorInstruction::Mul(left_idx, right_idx) => {
                let result = &stack[*left_idx] * &stack[*right_idx];
                stack.push(result);
            },
            VectorInstruction::Div(left_idx, right_idx) => {
                let numerator = &stack[*left_idx];
                let denominator = &stack[*right_idx];
                let result = Zip::from(numerator)
                    .and(denominator)
                    .map_collect(|&n, &d| {
                        if d.abs() < Fprec::EPSILON {
                            Fprec::INFINITY
                        } else {
                            n / d
                        }
                    });
                stack.push(result);
            },
            VectorInstruction::Sin(idx) => {
                let mut result = stack[*idx].clone();
                result.mapv_inplace(|x| x.sin());
                stack.push(result);
            },
            VectorInstruction::Cos(idx) => {
                let mut result = stack[*idx].clone();
                result.mapv_inplace(|x| x.cos());
                stack.push(result);
            },
            VectorInstruction::Exp(idx) => {
                let result = stack[*idx].mapv(|x| x.exp());
                stack.push(result);
            },
            VectorInstruction::Log(idx) => {
                let result = stack[*idx].mapv(|x| {
                    if x <= 0.0 { Fprec::NEG_INFINITY } else { x.ln() }
                });
                stack.push(result);
            },
            VectorInstruction::Sqrt(idx) => {
                let result = stack[*idx].mapv(|x| {
                    if x < 0.0 { Fprec::NAN } else { x.sqrt() }
                });
                stack.push(result);
            },
            VectorInstruction::Abs(idx) => {
                let result = stack[*idx].mapv(|x| x.abs());
                stack.push(result);
            },
            VectorInstruction::ReLU(idx) => {
                let result = stack[*idx].mapv(|x| if x < 0.0 { 0.0 } else { x });
                stack.push(result);
            },
            VectorInstruction::Tanh(idx) => {
                let result = stack[*idx].mapv(|x| x.tanh());
                stack.push(result);
            },
            VectorInstruction::Sigmoid(idx) => {
                let result = stack[*idx].mapv(|x| 1.0 / (1.0 + (-x).exp()));
                stack.push(result);
            },
            VectorInstruction::Square(idx) => {
                let result = stack[*idx].mapv(|x| x * x);
                stack.push(result);
            },
            VectorInstruction::Cube(idx) => {
                let result = stack[*idx].mapv(|x| x * x * x);
                stack.push(result);
            },
            VectorInstruction::Pow(left_idx, right_idx) => {
                let base = &stack[*left_idx];
                let exponent = &stack[*right_idx];
                let result = base.iter()
                    .zip(exponent.iter())
                    .map(|(&b, &e)| b.powf(e))
                    .collect::<Array1<Fprec>>();
                stack.push(result);
            },
            VectorInstruction::Min(left_idx, right_idx) => {
                let left = &stack[*left_idx];
                let right = &stack[*right_idx];
                let result = Array1::from_iter(
                    left.iter()
                        .zip(right.iter())
                        .map(|(&l, &r)| Fprec::min(l, r))
                );
                stack.push(result);
            },
            VectorInstruction::Max(left_idx, right_idx) => {
                let left = &stack[*left_idx];
                let right = &stack[*right_idx];
                let result = Array1::from_iter(
                    left.iter()
                        .zip(right.iter())
                        .map(|(&l, &r)| Fprec::max(l, r))
                );
                stack.push(result);
            },
            VectorInstruction::CacheLoad(node_hash, fallback_pos) => {
                let cache_key =  create_vector_cache_key(context, *node_hash);

                if let Some(cached_result) = get_vector_cache(&cache_key) {
                    stack.push(cached_result);
                } else {
                    // Se non c'è cache, continua con l'esecuzione normale
                    // Il fallback_pos verrà usato dalle istruzioni successive
                    continue;
                }
            },
            VectorInstruction::CacheStore(node_hash, result_pos) => {
                // Salva il risultato in cache solo se non era già presente
                let cache_key = create_vector_cache_key(context, *node_hash);
                if get_vector_cache(&cache_key).is_none() {
                    let result = stack[*result_pos].clone();
                    put_vector_cache(cache_key, result);
                }
            },
        }
    }

    // Il risultato finale dovrebbe essere l'ultimo elemento dello stack
    stack.pop().unwrap_or_else(|| Array1::zeros(num_rows))
}

// Funzione helper per convertire dati tabellari in formato vettoriale
pub fn vectorize_data(data: &[Vec<Fprec>]) -> Result<Array2<Fprec>, String> {
    if data.is_empty() {
        return Ok(Array2::zeros((0, 0)));
    }

    let rows = data.len();
    let cols = data[0].len();

    for (i, row) in data.iter().enumerate() {
        if row.len() != cols {
            return Err(format!("Riga {} ha {} colonne, aspettate {}", i, row.len(), cols));
        }
    }

    let mut array_data = Vec::with_capacity(rows * cols);
    for row in data {
        array_data.extend_from_slice(row);
    }

    Array2::from_shape_vec((rows, cols), array_data)
        .map_err(|e| format!("Errore nella conversione a Array2: {}", e))
}
