# Genetic Programming Library

A Rust library for genetic programming that implements symbolic regression and evolutionary algorithms. The library
provides tools for generating, mutating, and evolving expression trees with support for various mathematical operations.

## Features

- Tree-based genetic programming
- Support for multiple mathematical operations (arithmetic, trigonometric, etc.)
- Parallel execution using Rayon
- Configurable evolution parameters
- Variable handling with custom naming
- Multi-threading support
- Progress tracking with visual indicators
- LRU caching for optimization
- Robust error handling

## Command Line Usage

The genetic programming application can be run from the command line with various options to customize the evolution process.

### Basic Usage
```bash
# Esempio base con dataset CSV
cargo run -- --dataset data.csv --variables 0,1,2 --target 3 --header
# Esempio con file TSV (tab-separated)
cargo run -- --dataset data.tsv --variables 0,1 --target 2 --separator $'\t'
```

### Advanced Examples
```bash
# Evoluzione con parametri personalizzati
cargo run --
--dataset experiments/housing.csv
--variables 0,1,2,3,4
--target 5
--header
--pop 1000
--generations 500
--cores 8
# Utilizzo di seed fisso per riproducibilità
cargo run --
--dataset data/regression.csv
--variables 0,1,2
--target 3
--header
--seed 42
--pop 500
--generations 300
# Specificare range di training e validazione
cargo run --
--dataset data/large_dataset.csv
--variables 0,1,2,3
--target 4
--header
--range 0:800
--validation 800:1000
--pop 750
--generations 400

```
### Parameter Reference

| Parameter | Short | Description | Default |
|-----------|-------|-------------|---------|
| `--dataset` | `-d`  | Path to the dataset file (CSV/TSV) | Required |
| `--variables` | `-v`  | Column indices for input variables (comma-separated) | Required |
| `--target` | `-t`  | Column index for target variable | Required |
| `--header` | `-H`  | Dataset has header row | false |
| `--separator` | `-s`  | Field separator character | Auto-detected |
| `--pop` | `-p`  | Population size | 500 |
| `--generations` | `-g`  | Number of generations | 200 |
| `--cores` | `-c`  | Number of CPU cores to use | All available |
| `--seed` |       | Random seed for reproducibility | Random |
| `--range` | `-r`  | Training data range (start:end) | All data |
| `--validation` | `-w`  | Validation data range (start:end) | All data |

### Dataset Format

The application expects CSV or TSV files with numerical data:
```csv
# Example with header
x1,x2,x3,target 
1.0,2.5,3.2,7.7
2.1,1.8,4.1,8.0
3.5,0.9,2.7,7.2
```

```tsv
# Example without header (TSV)
1.0 2.5 3.2 7.7 
2.1 1.8 4.1 8.0 
3.5 0.9 2.7 7.2
```

### Real-world Examples
```bash
# Boston Housing Dataset
cargo run --
--dataset datasets/boston_housing.csv
--variables 0,1,2,3,4,5,6,7,8,9,10,11,12
--target 13
--header
--pop 1000
--generations 500
--cores 16
# Iris Dataset (regression on petal length)
cargo run --
--dataset datasets/iris.csv
--variables 0,1,3
--target 2
--header
--separator ','
--pop 300
--generations 150
# Financial Time Series
cargo run --
--dataset data/stock_prices.csv
--variables 1,2,3,4,5
--target 6
--header
--range 0:1000
--validation 1000:1200
--seed 12345
--pop 800
--generations 400

```

### Performance Tuning
```bash
# High-performance configuration for large datasets
cargo run --release --
--dataset large_data.csv
--variables 0,1,2,3,4,5,6,7,8,9
--target 10
--header
--pop 2000
--generations 1000
--cores 32
--range 0:8000
--validation 8000:10000
# Quick test run
cargo run --
--dataset test_data.csv
--variables 0,1
--target 2
--pop 100
--generations 50

```

### Build Options
```bash
# Standard build
cargo build --release
# With vectorized operations (if available)
cargo build --release --features vectorized
# Run with vectorized features
cargo run --release --features vectorized --
--dataset data.csv
--variables 0,1,2
--target 3
--header

```

## Dependencies

- **rand** (0.9.1) - Random number generation for mutations and selections
- **rayon** (1.10.0) - Parallel computation for population evolution
- **ndarray** (0.15.6) - N-dimensional arrays for data handling
- **clap** (4.5.40) - Command line argument parsing
- **indicatif** (0.17.11) - Progress bars and status indicators
- **num_cpus** (1.17.0) - CPU core detection for optimal parallelization
- **anyhow** (1.0.98) - Simplified error handling and propagation
- **once_cell** (1.21.3) - Thread-safe lazy static initialization
- **lru** (0.12.5) - LRU cache implementation for performance optimization

## Performance

- Utilizes all available CPU cores through Rayon parallelization
- LRU caching reduces redundant computations
- Progress tracking provides real-time feedback during evolution

## Error Handling

The library uses `anyhow` for comprehensive error handling, providing detailed error messages and proper error propagation throughout the evolution process.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
