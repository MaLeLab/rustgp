# rustgp - A Rust Genetic Programming Library
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25838537.svg)](https://doi.org/10.5281/zenodo.25838537)

`rustgp` uses genetic programming to evolve symbolic regression models. You can use it from the command line, embed it as a Rust library, or train models in Python with a scikit-learn-compatible estimator.

## Features

- Tree-based genetic programming
- Support for multiple mathematical operations (arithmetic, trigonometric, etc.)
- Multiple fitness functions (MSE, MAE, R²)
- Optional linear scaling of model predictions during fitness evaluation
- Parallel execution using Rayon
- Configurable evolution parameters
- Optional constant optimization using Differential Evolution (DE)
- Variable handling with custom naming
- Multi-threading support
- Progress tracking with visual indicators
- Caching for optimization
- Robust error handling
- Vectorized batch evaluation (32-bit floating point `f32`)
- Optional [SIMD fitness evaluation](#simd-fitness-evaluation) for Rust, the CLI and Python bindings
- Modular UI framework - Observer-based progress tracking with multiple output modes
- Terminal User Interface (TUI)—Interactive real-time evolution monitoring
- CSV logging for evolution metrics tracking
- TOML configuration file support
- Multiple validation metrics—Support for tracking multiple objectives on validation data
- Expression simplification—Automatic simplification of symbolic expressions
- Age-based population management—Configurable age limits for individuals
- JSON result export—Save the best individual and its fitness to a JSON file
- Rust and Python APIs for training models and predicting on new data


## Cargo features

The default build includes the [Rust library](#rust-library-usage) with file and
in-memory training, prediction, CSV logging and custom observers. The
[Python bindings](#python-usage) also work without terminal dependencies.

| Build | Command from the repository root |
| --- | --- |
| Library | `cargo build --release --lib` |
| Library with SIMD | `cargo build --release --lib --features simd` |
| Command-line application | `cargo build --release --features cli` |
| Command-line application with SIMD | `cargo build --release --features cli,simd` |

The `cli` feature enables the `rustgp` executable, progress bars and the interactive
terminal display. The [`simd` feature](#simd-fitness-evaluation) enables vectorized
fitness and linear scaling kernels independently of `cli`.

To preview the library documentation with the same feature selection as docs.rs, run
`cargo doc --no-deps --lib --no-default-features --open`.

## Command Line Usage

From the repository root, pass `--features cli` to Cargo before the `--` separator.
Arguments after the separator go to `rustgp`.

```bash
cargo run --release --features cli -- --help

# Try the sample CSV included in the repository
cargo run --release --features cli -- \
  --dataset tests/data/linear_scaling_test.csv --header \
  --variables 0 --target 1 --pop 20 --generations 2 --seed 42
```

For repeated runs, build once and invoke the executable directly.

```bash
cargo build --release --features cli
./target/release/rustgp --help
```

To install the executable from the local checkout, run
`cargo install --path . --features cli`. Then use `rustgp --help` from any directory.

### Basic Usage

Replace the example paths and column indices below with those of your dataset.
Column indices start at zero.

```bash
# Example based on CSV dataset
cargo run --release --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header
# Example with TSV file (tab-separated)
cargo run --features cli -- --dataset data.tsv --variables 0,1 --target 2 --separator $'\t'
# Personalized function set
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --fset sum,mul,sin,cos
# Personalized fitness function
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --fitness mae
# Linear scaling for an error-based fitness function
cargo run --release --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --fitness mse --linear-scaling
# Personalized configuration of cache for optimized performance
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --cache-size 50000
# Interactive TUI Mode
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --output-type tui
# CSV logging for evolution metrics
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --csv-output results.csv --csv-metrics best_fitness,diversity,generation_time
# JSON result output for the best individual
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --result results.json
# Expression simplification enabled
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --simplify
# Multiple validation metrics tracking
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --val-metrics mse,mae
# Age-based population management
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --age-limit 10
# Maximum run duration in seconds
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --max-time 60
```

### Advanced Examples
```bash
# Evolution with custom parameters, optimized cache and default fitness (mse_nodes)
cargo run --features cli -- \
  --dataset experiments/housing.csv \
  --variables 0,1,2,3,4 \
  --target 5 \
  --header \
  --pop 1000 \
  --generations 500 \
  --cores 8 \
  --cache-size 200000

# Using fixed seed with restricted function set, reduced cache and MAE fitness
cargo run --features cli -- \
  --dataset data/regression.csv \
  --variables 0,1,2 \
  --target 3 \
  --header \
  --seed 42 \
  --pop 500 \
  --generations 300 \
  --fset sum,sub,mul,div \
  --fitness mae \
  --cache-size 25000

# Specifying training and validation ranges with maximized cache and R² fitness.
# Both ranges are inclusive, so 0:799 and 800:999 split 1000 rows without overlap.
cargo run --features cli -- \
  --dataset data/large_dataset.csv \
  --variables 0,1,2,3 \
  --target 4 \
  --header \
  --range 0:799 \
  --validation 800:999 \
  --pop 750 \
  --generations 400 \
  --fset sin,cos,exp,log \
  --fitness rsquared \
  --cache-size 500000

# TUI Mode with Custom Configuration
cargo run --features cli -- \
  --dataset data/experiment.csv \
  --variables 0,1,2,3 \
  --target 4 \
  --header \
  --output-type tui \
  --pop 1000 \
  --generations 300 \
  --fitness rsquared

# CSV logging with comprehensive metrics
cargo run --features cli -- \
  --dataset data/experiment.csv \
  --variables 0,1,2,3 \
  --target 4 \
  --header \
  --csv-output evolution_log.csv \
  --csv-metrics best_fitness,diversity,generation_time,cache_hit_ratio \
  --pop 800 \
  --generations 500
```

### Progress Bar Control
```bash
# Progress bar on stdout instead of stderr
cargo run --features cli --bin rustgp -- --dataset data.csv --variables 0,1 --target 2 --pstdout
# Completely disable the progress bar
cargo run --features cli --bin rustgp -- --dataset data.csv --variables 0,1 --target 2 --no-progress
```

### Parameter Reference

| Parameter     | Short | Description                                          | Default       |
|---------------| --- |------------------------------------------------------|---------------|
| `--config`    | `-C` | Path to TOML configuration file                      | None          |
| `--dataset`   | `-d` | Path to the dataset file (CSV/TSV)                   | Required      |
| `--variables` | `-v` | Column indices for input variables (comma-separated) | Required      |
| `--target`    | `-t` | Column index for target variable                     | Required      |
| `--header`    | `-H` | Dataset has header row                               | false         |
| `--separator` | `-s` | Field separator character                            | Auto-detected |
| `--pop`       | `-p` | Population size                                      | 500           |
| `--generations` | `-g` | Number of generations                                | 200           |
| `--tournament-size` | `-T` | Number of individuals selected for each tournament   | 7             |
| `--cross-prob` |  | Probability of crossover                             | 0.8           |
| `--mutation-prob` |  | Probability of mutation                              | 0.17          |
| `--max-time`  |  | Maximum run duration in whole seconds                | None (unlimited) |
| `--cores`     | `-c` | Number of CPU cores to use                           | All available |
| `--seed`      |  | Random seed for reproducibility                      | 12345         |
| `--range`     | `-r` | Training data range `start:end`, both ends inclusive | All data      |
| `--validation` | `-w` | Validation data range `start:end`, both ends inclusive | All data    |
| `--fset`      | `-f` | Custom function set (comma-separated)                | All functions |
| `--fitness`   |  | Fitness function type                                | mse_nodes     |
| `--cache-size` |  | Maximum number of entries in the expression cache    | 10000         |
| `--output-type` |  | Output mode: progress, tui, empty                    | progress      |
| `--pstdout`   |  | Show progress bar on stdout                          | false         |
| `--no-progress` |  | Disable progress bar                                 | false         |
| `--csv-output` |  | CSV file path for logging evolution metrics          | None          |
| `--csv-metrics` |  | Comma-separated list of metrics to log               | See below     |
| `--result`    |  | JSON file path where to save results (best individual)| None          |
| `--simplify`  |  | Enable expression simplification during evolution    | false         |
| `--val-metrics` |  | Multiple validation metrics (comma-separated)        | mse           |
| `--age-limit` |  | Maximum age for individuals before removal           | -1 (disabled) |
| `--generation-logging-step` | | Tells how often to log generation info               | 1             |
| `--init-min-depth` | | Minimum initial depth            | 2            |
| `--init-max-depth` | | Maximum initial depth             | 5            |
| `--max-depth` | | Maximum acceptable depth             | 15            |
| `--depth-wise-sampling` | | During variation operations, first a random depth is sampled and then a random node in that depth is sampled, if disabled, a random node is sampled directly (deeper level nodes are more likely to be sampled in full trees)             | false            |
| `--linear-scaling` | | Fit an affine transformation `a + b × prediction` on training data before evaluating fitness | false |
| `--optimize-constants` | | Optimize constants in individuals with Differential Evolution (DE) | false |
| `--optimize-probability` | | Probability of selecting an individual for constant optimization when enabled | 0.14159 |
| `--de-pop-size` | | Population size for DE constant optimization (must be greater than 4) | 5 |
| `--de-trials` | | Number of new individuals generated by DE | 15 |
| `--de-perturbation` | | Initial perturbation factor for the DE population | 0.8 |
| `--de-f` | | Differential weight used by DE | 0.8 |
| `--de-cross-prob` | | Crossover probability used by DE | 0.5 |

Note on `--range` / `--validation`: both bounds are **inclusive** and `end` must be
strictly less than the number of data rows, so a 1000-row dataset accepts at most
`--range 0:999`. Training and validation ranges are independent and may overlap.

`--max-time` accepts a non-negative whole number of seconds. The time limit includes
initialization and is checked between generations, so initialization and a generation
already in progress are allowed to finish; the run may therefore exceed the limit.
Omit the option for no time limit.

### Fitness Function Options
The `--fitness` parameter allows you to select different fitness evaluation methods.
An unrecognized name is rejected with an error listing the valid ones.

All fitness values are **minimized**, including the correlation-based and R² ones:
`rsquared` returns `1 - r²` and `ac` returns `1 - |corr|`, so lower is always better
and a perfect fit scores 0. Non-finite results are mapped to infinity.

**Available Fitness Functions:**
- `default`, `mse_nodes` - **Mean Squared Error and Node Count** - Multi-objective combining MSE and the number of nodes. This is the default when `--fitness` is omitted
- `mse` - **Mean Squared Error** - Standard MSE fitness (minimizes squared errors)
- `mae` - **Mean Absolute Error** - MAE fitness (minimizes absolute errors, more robust to outliers)
- `rsquared`, `r2` - **R-squared** - Coefficient of determination, returned as `1 - r²`
- `mse_length` - **Mean Squared Error and Length** - Multi-objective combining MSE and individual length
- `mse_depth` - **Mean Squared Error and Depth** - Multi-objective combining MSE and tree depth
- `mae_length` - **Mean Absolute Error and Length** - Multi-objective combining MAE and individual length
- `mae_nodes` - **Mean Absolute Error and Node Count** - Multi-objective combining MAE and the number of nodes
- `mae_depth` - **Mean Absolute Error and Depth** - Multi-objective combining MAE and tree depth
- `r2_length` - **R-squared and Length** - Multi-objective combining R-squared and individual length
- `r2_nodes` - **R-squared and Node Count** - Multi-objective combining R-squared and the number of nodes
- `r2_depth` - **R-squared and Depth** - Multi-objective combining R-squared and tree depth
- `r2_length_depth` - **R-squared, Length, and Depth** - Multi-objective combining R-squared, individual length, and tree depth
- `ac` - **Absolute Correlation Fitness** - Measures the correlation between predictions and expected target
- `ac_length` - **Absolute Correlation Fitness with Length** - Multi-objective combining AC and individual length
- `ac_nodes` - **Absolute Correlation Fitness with Node Count** - Multi-objective combining AC and the number of nodes
- `ac_depth` - **Absolute Correlation Fitness with Depth** - Multi-objective combining AC and tree depth

Note that `mse_nodes` counts tree nodes while the `_length` variants use the length of
the printed expression, so their second objective is on a different scale.

With `--linear-scaling`, the affine coefficients are fitted on the training data for
each individual and reused when evaluating validation data. Scaling has no effect on
the `ac` and `ac_length` fitness scores, which depend on absolute correlation; use it
with error-based fitness functions such as `mse` or `mae` instead.

**Fitness Function Characteristics:**
``` bash
# MSE (Mean Squared Error) - sensitive to outliers
--fitness mse

# MAE (Mean Absolute Error) - robust to outliers
--fitness mae

# R² (Coefficient of Determination) - measures explained variance
--fitness rsquared
--fitness r2
```
**Examples with Different Fitness Functions:**
``` bash
# Outlier-robust regression with MAE
cargo run --features cli -- \
  --dataset noisy_data.csv \
  --variables 0,1,2 \
  --target 3 \
  --header \
  --fitness mae \
  --pop 800 \
  --generations 300

# Maximizing explained variance with R²
cargo run --features cli -- \
  --dataset scientific_data.csv \
  --variables 0,1,2,3,4 \
  --target 5 \
  --header \
  --fitness rsquared \
  --fset sum,mul,div,exp,log

# Comparing fitness functions on the same dataset
cargo run --features cli -- --dataset test.csv --variables 0,1 --target 2 --fitness ac
cargo run --features cli -- --dataset test.csv --variables 0,1 --target 2 --fitness mse
cargo run --features cli -- --dataset test.csv --variables 0,1 --target 2 --fitness mae
cargo run --features cli -- --dataset test.csv --variables 0,1 --target 2 --fitness rsquared
```

### Function Set Options
The `--fset` parameter allows you to restrict the available mathematical operations during evolution:
**Arithmetic Functions:**
- `sum`, `add`, `+` - Addition
- `sub`, `subtract`, `-` - Subtraction
- `mul`, `multiply`, `*` - Multiplication
- `div`, `divide`, `/` - Division
- `pow`, `power`, `^` - Power/Exponentiation
- `min` - Minimum of two values 
- `max` - Maximum of two values

**Trigonometric Functions:**
- `sin`, `sine` - Sine function
- `cos`, `cosine` - Cosine function

**Exponential/Logarithmic Functions:**
- `exp`, `exponential` - Exponential function
- `log`, `logarithm` - Natural logarithm

**Non-Linear Activation Functions:**
- `relu` - ReLU function
- `sigmoid` - Sigmoid function
- `tanh` - Hyperbolic Tangent

**Other Functions:**
- `sqrt`, `square_root` - Square root
- `abs`, `absolute` - Absolute value
- `square` - Square
- `cube` - Cube

Names are matched case-insensitively, duplicates are collapsed, and an unrecognized
name is rejected with an error.

**Examples:**
``` bash
# Basic arithmetic only
--fset sum,sub,mul,div

# Trigonometric functions only
--fset sin,cos

# Mix of arithmetic and advanced functions
--fset sum,mul,exp,log,sqrt

# Complete function set (equivalent to the default)
--fset sum,sub,mul,div,pow,min,max,sin,cos,exp,log,sqrt,abs,relu,tanh,sigmoid,square,cube
```

### Dataset Format

The application expects CSV or TSV files with numerical data. There is no comment
syntax: blank lines are ignored, and every other line is parsed as data, except the
first one when `--header` is passed.

Example with header (`--header`, separator auto-detected as `,` from the `.csv` extension):
```csv
x1,x2,x3,target
1.0,2.5,3.2,7.7
2.1,1.8,4.1,8.0
3.5,0.9,2.7,7.2
```

Example without header, tab-separated (auto-detected from the `.tsv` extension —
the fields below are separated by real tabs, not spaces):
```tsv
1.0	2.5	3.2	7.7
2.1	1.8	4.1	8.0
3.5	0.9	2.7	7.2
```

Separator auto-detection only looks at the file extension: `.tsv` maps to tab and
everything else to comma. Use `--separator` for any other layout, for example
`--separator ' '` for space-separated files.

### CSV Metrics Options
The `--csv-metrics` parameter allows you to specify which metrics to log. An
unrecognized name is rejected with an error listing the valid ones:
- `best_fitness` - Best fitness value per generation (all objectives)
- `diversity` - Population diversity percentage
- `training_fitness` - Fitness of the best individual on training data
- `validation_fitness` - One entry per `--val-metrics` metric, `;`-separated
- `generation_time` - Generation execution time, logged as `generation_time_ms`
- `cache_hit_ratio` - Cache hit ratio statistics
- `best_individual` - Printed expression of the best individual
- `population_size` - Current population size
- `generation` - Generation number

When `--csv-output` is given without `--csv-metrics`, the default set is
`best_fitness,diversity,training_fitness,validation_fitness,generation_time,cache_hit_ratio,best_individual`.
A `generation` column is always written first, regardless of the selected metrics.
If `generation` is also included in `--csv-metrics`, a second `generation` column is
written for the selected metric.
Rows are written every `--generation-logging-step` generations, plus the last one.

### JSON Result Export
The `--result` parameter exports the best individual found at the end of evolution,
along with its fitness values, to a JSON file. The expression in the JSON output is
always simplified, regardless of whether `--simplify` is enabled during evolution:

```bash
cargo run --features cli -- --dataset data.csv --variables 0,1,2 --target 3 --header --result results.json
```

The resulting JSON file contains:
- `best` - String representation of the best evolved expression
- `fitness` - Array containing the fitness value(s) of the best individual

Example output (`results.json`):
```json
{
  "best": "( ( ( By + ( ( ( Bx - Bz ) - -1.0473194 ) - Bz ) ) + ( 2 * mom ) ) + ( mom * Bz ) )",
  "fitness": [
    0.07668805,
    85.0,
    4.0
  ]
}
```


### Real-world Examples
``` bash
# Boston Housing Dataset with optimized function set and MSE fitness
cargo run --features cli -- \
  --dataset datasets/boston_housing.csv \
  --variables 0,1,2,3,4,5,6,7,8,9,10,11,12 \
  --target 13 \
  --header \
  --pop 1000 \
  --generations 500 \
  --cores 16 \
  --fset sum,sub,mul,div,sqrt,log \
  --fitness mse

# Iris Dataset with linear operations only and MAE fitness
cargo run --features cli -- \
  --dataset datasets/iris.csv \
  --variables 0,1,3 \
  --target 2 \
  --header \
  --separator ',' \
  --pop 300 \
  --generations 150 \
  --fset sum,sub,mul \
  --fitness mae

# Time series with trigonometric functions and R² fitness
cargo run --features cli -- \
  --dataset data/stock_prices.csv \
  --variables 1,2,3,4,5 \
  --target 6 \
  --header \
  --range 0:999 \
  --validation 1000:1199 \
  --seed 12345 \
  --pop 800 \
  --generations 400 \
  --fset sum,mul,sin,cos,exp \
  --fitness rsquared
```


### Performance Tuning
For local benchmarks, use a release build. The examples below allow LLVM to
use the host CPU's instruction set for optimizations such as auto-vectorization.
To also enable explicit SIMD kernels, see [SIMD Fitness Evaluation](#simd-fitness-evaluation).

``` bash
# High-performance configuration for large datasets with native CPU optimizations
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cli -- \
  --dataset large_data.csv \
  --variables 0,1,2,3,4,5,6,7,8,9 \
  --target 10 \
  --header \
  --pop 2000 \
  --generations 1000 \
  --cores 32 \
  --range 0:7999 \
  --validation 8000:9999 \
  --fset sum,mul,div,sqrt

# Quick test run with a minimal function set
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cli -- \
  --dataset test_data.csv \
  --variables 0,1 \
  --target 2 \
  --pop 100 \
  --generations 50 \
  --fset sum,mul
```

For batch and benchmark runs, add `--no-progress` or `--output-type empty`.

### TUI Mode Features
The **Terminal User Interface (TUI)** displays evolution statistics and the current
best individual, followed by the final best solution when evolution ends. Press `q`
or `Esc` to close the display. Training continues until a stopping condition is met.

### Build Options

```bash
# Release build of the CLI
cargo build --release --features cli

# Release build optimized for the build machine
RUSTFLAGS="-C target-cpu=native" cargo build --release --features cli

# Run in release mode with native optimizations
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cli -- \
  --dataset data.csv \
  --variables 0,1,2 \
  --target 3 \
  --header \
  --fset sum,sub,mul,div,pow
```

Evaluation is performed in batches over dataset rows using `ndarray` with single-precision floating point (`f32`) for optimal memory and computational efficiency.

## Configuration Files

The application now supports TOML configuration files for easier parameter management:

Keys use **underscores**, matching the long option names with `-` replaced by `_`
(`--output-type` becomes `output_type`). Unknown keys are silently ignored, so a
misspelled key produces no error and no effect — double-check spelling.

### Example Configuration File (config.toml)
```toml
# Dataset
dataset = "data.csv"
variables = [0, 1, 2]   # Variable columns
target = 3              # Target column
header = true           # File has header
separator = ","         # Field separator

# Evolution parameters
pop = 1000              # Population size
generations = 500       # Number of generations
max_time = { secs = 60, nanos = 0 } # Optional maximum duration (60 seconds)
cores = 4               # CPU cores to use
seed = 42               # Seed for reproducibility

# Data ranges (inclusive on both ends)
range = [0, 799]        # Training range
validation = [800, 999] # Validation range

# Custom functions
fset = ["sum", "mul", "sin", "cos", "exp", "log"]

# Fitness and output
fitness = "mse"             # Fitness function type
linear_scaling = true       # Fit a + b * prediction using training data (default: false)
optimize_constants = true   # Optimize individual constants with Differential Evolution (default: false)
optimize_probability = 0.14159 # Probability of selecting an individual for optimization
val_metrics = ["mse", "mae"]
output_type = "progress"    # Output mode: progress, tui, empty
no_progress = false         # Hide progress bar
pstdout = false             # Progress to stdout
cache_size = 100000         # Cache size

# CSV logging and results export
csv_output = "results.csv"
csv_metrics = ["best_fitness", "diversity", "generation_time"]
result = "results.json"         # JSON file for saving the best individual
```

In Rust, set `Config.max_time` to `Some(std::time::Duration::from_secs(60))`.
In Python, pass whole seconds to `SymbolicRegressor(max_time=60)`. The default
`None` disables the limit. Zero stops after initialization. The low-level
`_core.fit` accepts a mapping with `secs` and `nanos`. The fitted estimator
exposes `termination_reason_`, `generations_completed_` and `elapsed_` (seconds).
The estimator defaults to `mse_nodes`. Use `fitness="mse_nodes"` for the CLI default.

### Using Configuration Files
```bash
# Use a configuration file
cargo run --features cli -- --config config.toml

# Override specific parameters from config file
cargo run --features cli -- --config config.toml --pop 2000 --generations 1000

# Mix of config file and CLI arguments
cargo run --features cli -- --config experiments/housing.toml --output-type tui
```

## SIMD Fitness Evaluation

The CLI and Python bindings both use the scalar implementation by default.
Enable the `simd` Cargo feature at build time to use explicit SIMD operations
for fitness evaluation and, when enabled, linear scaling. Each build is
independent. Building the CLI with SIMD leaves the installed Python package
unchanged.

### CLI

From the repository root, build the release binary with SIMD enabled:

```bash
cargo build --release --features cli,simd
```

With `cargo run`, enable both features on each invocation.

```bash
cargo run --release --features cli,simd -- \
  --dataset data.csv --variables 0,1,2 --target 3 --header
```

The standard startup summary shows `SIMD optimization: enabled` for SIMD builds.

### Python

Activate your [Python environment](#python-usage) and run this command from
the repository root. The `rustgp/simd` syntax enables the feature on the
Rust library used by the Python extension.

```bash
MATURIN_PEP517_ARGS="--features rustgp/simd" \
  python -m pip install --no-cache-dir ./rustgp-py
```

For development with Maturin installed, you can instead run:

```bash
cd rustgp-py
maturin develop --release --features rustgp/simd
```

Restart any running Python interpreter or notebook kernel after rebuilding.
Use `SymbolicRegressor` as usual. To switch back to the default implementation,
repeat the build without the feature flag.

### CPU optimizations and reproducibility

`RUSTFLAGS="-C target-cpu=native"` lets the compiler use the build machine's
CPU instructions. It is independent of the `simd` feature. You can combine
both options by running the following command before the build:

```bash
export RUSTFLAGS="-C target-cpu=native"
```

Run native binaries and wheels only on compatible CPUs.

Speedups depend on the CPU, dataset, and workload. SIMD reductions can change
floating-point rounding and, in turn, which individuals survive selection.
For reproducible benchmarks, record the CPU, build flags, and SIMD setting
alongside the random seed.

## Constant Optimization with Differential Evolution

Enable constant optimization with `--optimize-constants`; it uses Differential
Evolution (DE), whose parameters can be adjusted with the `--de-*` options above.
The `--optimize-probability` option controls the probability of selecting an
individual for this optimization; its default is `0.14159`.

```bash
cargo run --release --features cli -- \
  --dataset data/regression.csv \
  --variables 0,1,2 \
  --target 3 \
  --header \
  --optimize-constants \
  --optimize-probability 0.2
```

With the default settings, each DE optimization performs 5 initial evaluations
and 15 trial evaluations, up to 20 evaluations instead of one ordinary
evaluation. With a population size `pop_size`, `trials` trials, and a fraction
`p` of evaluated individuals selected (all eligible), the approximate evaluation
count scales by `1 + p × (pop_size + trials - 1)`; at the defaults, this is
`1 + 19p` (about `4.8×` at probability `0.2`). This estimates evaluation work,
not a guaranteed wall-clock runtime multiplier; actual cost depends on the
individuals and dataset.


## Rust Library Usage

Use `fit_data` and `fit` without enabling any Cargo features.
Register a custom `EvolutionObserver` to receive training events, or enable
`cli` for the built-in `ProgressBarObserver` and `TuiObserver`.

```rust
use rustgp::{config::Config, fit_data, ui::EvolutionNotifier};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let y = vec![1.0, 3.0, 5.0, 7.0];
    let config = Config {
        pop: Some(100),
        generations: Some(20),
        seed: Some(42),
        ..Config::default()
    };

    let model = fit_data(&x, &y, None, None, &config, EvolutionNotifier::new())?;
    println!("{} ({:?})", model.expression(), model.fitness());
    println!("{:?}", model.predict(&[vec![4.0], vec![5.0]])?);
    Ok(())
}
```

`fit_data` accepts optional validation data `Some((&x_val, &y_val))` and optional feature names. It ignores CSV logging settings. To train from a file instead, set `dataset`, `variables`, and `target` in `Config` and call `rustgp::fit(config, None)`. Both functions return an `EvolutionResult`. Pass only feature columns to `model.predict(...)`, in training order (`Config::variables` for file-based training), without the target column.

## Python Usage

Build and install the PyO3 bindings from the repository root with a Rust toolchain and Python 3.9 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ./rustgp-py
```

The build uses `maturin` and installs NumPy and scikit-learn as dependencies.
For a SIMD build, replace the last command with the pip command in
[SIMD Fitness Evaluation](#simd-fitness-evaluation).

```python
import numpy as np
from rustgp import SymbolicRegressor

X = np.arange(20, dtype=np.float32).reshape(-1, 1)
y = 2 * X[:, 0] + 1
model = SymbolicRegressor(population_size=100, generations=20, random_state=42)
model.fit(X[:15], y[:15], eval_set=(X[15:], y[15:]))

print(model.expression_)
print(model.fitness_)
print(model.predict(X[15:]))
```

`eval_set` is optional and supplies data for validation metrics. Without it, validation uses the training data. The estimator preserves string feature names from pandas DataFrames; prediction inputs must match the training features in number and order.


## Dependencies
The versions below are the requirements declared in `Cargo.toml`.

### Core library

- **anyhow** (1.0) - Error handling and propagation
- **rand** (0.9.1) - Random number generation
- **ndarray** (0.15) - N-dimensional arrays for data handling
- **rayon** (1.10.0) - Parallel computation for population evolution
- **num_cpus** (1.16) - CPU core detection
- **moka** (0.12) - Synchronous in-memory cache
- **serde** (1.0) - Serialization and deserialization
- **rustc-hash** (2.0) - Fast hashing for structural tree hashes

### Optional dependencies for `cli`

- **clap** (4.0) - Command line argument parsing
- **crossterm** (0.27) - Cross-platform terminal manipulation
- **indicatif** (0.17) - Progress bars and status indicators
- **ratatui** (0.28) - Terminal User Interface framework
- **serde_json** (1.0) - JSON result serialization
- **tikv-jemallocator** (0.6.0) - Global allocator for the CLI executable
- **toml** (0.8) - TOML configuration file parsing

### Optional dependency for `simd`

- **wide** (1.7.1) - SIMD-compatible numeric operations

## Performance
- Optional [SIMD kernels](#simd-fitness-evaluation) for fitness evaluation and linear scaling
- Utilizes all available CPU cores through Rayon parallelization
- Vectorized batch evaluation using `ndarray` for high computational throughput
- 32-bit floating-point (`f32`) precision for memory and cache efficiency
- Customizable function sets reduce search space and improve convergence
- Caching reduces redundant computations
- Progress tracking provides real-time feedback during evolution


## Roadmap & TODO List

### ✅ Completed Features
- ✔️ **Expression Cache** - Performance optimization with bounded caching
- ✔️ **Vectorized Operations** - Optional SIMD support at build time
- ✔️ **Multi-threading** - Full parallelization with Rayon
- ✔️ **Population Diversity** - Metrics to monitor genetic diversity
- ✔️ **Training/Validation Split** - Automatic data separation for validation
- ✔️ **Custom Variable Names** - Support for descriptive variable labels
- ✔️ **Fixed Seed** - Complete experiment reproducibility
- ✔️ **Customizable Function Set** - Granular control over available mathematical operations
- ✔️ **Multi-objective Optimization** - Fitness objectives are ordered using Pareto dominance and lexicographic ordering; this is not a full NSGA-II implementation
- ✔️ **Selectable Fitness Functions** - Multiple fitness evaluation methods (MSE, MAE, R²)
- ✔️ **Configurable Cache Size** - Set the maximum number of cached expressions
- ✔️ **32-bit Float Precision** - Single-precision (`f32`) evaluation for memory and performance efficiency
- ✔️ **Real-time Plotting** - Live charts of evolution progress
- ✔️ **CSV Logging** - Comprehensive evolution metrics logging
- ✔️ **TUI (Terminal UI)** - Advanced terminal user interface
- ✔️ **Configuration File** - TOML configuration file support
- ✔️ **Programmatic Training and Prediction** - Rust API and scikit-learn-compatible Python estimator


### 🚧 In Development
- 🔄 **Memory Optimization** - Reducing memory usage for large datasets

### 📋 Planned Features

#### 🎯 High Priority
- ❌ **Array Tree** - Represents the tree as an array to exploit locality in memory
- ❌ **Custom Fitness Functions** - Ability to define custom fitness functions
- ❌ **Early Stopping** - Automatic termination based on convergence criteria
- ❌ **Model Export** - Export models to standard formats (ONNX, JSON, C++)
- ❌ **Compiled Evaluation Mode** - Specialized evaluation mode for improved performance


#### 🔧 Technical Improvements
- ❌ **GPU Acceleration** - CUDA/OpenCL support for GPU computation
- ❌ **Distributed Computing** - Distributed execution on clusters
- ❌ **Advanced Crossover Operators** - More sophisticated crossover operators
- ❌ **Adaptive Parameters** - Evolutionary parameters that adapt dynamically
- ❌ **Constraint Handling** - Support for solution constraints
- ❌ **Multi-objective Sparsity** - Sparsity instead of Lexicographic sorting
- ❌ **Batching with Fixed Batch Size** - For working with a large dataset that does not fit in memory
- ❌ **Add SIMD nodes** Explicit SIMD instructions for complex operations (i.e. sine, cosine, ...)

#### 📊 Analysis and Visualization
- ❌ **Population Analytics** - In-depth population analysis

#### 🛠️ Usability and Integration
- ❌ **REST API** - REST API for web service integration

#### 🎨 Alternative Interfaces
- ❌ **Web Interface** - Web interface for non-technical users

### 📝 Contributions Welcome
The following areas are particularly suitable for external contributions:
- 🤝 **Additional Mathematical Functions** (special functions, logical operators)
- 🤝 **Input/Output Formats** (HDF5, Parquet, Arrow)
- 🤝 **Documentation and Tutorials** (examples, detailed guides)
- 🤝 **Testing and Benchmarking** (test cases, reference datasets)
- 🤝 **TUI Enhancements** (new charts, interactive features, themes)

### 🐛 Known Issues and Limitations
- ⚠️ **Memory Usage** - Investigate potential memory issues with saving information in very long runs
- ⚠️ **Cross-platform Testing** - More extensive testing on Windows
- ⚠️ **SIMD Portability** - Add SIMD portability not implemented by `wide` crate

---


## License
This project is licensed under the MIT License - see the LICENSE file for details.
