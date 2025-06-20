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

## Dependencies

- rand (0.9.1) - Random number generation
- rayon (1.10.0) - Parallel computation
- ndarray (0.15.6) - N-dimensional arrays
- clap (4.5.40) - Command line argument parsing
- indicatif (0.17.11) - Progress bars
- num_cpus (1.17.0) - CPU core detection
- anyhow (1.0.98) - Error handling

## Installation

Add this to your `Cargo.toml`:
