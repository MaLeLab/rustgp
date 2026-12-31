use rustgp::ui::EvolutionNotifier;
use rustgp::{Config, EvolutionResult, TerminationReason, fit, fit_data};

fn small_config() -> Config {
    Config {
        pop: Some(20),
        generations: Some(2),
        seed: Some(42),
        ..Config::default()
    }
}

#[test]
fn public_api_trains_and_predicts_from_memory_and_file() {
    let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let y = vec![1.0, 3.0, 5.0, 7.0];

    let in_memory: EvolutionResult =
        fit_data(&x, &y, None, None, &small_config(), EvolutionNotifier::new()).unwrap();

    let predictions = in_memory.predict(&x).unwrap();
    assert_eq!(predictions.len(), x.len());
    assert!(matches!(
        in_memory.termination_reason(),
        TerminationReason::MaxGenerations
    ));

    let file_config = Config {
        dataset: Some(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/linear_scaling_test.csv"
        ).into()),
        variables: Some(vec![0]),
        target: Some(1),
        header: Some(true),
        ..small_config()
    };

    let from_file: EvolutionResult = fit(file_config, None).unwrap();
    assert_eq!(from_file.predict(&x).unwrap().len(), x.len());
}

#[test]
fn inverted_initial_depths_return_an_error_for_both_entry_points() {
    let config = Config {
        init_min_depth: Some(5),
        init_max_depth: Some(3),
        ..small_config()
    };
    let err = fit_data(&[vec![1.0]], &[2.0], None, None, &config, EvolutionNotifier::new())
        .err()
        .expect("fit_data accepted inverted depths");
    assert!(err.to_string().contains("init_min_depth"));

    let from_file = Config {
        dataset: Some(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/linear_scaling_test.csv"
        ).into()),
        variables: Some(vec![0]),
        target: Some(1),
        header: Some(true),
        ..config
    };
    let err = fit(from_file, None).err().expect("fit accepted inverted depths");
    assert!(err.to_string().contains("init_min_depth"));
}

#[test]
fn equal_initial_depths_are_valid() {
    let config = Config {
        init_min_depth: Some(2),
        init_max_depth: Some(2),
        ..small_config()
    };
    assert!(fit_data(&[vec![1.0]], &[2.0], None, None, &config, EvolutionNotifier::new()).is_ok());
}
