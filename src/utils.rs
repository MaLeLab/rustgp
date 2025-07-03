use crate::types::Fprec;

pub fn format_fitness_value(value: &Vec<Fprec>) -> String {
    let values = value
        .iter()
        .map(|&x| {
            if x == Fprec::INFINITY {
                "∞".to_string()
            } else if x > 1e6 {
                format!("{:.2e}", x)
            } else {
                format!("{:.4}", x)
            }
        })
        .collect::<Vec<String>>()
        .join(",");

    format!("[{}]", values)
}