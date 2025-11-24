use crossterm::style::{StyledContent, Stylize};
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

pub fn b(s: &str) -> StyledContent<&str> { s.dark_grey() }
pub fn k(s: &str) -> StyledContent<&str> { s.blue().bold() }
pub fn v(s: String) -> StyledContent<String> { s.white() }

pub const TERM_WIDTH: usize = 80;

#[macro_export] macro_rules! surround {
    ( $($item:expr),* $(,)? ) => {{
        use crossterm::style::Stylize;
        use std::fmt::Write;
        use std::cmp::max;

        let width = $crate::utils::TERM_WIDTH - 3;
        let mut visible_len = 0;
        let mut buffer = String::new();
        let mut truncated = false;

        let _ = write!(buffer, "{}", "│  ".dark_grey());

        $(
            if !truncated {
                let item_len = $item.content().len() + 1;
                if visible_len + item_len > width {
                    if item_len > 6 {
                        let shorted = $item.content().chars().take(width - visible_len - 7).collect::<String>();
                        let _ = write!(buffer, "{}", shorted);
                        visible_len += shorted.len();
                    }

                    let _ = write!(buffer, "{}", "[...]");
                    visible_len += 5;
                    truncated = true;
                } else {
                    visible_len += item_len;
                    let _ = write!(buffer, "{} ", $item);
                }
            }
        )*

        let padding_len = max(0, width - visible_len);
        let ending = format!("{}│", " ".repeat(padding_len));

        let _ = write!(buffer, "{}", ending.dark_grey());

        buffer
    }};
}

#[macro_export] macro_rules! header {
    ( $title:expr ) => {{
        use std::cmp::max;
        let title_len = $title.len();
        let width = $crate::utils::TERM_WIDTH - 6;
        let padding = max(0, width - title_len) as usize;
        format!("╭─── {} {}╮", $title, "─".repeat(padding))
    }};
}
#[macro_export] macro_rules! footer {
    () => {
        format!("╰─{}╯","─".repeat($crate::utils::TERM_WIDTH-2))
    };
}