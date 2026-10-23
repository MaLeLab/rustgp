use crossterm::style::{StyledContent, Stylize};

pub fn format_fitness_value(value: &Vec<f32>) -> String {
    let values = value
        .iter()
        .map(|&x| {
            if x == f32::INFINITY {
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

#[macro_export]
macro_rules! surround {
    ($($item:expr),* $(,)?) => {{
        use crossterm::style::Stylize;
        use std::fmt::Write;

        let width = $crate::utils::TERM_WIDTH.saturating_sub(3);
        let mut visible_len = 0usize;
        let mut buffer = String::new();

        let _ = write!(buffer, "{}", "│  ".dark_grey());

        'items: {
            $(
                let item = $item;
                let content = item.content();
                let item_len = content.chars().count() + 1;

                if visible_len + item_len > width {
                    const ELLIPSIS: &str = "[...]";
                    let remaining = width.saturating_sub(visible_len);

                    if remaining >= ELLIPSIS.len() {
                        let available = remaining - ELLIPSIS.len();

                        let shortened: String =
                            content.chars().take(available).collect();

                        let _ = write!(buffer, "{}", shortened);
                        visible_len += shortened.chars().count();

                        let _ = write!(buffer, "{}", ELLIPSIS);
                        visible_len += ELLIPSIS.len();
                    } else {
                        let _ = write!(buffer, "{}", ".".repeat(remaining));
                        visible_len += remaining;
                    }

                    break 'items;
                }

                let _ = write!(buffer, "{} ", item);
                visible_len += item_len;
            )*
        }

        let padding = width.saturating_sub(visible_len);
        let _ = write!(
            buffer,
            "{}",
            format!("{}│", " ".repeat(padding)).dark_grey()
        );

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