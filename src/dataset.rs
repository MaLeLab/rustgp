use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use anyhow::Context;
use std::fmt::Write;

/// Returns a tab for the lowercase `.tsv` extension and a comma for all other paths.
pub(crate) fn detect_separator(filename: &PathBuf) -> char {
    if let Some(ext) = filename.extension() {
        match ext.to_str() {
            Some("tsv") => '\t',
            Some("csv") => ',',
            _ => ','  // default to CSV
        }
    } else {
        ','
    }
}

/// Loads selected numeric columns and a target from a delimited text file.
///
/// Returns rows with features in `variable_cols` order followed by the target,
/// optional feature names from the header and a formatted summary. Indices
/// start at zero. Blank data lines are skipped. The reader splits on the
/// delimiter directly and does not interpret CSV quoting.
///
/// # Errors
///
/// Returns an error on I/O failure, a missing or nonnumeric selected field,
/// or a file with no data records.
pub(crate) fn read_data_file(
    file_path: &PathBuf,
    separator: char,
    has_header: bool,
    variable_cols: &[usize],
    target_col: usize
) -> anyhow::Result<(Vec<Vec<f32>>, Option<Vec<String>>, String)> {
    let mut summary = String::from("Dataset Statistics");
    let file = File::open(file_path)
        .with_context(|| format!("Unable to open file: {}", file_path.display()))?;

    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let mut variable_names: Option<Vec<String>> = None;

    // Header handling
    if has_header {
        if let Some(header_line) = lines.next() {
            let header_line = header_line?;
            let headers: Vec<&str> = header_line.split(separator).collect();

            variable_names = Some(
                variable_cols.iter()
                    .map(|&col| {
                        headers.get(col)
                            .map(|s| s.trim().to_string())
                            .unwrap_or_else(|| format!("var_{}", col))
                    })
                    .collect()
            );

            summary.push_str("\n  Detected columns:");
            for (i, header) in headers.iter().enumerate() {
                let marker = if variable_cols.contains(&i) {
                    " (variable)"
                } else if i == target_col {
                    " (target)"
                } else {
                    " (ignored)"
                };
                write!(summary, "\n    [{i}] {header}{marker}")?;
            }
        }
    }

    let mut data = Vec::new();
    let mut line_num = if has_header { 2 } else { 1 };

    for line_result in lines {
        let line = line_result
            .with_context(|| format!("Error reading line {}", line_num))?;

        if line.trim().is_empty() {
            line_num += 1;
            continue;
        }

        let fields: Vec<&str> = line.split(separator).collect();

        // Verify that all required columns exist
        let max_col = variable_cols.iter().max().copied().unwrap_or(0).max(target_col);
        if fields.len() <= max_col {
            return Err(anyhow::anyhow!(
                "Line {}: found {} columns, but need at least column {}",
                line_num, fields.len(), max_col
            ));
        }

        // Extract variable values
        let mut row_data: Vec<f32> = Vec::new();
        for &col in variable_cols {
            let value= fields[col].trim().parse::<f32>()
                .with_context(|| format!(
                    "Line {}, column {}: '{}' is not a valid number",
                    line_num, col, fields[col].trim()
                ))?;
            row_data.push(value);
        }

        // Add target value
        let target_value = fields[target_col].trim().parse::<f32>()
            .with_context(|| format!(
                "Line {}, target column {}: '{}' is not a valid number",
                line_num, target_col, fields[target_col].trim()
            ))?;
        row_data.push(target_value);

        data.push(row_data);
        line_num += 1;
    }

    if data.is_empty() {
        return Err(anyhow::anyhow!("File contains no valid data"));
    }

    write!(summary, "\n  Loaded {} records with {} variables", data.len(), variable_cols.len())?;

    Ok((data, variable_names, summary))
}