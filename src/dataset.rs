use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use anyhow::Context;

/// Metadata for the entire input file, before training and validation ranges are applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetSummary {
    /// Number of data rows, excluding the header and blank lines.
    pub records: usize,
    /// Number of selected input features in prediction order.
    pub variable_count: usize,
    /// All header fields in file order, including ignored columns.
    /// The position is the zero-based file index. Without a header this is `None`.
    pub columns: Option<Vec<ColumnInfo>>,
}

/// A column from the input file's header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnInfo {
    /// Original header text, preserving whitespace.
    pub name: String,
    /// How the column is used in this run.
    pub role: ColumnRole,
}

/// Purpose of a source column in a symbolic regression run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnRole {
    /// An input feature. This takes precedence if the column is also the target.
    Variable,
    /// The response to predict.
    Target,
    /// A column excluded from the training and validation matrices.
    Ignored,
}

pub(crate) struct LoadedDataset {
    pub(crate) rows: Vec<Vec<f32>>,
    pub(crate) variable_names: Option<Vec<String>>,
    pub(crate) summary: DatasetSummary,
}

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
/// optional feature names and a [`DatasetSummary`] in file order. Indices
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
) -> anyhow::Result<LoadedDataset> {
    let file = File::open(file_path)
        .with_context(|| format!("Unable to open file: {}", file_path.display()))?;

    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let columns = if has_header {
        let header = lines.next().transpose()?.context("File contains no valid data")?;
        Some(header.split(separator).enumerate().map(|(i, name)| {
            let role = if variable_cols.contains(&i) {
                ColumnRole::Variable
            } else if i == target_col {
                ColumnRole::Target
            } else {
                ColumnRole::Ignored
            };
            ColumnInfo { name: name.to_owned(), role }
        }).collect::<Vec<_>>())
    } else {
        None
    };

    let variable_names = columns.as_ref().map(|columns| {
        variable_cols.iter().map(|&col| {
            columns.get(col)
                .map(|column| column.name.trim().to_owned())
                .unwrap_or_else(|| format!("var_{col}"))
        }).collect()
    });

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

    let summary = DatasetSummary {
        records: data.len(),
        variable_count: variable_cols.len(),
        columns,
    };
    Ok(LoadedDataset { rows: data, variable_names, summary })
}
