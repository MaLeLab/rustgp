use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use anyhow::Context;
use crate::types::Fprec;

pub fn detect_separator(filename: &PathBuf) -> char {
    if let Some(ext) = filename.extension() {
        match ext.to_str() {
            Some("tsv") => '\t',
            Some("csv") => ',',
            _ => ','  // default a CSV
        }
    } else {
        ','
    }
}

pub fn read_data_file(
    file_path: &PathBuf,
    separator: char,
    has_header: bool,
    variable_cols: &[usize],
    target_col: usize
) -> anyhow::Result<(Vec<Vec<Fprec>>, Option<Vec<String>>)> {
    let file = File::open(file_path)
        .with_context(|| format!("Impossibile aprire il file: {}", file_path.display()))?;

    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let mut variable_names: Option<Vec<String>> = None;

    // Gestione header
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

            println!("📊 Colonne rilevate:");
            for (i, header) in headers.iter().enumerate() {
                let marker = if variable_cols.contains(&i) {
                    "📈 (variabile)"
                } else if i == target_col {
                    "🎯 (target)"
                } else {
                    "   (ignorata)"
                };
                println!("  [{}] {} {}", i, header.trim(), marker);
            }
        }
    }

    let mut data = Vec::new();
    let mut line_num = if has_header { 2 } else { 1 };

    for line_result in lines {
        let line = line_result
            .with_context(|| format!("Errore lettura linea {}", line_num))?;

        if line.trim().is_empty() {
            line_num += 1;
            continue;
        }

        let fields: Vec<&str> = line.split(separator).collect();

        // Verifica che tutte le colonne richieste esistano
        let max_col = variable_cols.iter().max().copied().unwrap_or(0).max(target_col);
        if fields.len() <= max_col {
            return Err(anyhow::anyhow!(
                "Linea {}: trovate {} colonne, ma serve almeno la colonna {}",
                line_num, fields.len(), max_col
            ));
        }

        // Estrae i valori delle variabili
        let mut row_data: Vec<Fprec> = Vec::new();
        for &col in variable_cols {
            let value= fields[col].trim().parse::<Fprec>()
                .with_context(|| format!(
                    "Linea {}, colonna {}: '{}' non è un numero valido",
                    line_num, col, fields[col].trim()
                ))?;
            row_data.push(value);
        }

        // Aggiunge il valore target
        let target_value = fields[target_col].trim().parse::<Fprec>()
            .with_context(|| format!(
                "Linea {}, colonna target {}: '{}' non è un numero valido",
                line_num, target_col, fields[target_col].trim()
            ))?;
        row_data.push(target_value);

        data.push(row_data);
        line_num += 1;
    }

    if data.is_empty() {
        return Err(anyhow::anyhow!("Il file non contiene dati validi"));
    }

    println!("📁 Caricati {} record con {} variabili", data.len(), variable_cols.len());

    Ok((data, variable_names))
}
