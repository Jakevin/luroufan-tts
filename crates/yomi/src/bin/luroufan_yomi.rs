use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use luroufan_yomi::{BilingualFrontend, LuroufanFrontend};
use serde::Deserialize;

#[derive(Deserialize)]
struct InputLine {
    text: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut yomi_path: Option<PathBuf> = None;
    let mut batch_jsonl = false;
    let mut no_overrides = false;
    let mut bilingual = false;
    let mut text_arg: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--yomi" => {
                i += 1;
                yomi_path = Some(PathBuf::from(args.get(i).ok_or("--yomi needs a path")?));
            }
            "--batch-jsonl" => batch_jsonl = true,
            "--no-overrides" => no_overrides = true,
            "--bilingual" => bilingual = true,
            "--text" => {
                i += 1;
                text_arg = Some(args.get(i).ok_or("--text needs a string")?.clone());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
        i += 1;
    }

    let path = yomi_path.ok_or("--yomi <luroufan-yomi.gguf> is required")?;
    let bytes = fs::read(&path)?;

    if bilingual {
        let bf = BilingualFrontend::from_yomi_bytes(&bytes)?;
        if batch_jsonl {
            let stdin = io::stdin();
            let stdout = io::stdout();
            let mut out = io::BufWriter::new(stdout.lock());
            for line in stdin.lock().lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let inp: InputLine = serde_json::from_str(&line)?;
                let bs = bf.read_one(&inp.text);
                serde_json::to_writer(&mut out, &bs)?;
                out.write_all(b"\n")?;
            }
            out.flush()?;
        } else if let Some(text) = text_arg {
            let sents = bf.frontend_sentences(&text);
            println!("{}", serde_json::to_string(&sents)?);
        } else {
            return Err("provide --batch-jsonl or --text <string>".into());
        }
        return Ok(());
    }

    let fe = LuroufanFrontend::from_bytes(&bytes)?;

    if batch_jsonl {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = io::BufWriter::new(stdout.lock());
        for line in stdin.lock().lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let inp: InputLine = serde_json::from_str(&line)?;
            let fo = fe.read_one_with_options(&inp.text, !no_overrides);
            serde_json::to_writer(&mut out, &fo)?;
            out.write_all(b"\n")?;
        }
        out.flush()?;
    } else if let Some(text) = text_arg {
        let sents = fe.frontend_sentences(&text, 60);
        println!("{}", serde_json::to_string(&sents)?);
    } else {
        return Err("provide --batch-jsonl or --text <string>".into());
    }
    Ok(())
}
