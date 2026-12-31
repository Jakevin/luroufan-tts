//! Dump deterministic `Model::stages_with_film` tensors as JSON for exact Python-vs-Rust parity checking.
use chibi_core::gguf::read as read_gguf;
use chibi_tts::film::FilmAdapter;
use chibi_tts::model::{Model, Options};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: film_parity <trunk.gguf> <film.gguf> <ids_csv> <tones_csv>");
        std::process::exit(2);
    }
    let trunk_b = std::fs::read(&args[1]).expect("read trunk");
    let film_b = std::fs::read(&args[2]).expect("read film");
    let ids: Vec<usize> = args[3].split(',').map(|s| s.parse().unwrap()).collect();
    let tones: Vec<usize> = args[4].split(',').map(|s| s.parse().unwrap()).collect();

    let g = read_gguf(&trunk_b).expect("parse trunk");
    let model = Model::new(&g).expect("model");
    let film = FilmAdapter::from_bytes(&film_b).expect("film");
    let opts = Options {
        voice: film.anchor_voice,
        speed: 1.0,
        pitch_shift: 0.0,
        pitch_range: 1.0,
        seed: 0,
    };
    let max_samples = model.config.max_frames * model.config.hop;
    let zeros = vec![0f32; max_samples];
    let (out, stages) = model
        .stages_with_film(&ids, &tones, &opts, Some(&film), Some(&zeros), Some(&zeros), None)
        .expect("stages_with_film");

    println!(
        "{{\"anchor\":{},\"durations\":{:?},\"hidden\":{:?},\"predicted\":{:?},\"prosody\":{:?},\"acoustic\":{:?},\"audio\":{:?}}}",
        film.anchor_voice, out.durations, stages.hidden, stages.predicted, stages.prosody, stages.acoustic, out.audio
    );
}
