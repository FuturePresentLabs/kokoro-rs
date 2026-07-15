//! CLI matching the `airtime` subprocess contract (see
//! `~/src/airtime/src/tts/kokoro.rs`): flags `--model --voices --voice --out`, text
//! read from stdin, WAV written to `--out`. Exit 0 + a written file on success; exit
//! nonzero + a stderr message on any failure.

use std::io::Read;

struct Args {
    model: String,
    voices: String,
    voice: String,
    out: String,
}

fn parse_args() -> Result<Args, String> {
    let mut model = None;
    let mut voices = None;
    let mut voice = None;
    let mut out = None;

    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--model" => model = Some(value),
            "--voices" => voices = Some(value),
            "--voice" => voice = Some(value),
            "--out" => out = Some(value),
            other => return Err(format!("unknown flag {other}")),
        }
    }

    Ok(Args {
        model: model.ok_or("missing --model")?,
        voices: voices.ok_or("missing --voices")?,
        voice: voice.ok_or("missing --voice")?,
        out: out.ok_or("missing --out")?,
    })
}

fn run() -> Result<(), String> {
    let args = parse_args()?;

    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .map_err(|e| format!("read stdin: {e}"))?;

    let mut kokoro = kokoro_rs::Kokoro::load(&args.model, &args.voices)?;
    let samples = kokoro.synth(&text, &args.voice, 1.0)?;
    let wav = kokoro_rs::wav_bytes(&samples, kokoro_rs::SAMPLE_RATE);
    std::fs::write(&args.out, wav).map_err(|e| format!("write {}: {e}", args.out))?;

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("kokoro-cli: {e}");
        std::process::exit(1);
    }
}
