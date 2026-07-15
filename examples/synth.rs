fn main() {
    let text = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello, this is a test.".into());
    let out = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "/tmp/rust_kokoro.wav".into());
    let mut k = kokoro_rs::Kokoro::load("models/kokoro-v1.0.onnx", "models/voices.bin")
        .expect("load kokoro");
    let s = k.synth(&text, "af_heart", 1.0).expect("synth");
    std::fs::write(&out, kokoro_rs::wav_bytes(&s, kokoro_rs::SAMPLE_RATE)).unwrap();
    eprintln!(
        "rust: {} samples ({:.2}s) -> {}",
        s.len(),
        s.len() as f32 / 24000.0,
        out
    );
}
