# kokoro-rs

Rust-native [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) TTS: text →
phonemes → ONNX → 24 kHz WAV. A faithful port of the python `kokoro-onnx`
pipeline, with no python / onnxruntime-python dependency.

Pipeline: text → phonemize (espeak-ng, IPA + stress) → tokenize (embedded
vocab) → ONNX inference (`ort`) → trim silence → concatenate → WAV.

## Feature flags

- **default** (no flags) — the pure tokenizer (`tokenize`) and `wav_bytes`
  only. No system dependencies, no `unsafe`.
- **`espeak`** — adds `phonemize()`, text → IPA phonemes via FFI to
  `libespeak-ng`. Needs the system library at link time:
  - macOS: `brew install espeak-ng`
  - Debian/Ubuntu: `apt install libespeak-ng-dev`
- **`synth`** — the full pipeline: `espeak` + ONNX inference (`ort`) + voice
  styles (`ndarray`/`ndarray-npy`). `ort` downloads a prebuilt onnxruntime at
  build time unless one is already available on your system. This is what you
  need for `Kokoro::load`/`synth`/`synth_clauses` and the `kokoro-cli` binary.

## Model assets

You need two files, neither of which is committed to this repo (see
`.gitignore`):

- `kokoro-v1.0.onnx` — the Kokoro ONNX model
- `voices.bin` — an npz of per-voice `[510, 1, 256]` style tables

For local development, copies already exist at
`~/src/fpl/ohm/ohmOS/models/{kokoro-v1.0.onnx,voices.bin}`. Otherwise, see the
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) model card / the
`kokoro-onnx` python project for where to obtain them.

## Usage

### Library

```rust
let mut kokoro = kokoro_rs::Kokoro::load("kokoro-v1.0.onnx", "voices.bin")?;
let samples = kokoro.synth("Hello, this is a test.", "af_heart", 1.0)?;
std::fs::write("out.wav", kokoro_rs::wav_bytes(&samples, kokoro_rs::SAMPLE_RATE))?;
```

For per-clause sample ranges (e.g. for downstream word-timing / karaoke
captions), use `synth_clauses` instead of `synth`:

```rust
let (samples, clauses) = kokoro.synth_clauses(text, "af_heart", 1.0)?;
for c in &clauses {
    println!("{:?} -> samples {}..{}", c.phonemes, c.range.start, c.range.end);
}
```

Each `ClauseAudio` covers one punctuation-delimited batch (see
`split_phonemes` internally); ranges are contiguous and non-overlapping and
together cover the full `samples` output — callers can allocate word windows
within a clause proportional to its phoneme count.

### CLI (`kokoro-cli`, needs `synth`)

Matches the subprocess contract used by `airtime`'s `KokoroTts`
(`~/src/airtime/src/tts/kokoro.rs`): flags for model/voices/voice/output path,
text piped in on stdin.

```sh
echo "Hello, this is a test." | cargo run --release --features synth --bin kokoro-cli -- \
  --model kokoro-v1.0.onnx --voices voices.bin --voice af_heart --out out.wav
```

Exits 0 and writes `--out` on success; exits nonzero with a message on
stderr on failure (missing/invalid args, bad model/voices path, empty or
unreadable stdin, synth failure, or an unwritable output path).
