//! Kokoro TTS in Rust — a faithful port of the `kokoro-onnx` python pipeline, with no
//! python / onnxruntime-python dependency. Pipeline: text → phonemes (espeak-ng) →
//! filter to the Kokoro vocab → token ids → ONNX (`ort`) → 24 kHz f32 audio → trim →
//! WAV.
//!
//! This module: the vocab + tokenizer (pure, always built) and the espeak-ng g2p
//! (behind `espeak`). The ONNX synth + voices + WAV land behind `synth`.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Max phonemes the model accepts (leaves room for the pad token at each end).
pub const MAX_PHONEME_LENGTH: usize = 510;
/// Kokoro's output sample rate.
pub const SAMPLE_RATE: u32 = 24000;

/// The Kokoro phoneme→token-id vocab (embedded from the upstream `config.json`).
fn vocab() -> &'static HashMap<char, i64> {
    static V: OnceLock<HashMap<char, i64>> = OnceLock::new();
    V.get_or_init(|| {
        let raw: HashMap<String, i64> =
            serde_json::from_str(include_str!("../vocab.json")).expect("vocab.json parses");
        // Keys are single Unicode scalars (IPA phonemes, punctuation, stress marks).
        raw.into_iter()
            .filter_map(|(k, v)| {
                let mut it = k.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => Some((c, v)),
                    _ => None,
                }
            })
            .collect()
    })
}

/// Map a phoneme string to Kokoro token ids — each char through the vocab, dropping
/// anything not in it (matches `kokoro-onnx`'s `filter(None, map(vocab.get, …))`).
pub fn tokenize(phonemes: &str) -> Vec<i64> {
    let v = vocab();
    phonemes
        .chars()
        .filter_map(|c| v.get(&c).copied())
        .collect()
}

/// The vocab punctuation kept through phonemization (preserved around clause breaks,
/// like `phonemizer(preserve_punctuation=True)`); all are in the Kokoro vocab.
#[cfg(feature = "espeak")]
const PUNCT: &[char] = &[
    ';', ':', ',', '.', '!', '?', '—', '…', '"', '(', ')', '\u{201c}', '\u{201d}',
];

/// Text → Kokoro phoneme string, matching `kokoro-onnx`'s tokenizer: phonemize each
/// clause with espeak-ng (IPA + stress), restore the punctuation around clauses, and
/// keep only vocab chars. `espeak` feature required.
#[cfg(feature = "espeak")]
pub fn phonemize(text: &str) -> String {
    let v = vocab();
    let mut result = String::new();
    let mut seg = String::new();
    let flush = |seg: &mut String, result: &mut String| {
        let t = seg.trim();
        if !t.is_empty() {
            result.push_str(espeak::to_phonemes(t).trim());
        }
        seg.clear();
    };
    for c in text.chars() {
        if PUNCT.contains(&c) {
            flush(&mut seg, &mut result);
            result.push(c);
            result.push(' '); // one space before the next clause
        } else {
            seg.push(c);
        }
    }
    flush(&mut seg, &mut result);
    // Keep only vocab chars, then trim (kokoro's final filter + strip).
    let kept: String = result.chars().filter(|c| v.contains_key(c)).collect();
    kept.trim().to_string()
}

/// espeak-ng FFI: the same `libespeak-ng` the python `phonemizer` drives, so the
/// phonemes match. IPA mode (`0x02`) with stress marks, per clause.
#[cfg(feature = "espeak")]
mod espeak {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::sync::{Mutex, OnceLock};

    extern "C" {
        fn espeak_Initialize(
            output: c_int,
            buflength: c_int,
            path: *const c_char,
            options: c_int,
        ) -> c_int;
        fn espeak_SetVoiceByName(name: *const c_char) -> c_int;
        fn espeak_TextToPhonemes(
            textptr: *mut *const c_void,
            textmode: c_int,
            phonememode: c_int,
        ) -> *const c_char;
    }

    // espeak keeps global state + isn't reentrant — serialize calls.
    static LOCK: Mutex<()> = Mutex::new(());
    static INIT: OnceLock<bool> = OnceLock::new();

    fn ensure_init() -> bool {
        *INIT.get_or_init(|| unsafe {
            // Data dir (the parent of `espeak-ng-data`): $ESPEAK_DATA_PATH, else the
            // library's compiled default (NULL).
            let path = std::env::var("ESPEAK_DATA_PATH").ok();
            let cpath = path.as_deref().map(|p| CString::new(p).unwrap());
            let pptr = cpath.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            // AUDIO_OUTPUT_SYNCHRONOUS = 0x01; returns the sample rate (>0) on success.
            let rate = espeak_Initialize(0x01, 0, pptr, 0);
            if rate <= 0 {
                return false;
            }
            let voice = CString::new("gmw/en-US").unwrap();
            espeak_SetVoiceByName(voice.as_ptr());
            true
        })
    }

    /// IPA phonemes for `text` (a single clause, no clause punctuation).
    pub fn to_phonemes(text: &str) -> String {
        let _g = LOCK.lock().unwrap();
        if !ensure_init() {
            return String::new();
        }
        let ctext = match CString::new(text) {
            Ok(c) => c,
            Err(_) => return String::new(),
        };
        let mut textptr: *const c_void = ctext.as_ptr() as *const c_void;
        let mut out = String::new();
        unsafe {
            while !textptr.is_null() {
                // espeakCHARS_UTF8 = 1; phonememode 0x02 = IPA (with stress).
                let p = espeak_TextToPhonemes(&mut textptr, 1, 0x02);
                if p.is_null() {
                    break;
                }
                out.push_str(&CStr::from_ptr(p).to_string_lossy());
            }
        }
        // ctext must outlive the loop (textptr points into it).
        drop(ctext);
        out
    }
}

/// The full Kokoro synth: load the ONNX model + voices, turn text into 24 kHz audio.
#[cfg(feature = "synth")]
pub use synth::{ClauseAudio, Kokoro};

#[cfg(feature = "synth")]
mod synth {
    use super::{phonemize, tokenize, MAX_PHONEME_LENGTH};
    use ndarray::{s, Array3};
    use ndarray_npy::NpzReader;
    use std::collections::HashMap;
    use std::fs::File;
    use std::io::BufReader;

    /// A loaded Kokoro model + its voice styles.
    pub struct Kokoro {
        session: ort::session::Session,
        /// voice name → `[510, 1, 256]` style table (indexed by token count).
        voices: HashMap<String, Array3<f32>>,
    }

    /// One clause's phonemes + the sample range it occupies in the audio returned by
    /// `Kokoro::synth_clauses` (contiguous, non-overlapping, covering the full output).
    /// Used for downstream word-timing: callers allocate word windows within a clause
    /// proportional to phoneme count.
    pub struct ClauseAudio {
        pub phonemes: String,
        pub range: std::ops::Range<usize>,
    }

    impl Kokoro {
        /// Load `kokoro-v1.0.onnx` + `voices.bin` (an npz of `[510,1,256]` styles).
        pub fn load(model_path: &str, voices_path: &str) -> Result<Self, String> {
            let session = ort::session::Session::builder()
                .and_then(|mut b| b.commit_from_file(model_path))
                .map_err(|e| format!("load model: {e}"))?;
            let f = File::open(voices_path).map_err(|e| format!("open voices: {e}"))?;
            let mut npz = NpzReader::new(BufReader::new(f)).map_err(|e| format!("npz: {e}"))?;
            let names = npz.names().map_err(|e| format!("npz names: {e}"))?;
            let mut voices = HashMap::new();
            for name in names {
                let arr: Array3<f32> =
                    npz.by_name(&name).map_err(|e| format!("npz {name}: {e}"))?;
                voices.insert(name.trim_end_matches(".npy").to_string(), arr);
            }
            Ok(Self { session, voices })
        }

        /// Available voice ids (e.g. `af_heart`).
        pub fn voices(&self) -> impl Iterator<Item = &str> {
            self.voices.keys().map(|s| s.as_str())
        }

        /// Synthesize `text` with `voice` at `speed` → 24 kHz mono f32 samples.
        /// `&mut` because ort's `Session::run` needs it (wrap in a Mutex to share).
        pub fn synth(&mut self, text: &str, voice: &str, speed: f32) -> Result<Vec<f32>, String> {
            let (audio, _clauses) = self.synth_clauses(text, voice, speed)?;
            Ok(audio)
        }

        /// Like `synth`, but also returns per-clause boundaries: each batch's phoneme
        /// string and the sample range it occupies in the concatenated audio. Used for
        /// downstream word-timing (callers allocate word windows within a clause
        /// proportional to phoneme count).
        pub fn synth_clauses(
            &mut self,
            text: &str,
            voice: &str,
            speed: f32,
        ) -> Result<(Vec<f32>, Vec<ClauseAudio>), String> {
            let styles = self
                .voices
                .get(voice)
                .ok_or_else(|| format!("voice {voice} not found"))?;
            let phonemes = phonemize(text);
            let mut audio: Vec<f32> = Vec::new();
            let mut clauses: Vec<ClauseAudio> = Vec::new();
            for batch in split_phonemes(&phonemes) {
                let ids = tokenize(&batch);
                if ids.is_empty() {
                    continue;
                }
                let ids = &ids[..ids.len().min(MAX_PHONEME_LENGTH)];
                // style row for this token count, [1,256] → flat 256.
                let style: Vec<f32> = styles
                    .slice(s![ids.len(), .., ..])
                    .iter()
                    .copied()
                    .collect();
                // tokens padded with 0 at each end.
                let mut tokens = Vec::with_capacity(ids.len() + 2);
                tokens.push(0i64);
                tokens.extend_from_slice(ids);
                tokens.push(0i64);
                let n = tokens.len();
                let out = self
                    .session
                    .run(ort::inputs![
                        "tokens" => ort::value::Tensor::from_array(([1_usize, n], tokens))
                            .map_err(|e| e.to_string())?,
                        "style"  => ort::value::Tensor::from_array(([1_usize, 256], style))
                            .map_err(|e| e.to_string())?,
                        "speed"  => ort::value::Tensor::from_array(([1_usize], vec![speed]))
                            .map_err(|e| e.to_string())?,
                    ])
                    .map_err(|e| format!("infer: {e}"))?;
                let (_, data) = out["audio"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("extract: {e}"))?;
                let mut part = data.to_vec();
                trim_silence(&mut part);
                let start = audio.len();
                audio.append(&mut part);
                clauses.push(ClauseAudio {
                    phonemes: batch,
                    range: start..audio.len(),
                });
            }
            Ok((audio, clauses))
        }
    }

    /// Split phonemes into batches ≤ MAX, preferring punctuation boundaries
    /// (kokoro-onnx `_split_phonemes`). Short replies are a single batch.
    fn split_phonemes(phonemes: &str) -> Vec<String> {
        if phonemes.chars().count() <= MAX_PHONEME_LENGTH {
            return if phonemes.trim().is_empty() {
                vec![]
            } else {
                vec![phonemes.trim().to_string()]
            };
        }
        let mut batches = Vec::new();
        let mut cur = String::new();
        for part in phonemes.split_inclusive(['.', ',', '!', '?', ';']) {
            if cur.chars().count() + part.chars().count() >= MAX_PHONEME_LENGTH && !cur.is_empty() {
                batches.push(cur.trim().to_string());
                cur = String::new();
            }
            cur.push_str(part);
        }
        if !cur.trim().is_empty() {
            batches.push(cur.trim().to_string());
        }
        batches
    }

    /// Trim leading/trailing near-silence (a lightweight stand-in for kokoro's
    /// librosa trim — cosmetic, so clips concatenate cleanly).
    fn trim_silence(audio: &mut Vec<f32>) {
        const THRESH: f32 = 0.01;
        let start = audio.iter().position(|s| s.abs() > THRESH).unwrap_or(0);
        let end = audio
            .iter()
            .rposition(|s| s.abs() > THRESH)
            .map_or(0, |i| i + 1);
        if start < end {
            audio.drain(end..);
            audio.drain(..start);
        }
    }
}

/// 24 kHz mono f32 samples → a 16-bit PCM WAV file (what the device plays).
pub fn wav_bytes(samples: &[f32], rate: u32) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let mut w = Vec::with_capacity(44 + data_len);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // mono
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * 2).to_le_bytes()); // byte rate
    w.extend_from_slice(&2u16.to_le_bytes()); // block align
    w.extend_from_slice(&16u16.to_le_bytes()); // bits/sample
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data_len as u32).to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        w.extend_from_slice(&v.to_le_bytes());
    }
    w
}

#[cfg(all(test, feature = "espeak"))]
mod tests {
    use super::*;

    #[test]
    fn matches_kokoro_onnx_reference() {
        // Ground truth captured from the python `kokoro-onnx` tokenizer.
        let phon = phonemize("Hello, this is a test.");
        assert_eq!(
            phon, "həlˈoʊ, ðɪs ɪz ɐ tˈɛst.",
            "phonemes must match phonemizer"
        );
        assert_eq!(
            tokenize(&phon),
            vec![
                50, 83, 54, 156, 57, 135, 3, 16, 81, 102, 61, 16, 102, 68, 16, 70, 16, 62, 156, 86,
                61, 62, 4
            ],
            "tokens must match the reference"
        );
    }

    #[cfg(feature = "synth")]
    #[test]
    #[ignore = "needs real model assets (kokoro-v1.0.onnx + voices.bin); run manually with --ignored"]
    fn synth_clauses_covers_multi_sentence_input_contiguously() {
        let model = std::env::var("KOKORO_MODEL")
            .unwrap_or_else(|_| "/Users/ajmwagar/src/fpl/ohm/ohmOS/models/kokoro-v1.0.onnx".into());
        let voices = std::env::var("KOKORO_VOICES")
            .unwrap_or_else(|_| "/Users/ajmwagar/src/fpl/ohm/ohmOS/models/voices.bin".into());
        let mut k = Kokoro::load(&model, &voices).expect("load kokoro");
        // split_phonemes only batches once the phonemized text exceeds
        // MAX_PHONEME_LENGTH (510 chars), so the input needs to be long enough to
        // actually cross that boundary and produce more than one clause.
        let text = "Hello there, this is the first sentence in a long passage. \
            This is a second sentence, and it keeps going for a while. \
            Here comes a third sentence with even more words to pad it out. \
            The fourth sentence continues describing something at great length. \
            A fifth sentence adds still more text to push well past the limit. \
            A sixth sentence keeps adding even more words and syllables here. \
            A seventh sentence continues in the same vein, adding plenty more. \
            Finally, this eighth and last sentence should push the phonemized \
            output past five hundred and ten characters, forcing a clause split!";
        let (audio, clauses) = k
            .synth_clauses(text, "af_heart", 1.0)
            .expect("synth_clauses");

        assert!(
            clauses.len() > 1,
            "multi-sentence input should produce more than one clause, got {}",
            clauses.len()
        );
        assert_eq!(clauses[0].range.start, 0, "first range must start at 0");
        for w in clauses.windows(2) {
            assert_eq!(
                w[0].range.end, w[1].range.start,
                "ranges must be contiguous (no gaps/overlaps)"
            );
        }
        assert_eq!(
            clauses.last().unwrap().range.end,
            audio.len(),
            "last range must end at the full audio length"
        );
    }
}
