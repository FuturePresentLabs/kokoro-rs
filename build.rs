// Link libespeak-ng only when the `espeak` feature is on, so the light gate (which
// builds the pure tokenizer) needs no native lib.
fn main() {
    if std::env::var("CARGO_FEATURE_ESPEAK").is_err() {
        return;
    }
    // Cover Homebrew (macOS dev) + the usual Linux locations.
    for p in [
        "/opt/homebrew/lib",
        "/usr/local/lib",
        "/usr/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
    ] {
        println!("cargo:rustc-link-search=native={p}");
    }
    println!("cargo:rustc-link-lib=dylib=espeak-ng");
}
