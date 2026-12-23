fn main() {
    println!("cargo::rerun-if-env-changed=STAGE_BUNDLED_FFMPEG");
    println!("cargo::rustc-check-cfg=cfg(stage_bundled_ffmpeg)");
    if let Some(path) = std::env::var_os("STAGE_BUNDLED_FFMPEG") {
        let binary = std::fs::canonicalize(path).expect("find the FFmpeg binary to bundle");
        println!("cargo::rerun-if-changed={}", binary.display());
        println!("cargo::rustc-env=STAGE_BUNDLED_FFMPEG={}", binary.display());
        println!("cargo::rustc-cfg=stage_bundled_ffmpeg");
    }
}
