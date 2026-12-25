use std::env;
use std::path::{Path, PathBuf};

#[path = "../stage-render/src/wgsl_to_cpp.rs"]
mod wgsl_to_cpp;

const SKY_WGSL: &str = "../stage-render/src/sky.wgsl";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={SKY_WGSL}");
    println!("cargo:rerun-if-changed=../stage-render/src/wgsl_to_cpp.rs");
    println!("cargo:rerun-if-changed=../stage-render/native/pt");
    println!("cargo:rerun-if-changed=native/cpu_pt.cpp");
    println!("cargo:rerun-if-env-changed=EMBREE_ROOT");
    if env::var_os("CARGO_FEATURE_EMBREE_CPU").is_none() {
        return;
    }

    let root = PathBuf::from(env::var_os("EMBREE_ROOT").expect(
        "Feature `embree-cpu` requires Embree 4. Unpack a release from \
         https://github.com/RenderKit/embree/releases and set `EMBREE_ROOT` to that folder.",
    ));
    let include = root.join("include");
    assert!(
        include.join("embree4/rtcore.h").exists(),
        "no Embree 4 headers in {}",
        include.display()
    );

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let sky = std::fs::read_to_string(SKY_WGSL).expect("the sky shader");
    std::fs::write(
        out_dir.join("sky_generated.h"),
        wgsl_to_cpp::wgsl_to_cpp(&sky),
    )
    .expect("write the translated sky");

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("native/cpu_pt.cpp")
        .include("../stage-render/native")
        .include(&out_dir)
        .include(&include)
        // Tests with this backend would take minutes in an unoptimized build.
        .opt_level(3)
        .flag_if_supported("/EHsc")
        .compile("stage_cpu_pt");

    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=embree4");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        copy_dlls(&root.join("bin"), &out_dir);
    }
}

/// Windows looks for DLLs next to the program, `cargo run` and `cargo test` also in `OUT_DIR`.
fn copy_dlls(bin: &Path, out_dir: &Path) {
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    let profile = env::var("PROFILE").expect("PROFILE");
    let programs = out_dir.ancestors().find(|dir| dir.ends_with(&profile));
    for name in ["embree4.dll", "tbb12.dll"] {
        for dir in std::iter::once(out_dir).chain(programs) {
            let to = dir.join(name);
            // A running Stage keeps its copy open.
            if let Err(err) = std::fs::copy(bin.join(name), &to) {
                assert!(to.exists(), "copy {name} to {}: {err}", dir.display());
            }
        }
    }
}
