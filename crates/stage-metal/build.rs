use std::env;
use std::path::PathBuf;
use std::process::Command;

#[path = "../stage-render/src/wgsl_to_cpp.rs"]
mod wgsl_to_cpp;

const SKY_WGSL: &str = "../stage-render/src/sky.wgsl";

fn main() {
    println!("cargo:rerun-if-changed={SKY_WGSL}");
    println!("cargo:rerun-if-changed=../stage-render/src/wgsl_to_cpp.rs");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=native/metal_pt.h");
    println!("cargo:rerun-if-changed=native/metal_pt_bridge.h");
    println!("cargo:rerun-if-changed=native/metal_pt_bridge.mm");
    println!("cargo:rerun-if-changed=native/path_tracer.metal");
    println!("cargo:rerun-if-changed=native/path_tracer_post.metal");
    println!("cargo:rerun-if-changed=../stage-render/native/pt");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let metal_pt = env::var("CARGO_FEATURE_METAL_PT").is_ok();
    if target_os != "macos" || !metal_pt {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let sky = std::fs::read_to_string(SKY_WGSL).expect("the sky shader");
    std::fs::write(
        out_dir.join("sky_generated.h"),
        wgsl_to_cpp::wgsl_to_cpp(&sky),
    )
    .expect("write the translated sky");
    let shaders = ["native/path_tracer.metal", "native/path_tracer_post.metal"];
    let mut airs = Vec::with_capacity(shaders.len());

    for shader in shaders {
        let stem = PathBuf::from(shader)
            .file_stem()
            .expect("shader stem")
            .to_string_lossy()
            .into_owned();
        let air = out_dir.join(format!("{stem}.air"));
        let status = Command::new("xcrun")
            .args([
                "metal",
                "-c",
                "-O2",
                "-std=metal3.1",
                "-I",
                "native",
                "-I",
                "../stage-render/native",
                "-I",
            ])
            .arg(&out_dir)
            .args([shader, "-o"])
            .arg(&air)
            .status()
            .expect("failed to invoke `xcrun metal` (is the Xcode Metal Toolchain installed?)");
        assert!(
            status.success(),
            "`xcrun metal` failed while compiling {shader}"
        );
        airs.push(air);
    }

    let metallib = out_dir.join("stage_metal_pt.metallib");
    let mut link = Command::new("xcrun");
    link.arg("metallib");
    for air in &airs {
        link.arg(air);
    }
    link.arg("-o").arg(&metallib);
    let status = link
        .status()
        .expect("failed to invoke `xcrun metallib` (is the Xcode Metal Toolchain installed?)");
    assert!(status.success(), "`xcrun metallib` failed");

    println!(
        "cargo:rustc-env=STAGE_METAL_PT_METALLIB={}",
        metallib.display()
    );

    cc::Build::new()
        .cpp(true)
        .file("native/metal_pt_bridge.mm")
        .include("native")
        .include("../stage-render/native")
        .flag("-std=c++17")
        .flag("-fobjc-arc")
        .flag("-O2")
        .flag("-Wno-deprecated-declarations")
        .compile("stage_metal_pt_bridge");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalFX");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=CoreGraphics");
}
