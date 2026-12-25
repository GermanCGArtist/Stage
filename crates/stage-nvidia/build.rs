use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../stage-render/src/wgsl_to_cpp.rs"]
mod wgsl_to_cpp;

const SKY_WGSL: &str = "../stage-render/src/sky.wgsl";

fn main() {
    println!("cargo:rerun-if-changed={SKY_WGSL}");
    println!("cargo:rerun-if-changed=../stage-render/src/wgsl_to_cpp.rs");
    println!("cargo:rerun-if-changed=native/nvidia_bridge.h");
    println!("cargo:rerun-if-changed=native/nvidia_bridge.cpp");
    println!("cargo:rerun-if-changed=native/ray_lighting.cu");
    println!("cargo:rerun-if-changed=native/colorspace.cu");
    println!("cargo:rerun-if-changed=native/path_tracer.h");
    println!("cargo:rerun-if-changed=native/path_tracer.cu");
    println!("cargo:rerun-if-changed=../stage-render/native/pt");
    println!("cargo:rerun-if-changed=native/path_tracer_post.cu");
    println!("cargo:rerun-if-changed=native/path_tracer_bridge.cpp");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=OPTIX_ROOT");

    if env::var_os("CARGO_FEATURE_OPTIX_CUDA").is_none() {
        return;
    }

    let cuda_path = env::var("CUDA_PATH")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.exists())
        .or_else(find_default_cuda)
        .unwrap_or_else(|| {
            panic!(
                "Feature `optix-cuda` requires NVIDIA CUDA Toolkit (`CUDA_PATH` or `nvcc`). \
                 Install CUDA Toolkit 12.x/13.x (e.g. `winget install Nvidia.CUDA`) and retry."
            )
        });

    let optix_root = env::var("OPTIX_ROOT")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.exists())
        .or_else(find_default_optix)
        .unwrap_or_else(|| {
            panic!(
                "Feature `optix-cuda` requires NVIDIA OptiX SDK (`OPTIX_ROOT`). \
                 Download OptiX SDK 8.x/9.x from developer.nvidia.com, set `OPTIX_ROOT`, and retry."
            )
        });

    let nvcc = cuda_path
        .join("bin")
        .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
    assert!(nvcc.exists(), "nvcc not found at {}", nvcc.display());

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let cuda_include = cuda_path.join("include");
    let optix_include = optix_root.join("include");

    let cc_tool = cc::Build::new().get_compiler();
    let cc_path = cc_tool.path();
    let mut nvcc_common: Vec<String> = Vec::new();
    if cfg!(windows) {
        nvcc_common.push(format!("-ccbin={}", cc_path.display()));
        nvcc_common.push("-allow-unsupported-compiler".into());
    }

    // 1. Compile ray_lighting.cu -> PTX for OptiX runtime module creation.
    let ptx_path = out_dir.join("ray_lighting.ptx");
    let mut ptx_args = nvcc_common.clone();
    ptx_args.extend([
        "-ptx".into(),
        "-O3".into(),
        "--use_fast_math".into(),
        "-std=c++17".into(),
        format!("-I{}", cuda_include.display()),
        format!("-I{}", optix_include.display()),
        "native/ray_lighting.cu".into(),
        "-o".into(),
        ptx_path.to_string_lossy().into_owned(),
    ]);
    run_nvcc(&nvcc, &ptx_args);
    println!("cargo:rustc-env=STAGE_OPTIX_PTX={}", ptx_path.display());

    let sky = std::fs::read_to_string(SKY_WGSL).expect("the sky shader");
    std::fs::write(
        out_dir.join("sky_generated.h"),
        wgsl_to_cpp::wgsl_to_cpp(&sky),
    )
    .expect("write the translated sky");

    // 1b. Compile path_tracer.cu -> PTX for OptiX 9.1 full path tracer.
    let pt_ptx_path = out_dir.join("path_tracer.ptx");
    let mut pt_ptx_args = nvcc_common.clone();
    pt_ptx_args.extend([
        "-ptx".into(),
        "-O3".into(),
        "--use_fast_math".into(),
        "-std=c++17".into(),
        "-Inative".into(),
        "-I../stage-render/native".into(),
        format!("-I{}", out_dir.display()),
        format!("-I{}", cuda_include.display()),
        format!("-I{}", optix_include.display()),
        "native/path_tracer.cu".into(),
        "-o".into(),
        pt_ptx_path.to_string_lossy().into_owned(),
    ]);
    run_nvcc(&nvcc, &pt_ptx_args);
    println!(
        "cargo:rustc-env=STAGE_OPTIX_PT_PTX={}",
        pt_ptx_path.display()
    );

    // 2. Compile colorspace.cu -> object file linked into the bridge (sm_86 SASS + compute_75 PTX fallback).
    let cs_obj = out_dir.join(if cfg!(windows) {
        "colorspace.obj"
    } else {
        "colorspace.o"
    });
    let mut cs_args = nvcc_common.clone();
    cs_args.extend([
        "-c".into(),
        "-O3".into(),
        "-std=c++17".into(),
        "--extended-lambda".into(),
        "-gencode=arch=compute_75,code=compute_75".into(), // Turing+ PTX fallback
        "-gencode=arch=compute_86,code=sm_86".into(),      // RTX 3060 (Ampere) native SASS
        format!("-I{}", cuda_include.display()),
        "native/colorspace.cu".into(),
        "-o".into(),
        cs_obj.to_string_lossy().into_owned(),
    ]);
    run_nvcc(&nvcc, &cs_args);

    // 2b. Compile path_tracer_post.cu -> object file for GPU float4->half4 conversion.
    let pt_post_obj = out_dir.join(if cfg!(windows) {
        "path_tracer_post.obj"
    } else {
        "path_tracer_post.o"
    });
    let mut pt_post_args = nvcc_common;
    pt_post_args.extend([
        "-c".into(),
        "-O3".into(),
        "-std=c++17".into(),
        "-gencode=arch=compute_75,code=compute_75".into(), // Turing+ PTX fallback
        "-gencode=arch=compute_86,code=sm_86".into(),      // RTX 3060 (Ampere) native SASS
        format!("-I{}", cuda_include.display()),
        "native/path_tracer_post.cu".into(),
        "-o".into(),
        pt_post_obj.to_string_lossy().into_owned(),
    ]);
    run_nvcc(&nvcc, &pt_post_args);

    // 3. Compile nvidia_bridge.cpp + path_tracer_bridge.cpp with MSVC/host compiler.
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .file("native/nvidia_bridge.cpp")
        .file("native/path_tracer_bridge.cpp")
        .object(&cs_obj)
        .object(&pt_post_obj)
        .include(&cuda_include)
        .include(&optix_include)
        .include("native")
        .include("../stage-render/native");
    if cfg!(windows) {
        build
            .define("NOMINMAX", None)
            .define("WIN32_LEAN_AND_MEAN", None);
    }
    build.compile("stage_nvidia_bridge");

    let cuda_lib = cuda_path.join(if cfg!(windows) { "lib/x64" } else { "lib64" });
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=cuda");
    if cfg!(windows) {
        let is_msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
        if is_msvc {
            println!("cargo:rustc-link-lib=delayimp");
            println!("cargo:rustc-link-arg=/DELAYLOAD:nvcuda.dll");
        }
        println!("cargo:rustc-link-lib=advapi32");
        println!("cargo:rustc-link-lib=d3d12");
        println!("cargo:rustc-link-lib=dxgi");
    }
}

fn run_nvcc(nvcc: &Path, args: &[String]) {
    let status = Command::new(nvcc)
        .args(args)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", nvcc.display()));
    assert!(status.success(), "nvcc failed with status {status}");
}

fn find_default_cuda() -> Option<PathBuf> {
    let root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    let mut versions: Vec<_> = std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("bin").join("nvcc.exe").exists())
        .collect();
    versions.sort();
    versions.pop()
}

fn find_default_optix() -> Option<PathBuf> {
    let root = Path::new(r"C:\ProgramData\NVIDIA Corporation");
    let mut versions: Vec<_> = std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("OptiX SDK"))
                && p.join("include").join("optix.h").exists()
        })
        .collect();
    versions.sort();
    versions.pop()
}
