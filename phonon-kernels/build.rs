//! Build script: compile the CUDA kernels with nvcc for sm_120 (the RTX
//! 5080's compute capability 12.0) and archive them into a static lib that
//! rustc links.
//!
//! No nvcc → the crate builds host-only under `phonon_no_cuda`: CI runners
//! have no GPU, and the kernel gate is local-only on the Linux dev machine
//! (PLAN.md §5, §7). Set `NVCC` to override the compiler path and
//! `CUDA_HOME` to point at the toolkit root.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

const SRC: &str = "src/hello.cu";

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={SRC}");
    println!("cargo::rustc-check-cfg=cfg(phonon_has_cuda)");
    println!("cargo::rustc-check-cfg=cfg(phonon_no_cuda)");

    let nvcc_env = env::var_os("NVCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("nvcc"));
    let Some(nvcc) = resolve_nvcc(&nvcc_env).filter(|p| {
        Command::new(p)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }) else {
        println!(
            "cargo:warning=phonon-kernels: nvcc not found — building host-only (no CUDA kernels). The sm_120 kernel gate runs on the Linux dev machine (PLAN.md §5)."
        );
        println!("cargo:rustc-cfg=phonon_no_cuda");
        return;
    };

    let src = Path::new(SRC);
    if !src.is_file() {
        panic!(
            "phonon-kernels: {SRC} not found — the phase-0 hello kernel is this crate's first production artifact"
        );
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("hello.o");
    let archive = out_dir.join("libphonon_hello.a");

    // sm_120 = compute capability 12.0 (RTX 5080). PTX for compute_120 is
    // embedded too, so a future 12.x device can JIT it.
    let status = Command::new(&nvcc)
        .args([
            "-gencode",
            "arch=compute_120,code=sm_120",
            "-gencode",
            "arch=compute_120,code=compute_120",
            "-O2",
            "-std=c++17",
            "-c",
            SRC,
            "-o",
        ])
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {nvcc:?}: {e}"));
    if !status.success() {
        panic!("nvcc failed to compile {SRC}");
    }

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&archive)
        .arg(&obj)
        .status()
        .expect("failed to run `ar`");
    if !status.success() {
        panic!("`ar` failed to archive {:?}", obj);
    }

    let lib_dir = toolkit_lib_dir(&nvcc);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=phonon_hello");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    // The `<<<>>>` launch stubs nvcc generates are C++ and reference
    // __cxa_guard_abort / __gxx_personality_v0; rustc does not link the C++
    // runtime on its own, so pull in libstdc++ explicitly.
    println!("cargo:rustc-link-lib=dylib=stdc++");
    // Belt-and-braces: test binaries find libcudart even where ldconfig has
    // not been told about the toolkit.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-cfg=phonon_has_cuda");
}

/// Resolve the nvcc path: absolute or prefixed paths are used as-is, bare
/// names are searched on `PATH` (readlink does not search PATH).
fn resolve_nvcc(nvcc: &Path) -> Option<PathBuf> {
    if nvcc.is_absolute() || nvcc.components().count() > 1 {
        return nvcc.is_file().then_some(nvcc.to_path_buf());
    }
    let path = env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(nvcc))
        .find(|candidate| candidate.is_file())
}

/// Locate the toolkit's runtime library dir: `$CUDA_HOME`, else
/// `<root>/lib64` where `<root>/bin/nvcc` is the (resolved) compiler path.
fn toolkit_lib_dir(nvcc: &Path) -> PathBuf {
    if let Some(home) = env::var_os("CUDA_HOME") {
        let home = PathBuf::from(home);
        for name in ["lib64", "lib"] {
            let candidate = home.join(name);
            if candidate.is_dir() {
                return candidate;
            }
        }
    }
    let root = Command::new("readlink")
        .arg("-f")
        .arg(nvcc)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(PathBuf::from)
        .and_then(|p| {
            p.parent()
                .and_then(Path::parent)
                .map(Path::to_path_buf)
        })
        .or_else(|| {
            nvcc.parent()
                .and_then(Path::parent)
                .map(Path::to_path_buf)
        })
        .unwrap_or_default();
    for name in ["lib64", "lib"] {
        let candidate = root.join(name);
        if candidate.is_dir() {
            return candidate;
        }
    }
    root.join("lib64")
}
