//! Build script: compile all CUDA kernels in `SRCS` with nvcc for sm_120 / sm_120a
//! (RTX 5080, compute capability 12.0) and archive them into `libphonon_kernels.a`.
//!
//! No nvcc -> host-only build under `phonon_no_cuda` (CI runners).

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

const SRCS: &[(&str, bool)] = &[
    ("src/hello.cu", false),
    ("src/mem.cu", false),
    ("src/dense.cu", false),
    ("src/dense_v2.cu", false),
    ("src/w4a4.cu", false),
    ("src/nvfp4_moe.cu", true), // requires sm_120a for block-scaled NVFP4 MMA
    ("src/gdn.cu", false),
    ("src/qsa.cu", false),
    ("src/ple.cu", false),
    ("src/dflash2.cu", false),
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/pdl.cuh");
    for (src, _) in SRCS {
        println!("cargo::rerun-if-changed={src}");
    }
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
            "cargo:warning=phonon-kernels: nvcc not found — building host-only (no CUDA kernels)."
        );
        println!("cargo:rustc-cfg=phonon_no_cuda");
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let mut objs = Vec::with_capacity(SRCS.len());

    for &(src_str, needs_120a) in SRCS {
        let src = Path::new(src_str);
        if !src.is_file() {
            panic!("phonon-kernels: {src_str} not found");
        }
        let stem = src.file_stem().expect("cu stem").to_string_lossy();
        let obj = out_dir.join(format!("{stem}.o"));
        let mut cmd = Command::new(&nvcc);
        if needs_120a {
            cmd.args(["-gencode", "arch=compute_120a,code=sm_120a"]);
        } else {
            cmd.args([
                "-gencode",
                "arch=compute_120,code=sm_120",
                "-gencode",
                "arch=compute_120,code=compute_120",
            ]);
        }
        let status = cmd
            .args(["-O3", "-std=c++17", "-c", src_str, "-o"])
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {nvcc:?}: {e}"));
        if !status.success() {
            panic!("nvcc failed to compile {src_str}");
        }
        objs.push(obj);
    }

    let archive = out_dir.join("libphonon_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive);
    for obj in &objs {
        ar.arg(obj);
    }
    let status = ar.status().expect("failed to run ar");
    if !status.success() {
        panic!("ar failed to archive {:?}", objs);
    }

    let lib_dir = toolkit_lib_dir(&nvcc);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=phonon_kernels");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-cfg=phonon_has_cuda");
}

fn resolve_nvcc(nvcc: &Path) -> Option<PathBuf> {
    if nvcc.is_absolute() || nvcc.components().count() > 1 {
        return nvcc.is_file().then_some(nvcc.to_path_buf());
    }
    let path = env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(nvcc))
        .find(|candidate| candidate.is_file())
}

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
        .and_then(|p| p.parent().and_then(Path::parent).map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("/opt/cuda"));
    for name in ["lib64", "lib"] {
        let candidate = root.join(name);
        if candidate.is_dir() {
            return candidate;
        }
    }
    root.join("lib64")
}
