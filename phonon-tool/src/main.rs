//! `ph`: CUDA-free compatibility binary for `phonon convert|inspect|verify|card`
//! (the name is removed in v2.0.0).

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    eprintln!(
        "hint: `ph <command>` is now `phonon <command>`; the old name will be removed in v2.0.0"
    );
    phonon_tool::main_with(&args)
}
