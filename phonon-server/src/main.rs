//! `phonon-server`: compatibility binary for `phonon serve` (removed in v2.0.0).

use std::process::ExitCode;

fn main() -> ExitCode {
    eprintln!(
        "hint: `phonon-server` is now `phonon serve`; the old name will be removed in v2.0.0"
    );
    phonon_server::cli::cli_main(std::env::args().skip(1).collect(), "phonon-server")
}
