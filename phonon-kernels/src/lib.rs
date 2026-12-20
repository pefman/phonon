//! phonon-kernels — hand-written CUDA kernels for the phonon engine.
//!
//! Phase 0: the sm_120 hello gate (PLAN.md §7). Build rules (AGENTS.md):
//! hot-path kernels are hand-written CUDA compiled by `build.rs` with nvcc;
//! cuBLAS is a correctness reference only, never the hot path.
//!
//! Machines without nvcc (CI runners) build the crate host-only under
//! `phonon_no_cuda`; the kernel gate runs locally on the Linux dev machine.

#[cfg(phonon_has_cuda)]
mod cuda {
    /// A `cudaError_t` code surfaced from a kernel launch (0 = success).
    #[derive(Debug, PartialEq)]
    pub struct CudaError(pub i32);

    impl std::fmt::Display for CudaError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let name = match self.0 {
                0 => "cudaSuccess",
                1 => "cudaErrorInvalidValue",
                2 => "cudaErrorMemoryAllocation",
                _ => "cudaError (unknown code)",
            };
            write!(f, "CUDA error {}: {name}", self.0)
        }
    }

    impl std::error::Error for CudaError {}

    unsafe extern "C" {
        fn phonon_hello_inplace(buf: *mut f32, n: i32) -> i32;
    }

    /// Launch the phase-0 hello kernel: every element of `buf` is mapped
    /// `x -> 2x + 1` on the device, then copied back in place.
    ///
    /// An empty buffer is rejected (`cudaErrorInvalidValue`), matching the
    /// kernel-side contract for `n <= 0`.
    pub fn hello_inplace(buf: &mut [f32]) -> Result<(), CudaError> {
        let n = i32::try_from(buf.len()).map_err(|_| CudaError(1))?;
        let status = unsafe { phonon_hello_inplace(buf.as_mut_ptr(), n) };
        match status {
            0 => Ok(()),
            code => Err(CudaError(code)),
        }
    }
}

#[cfg(phonon_has_cuda)]
pub use cuda::{CudaError, hello_inplace};

#[cfg(all(test, phonon_has_cuda))]
mod tests {
    use super::*;

    /// The phase-0 exit gate: the hello sm_120 kernel launches on this box's
    /// RTX 5080 and computes correctly (PLAN.md §7).
    #[test]
    fn hello_kernel_launches_on_sm_120_and_maps_2x_plus_1() {
        const N: usize = 4096;
        let mut buf: Vec<f32> = (0..N).map(|i| i as f32).collect();
        hello_inplace(&mut buf).expect("hello kernel launch failed");
        for (i, got) in buf.iter().enumerate() {
            let want = 2.0 * i as f32 + 1.0;
            assert_eq!(*got, want, "element {i}: got {got}, want {want}");
        }
    }

    #[test]
    fn hello_inplace_rejects_an_empty_buffer() {
        let mut buf: Vec<f32> = Vec::new();
        let err = hello_inplace(&mut buf).expect_err("empty buffer must be rejected");
        assert_eq!(err, CudaError(1), "expected cudaErrorInvalidValue, got {err}");
    }
}
