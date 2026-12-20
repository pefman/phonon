//! phonon-kernels — hand-written CUDA kernels and device memory FFI for phonon.
//!
//! Build rules (AGENTS.md): hot-path kernels are hand-written CUDA compiled by
//! `build.rs` with nvcc for sm_120; cuBLAS is a correctness reference only.
//! Machines without nvcc build host-only under `phonon_no_cuda`.

use std::ffi::c_void;

/// A `cudaError_t` code surfaced from a kernel launch or memory op (0 = success).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaError(pub i32);

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self.0 {
            0 => "cudaSuccess",
            1 => "cudaErrorInvalidValue",
            2 => "cudaErrorMemoryAllocation",
            -1 => "cudaUnavailable (built with phonon_no_cuda)",
            _ => "cudaError",
        };
        write!(f, "CUDA error {}: {name}", self.0)
    }
}

impl std::error::Error for CudaError {}

/// Returns true when compiled with nvcc / CUDA support (`phonon_has_cuda`).
pub const fn has_cuda() -> bool {
    cfg!(phonon_has_cuda)
}

/// Page-lock a host buffer in RAM via POSIX `mlock`.
pub fn page_lock(host: &[u8]) -> std::io::Result<()> {
    if host.is_empty() {
        return Ok(());
    }
    unsafe extern "C" {
        fn mlock(addr: *const c_void, len: usize) -> i32;
    }
    let rc = unsafe { mlock(host.as_ptr() as *const c_void, host.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Unlock a previously page-locked host buffer via POSIX `munlock`.
pub fn page_unlock(host: &[u8]) -> std::io::Result<()> {
    if host.is_empty() {
        return Ok(());
    }
    unsafe extern "C" {
        fn munlock(addr: *const c_void, len: usize) -> i32;
    }
    let rc = unsafe { munlock(host.as_ptr() as *const c_void, host.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// RAII handle to a CUDA device buffer allocated via `cudaMalloc`.
#[derive(Debug)]
pub struct DeviceBuf {
    ptr: *mut c_void,
    len_bytes: usize,
}

// Device pointers are safe to move/share across host threads (CUDA runtime API is thread-safe).
unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }
}

#[cfg(phonon_has_cuda)]
mod cuda {
    use super::*;

    unsafe extern "C" {
        fn phonon_hello_inplace(buf: *mut f32, n: i32) -> i32;
        fn phonon_cuda_malloc(out: *mut *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_free(ptr: *mut c_void) -> i32;
        fn phonon_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn phonon_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn phonon_cuda_sync() -> i32;
        fn phonon_gemm_f32_host(a: *const f32, b: *const f32, c: *mut f32, m: i32, n: i32, k: i32) -> i32;
        fn phonon_linear_bf16_w_dev(a_dev: *const f32, b_bf16_dev: *const c_void, c_dev: *mut f32, m: i32, n: i32, k: i32) -> i32;
        fn phonon_gemma_rmsnorm_host(x: *const f32, w: *const f32, out: *mut f32, rows: i32, dim: i32, eps: f32) -> i32;
        fn phonon_silu_mul_host(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
        fn phonon_w4a4_expert_host(
            act_codes: *const u8,
            act_scales: *const u8,
            w_codes: *const u8,
            w_codes_len: usize,
            w_scales_tiled: *const u8,
            w_scales_len: usize,
            out: *mut f32,
            n: i32,
            k16: i32,
            alpha: f32,
        ) -> i32;
    }

    fn check(code: i32) -> Result<(), CudaError> {
        if code == 0 { Ok(()) } else { Err(CudaError(code)) }
    }

    impl Drop for DeviceBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = phonon_cuda_free(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    pub fn alloc_bytes(bytes: usize) -> Result<DeviceBuf, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_malloc(&mut ptr, bytes) })?;
        Ok(DeviceBuf { ptr, len_bytes: bytes })
    }

    pub fn upload_bytes(host: &[u8]) -> Result<DeviceBuf, CudaError> {
        let mut buf = alloc_bytes(host.len())?;
        if !host.is_empty() {
            check(unsafe {
                phonon_cuda_memcpy_h2d(buf.as_mut_ptr(), host.as_ptr() as *const c_void, host.len())
            })?;
        }
        Ok(buf)
    }

    pub fn upload_f32(host: &[f32]) -> Result<DeviceBuf, CudaError> {
        let bytes = unsafe {
            std::slice::from_raw_parts(host.as_ptr() as *const u8, std::mem::size_of_val(host))
        };
        upload_bytes(bytes)
    }

    pub fn download_bytes(dev: &DeviceBuf, out: &mut [u8]) -> Result<(), CudaError> {
        if out.len() != dev.len_bytes {
            return Err(CudaError(1));
        }
        if !out.is_empty() {
            check(unsafe {
                phonon_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, dev.as_ptr(), out.len())
            })?;
        }
        Ok(())
    }

    pub fn download_f32(dev: &DeviceBuf, out: &mut [f32]) -> Result<(), CudaError> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, std::mem::size_of_val(out))
        };
        download_bytes(dev, bytes)
    }

    pub fn sync() -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_sync() })
    }

    pub fn hello_inplace(buf: &mut [f32]) -> Result<(), CudaError> {
        let n = i32::try_from(buf.len()).map_err(|_| CudaError(1))?;
        check(unsafe { phonon_hello_inplace(buf.as_mut_ptr(), n) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_host(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) -> Result<(), CudaError> {
        if a.len() < m * k || b.len() < n * k || c.len() < m * n {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_gemm_f32_host(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m as i32, n as i32, k as i32)
        })
    }

    pub fn linear_bf16_w_dev(a_dev: &DeviceBuf, b_bf16_dev: &DeviceBuf, c_dev: &mut DeviceBuf, m: usize, n: usize, k: usize) -> Result<(), CudaError> {
        if a_dev.len_bytes() < m * k * 4 || b_bf16_dev.len_bytes() < n * k * 2 || c_dev.len_bytes() < m * n * 4 {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_linear_bf16_w_dev(
                a_dev.as_ptr() as *const f32,
                b_bf16_dev.as_ptr(),
                c_dev.as_mut_ptr() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
            )
        })
    }

    pub fn gemma_rmsnorm_host(x: &[f32], w: &[f32], out: &mut [f32], rows: usize, dim: usize, eps: f32) -> Result<(), CudaError> {
        if x.len() < rows * dim || w.len() < dim || out.len() < rows * dim {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_gemma_rmsnorm_host(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32, eps)
        })
    }

    pub fn silu_mul_host(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), CudaError> {
        let n = gate.len();
        if up.len() != n || out.len() != n {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_silu_mul_host(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n as i32)
        })
    }

    pub fn w4a4_expert_host(
        act_codes: &[u8],
        act_scales: &[u8],
        w_codes: &[u8],
        w_scales_tiled: &[u8],
        out: &mut [f32],
        n: usize,
        k16: usize,
        alpha: f32,
    ) -> Result<(), CudaError> {
        if act_codes.len() < k16 * 8 || act_scales.len() < k16 || out.len() < n {
            return Err(CudaError(1));
        }
        let n_i = i32::try_from(n).map_err(|_| CudaError(1))?;
        let k16_i = i32::try_from(k16).map_err(|_| CudaError(1))?;
        check(unsafe {
            phonon_w4a4_expert_host(
                act_codes.as_ptr(),
                act_scales.as_ptr(),
                w_codes.as_ptr(),
                w_codes.len(),
                w_scales_tiled.as_ptr(),
                w_scales_tiled.len(),
                out.as_mut_ptr(),
                n_i,
                k16_i,
                alpha,
            )
        })
    }
}

#[cfg(phonon_no_cuda)]
mod cuda {
    use super::*;

    impl Drop for DeviceBuf {
        fn drop(&mut self) {}
    }

    pub fn alloc_bytes(_bytes: usize) -> Result<DeviceBuf, CudaError> {
        Err(CudaError(-1))
    }

    pub fn upload_bytes(_host: &[u8]) -> Result<DeviceBuf, CudaError> {
        Err(CudaError(-1))
    }

    pub fn upload_f32(_host: &[f32]) -> Result<DeviceBuf, CudaError> {
        Err(CudaError(-1))
    }

    pub fn download_bytes(_dev: &DeviceBuf, _out: &mut [u8]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn download_f32(_dev: &DeviceBuf, _out: &mut [f32]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn sync() -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn hello_inplace(_buf: &mut [f32]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_host(_a: &[f32], _b: &[f32], _c: &mut [f32], _m: usize, _n: usize, _k: usize) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn linear_bf16_w_dev(_a_dev: &DeviceBuf, _b_bf16_dev: &DeviceBuf, _c_dev: &mut DeviceBuf, _m: usize, _n: usize, _k: usize) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn gemma_rmsnorm_host(_x: &[f32], _w: &[f32], _out: &mut [f32], _rows: usize, _dim: usize, _eps: f32) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn silu_mul_host(_gate: &[f32], _up: &[f32], _out: &mut [f32]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn w4a4_expert_host(
        _act_codes: &[u8],
        _act_scales: &[u8],
        _w_codes: &[u8],
        _w_scales_tiled: &[u8],
        _out: &mut [f32],
        _n: usize,
        _k16: usize,
        _alpha: f32,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
}

pub use cuda::{
    alloc_bytes, download_bytes, download_f32, hello_inplace, sync, upload_bytes, upload_f32,
    gemm_f32_host, gemma_rmsnorm_host, linear_bf16_w_dev, silu_mul_host, w4a4_expert_host,
};

#[cfg(all(test, phonon_has_cuda))]
mod tests {
    use super::*;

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

    #[test]
    fn memory_ffi_roundtrip() {
        assert!(has_cuda());
        let src: Vec<f32> = (0..4096).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let dev = upload_f32(&src).expect("upload_f32");
        let mut dst = vec![0.0f32; src.len()];
        download_f32(&dev, &mut dst).expect("download_f32");
        assert_eq!(src, dst);
        sync().expect("cuda sync");

        let host = vec![0x42u8; 64 * 1024];
        page_lock(&host).expect("page_lock");
        page_unlock(&host).expect("page_unlock");
    }
}
