//! phonon-kernels — hand-written CUDA kernels and device memory FFI for phonon.
//!
//! Build rules (AGENTS.md): hot-path kernels are hand-written CUDA compiled by
//! `build.rs` with nvcc for sm_120 / sm_120a; cuBLAS is a correctness reference only.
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

/// RAII handle to page-locked host memory allocated via `cudaMallocHost`.
#[derive(Debug)]
pub struct PinnedBuf {
    ptr: *mut u8,
    len_bytes: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len_bytes == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len_bytes) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len_bytes == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len_bytes) }
        }
    }
}

/// RAII handle to a non-blocking `cudaStream_t`.
#[derive(Debug)]
pub struct CudaStream {
    raw: *mut c_void,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

/// RAII handle to a `cudaEvent_t` (timing disabled).
#[derive(Debug)]
pub struct CudaEvent {
    raw: *mut c_void,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

#[cfg(phonon_has_cuda)]
mod cuda {
    use super::*;

    unsafe extern "C" {
        fn phonon_hello_inplace(buf: *mut f32, n: i32) -> i32;
        fn phonon_cuda_malloc(out: *mut *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_free(ptr: *mut c_void) -> i32;
        fn phonon_cuda_malloc_host(out: *mut *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_free_host(ptr: *mut c_void) -> i32;
        fn phonon_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn phonon_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn phonon_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
        fn phonon_cuda_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
        fn phonon_cuda_memset_async(dst: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
        fn phonon_cuda_sync() -> i32;
        fn phonon_cuda_stream_create(out: *mut *mut c_void) -> i32;
        fn phonon_cuda_stream_destroy(stream: *mut c_void) -> i32;
        fn phonon_cuda_stream_sync(stream: *mut c_void) -> i32;
        fn phonon_cuda_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;
        fn phonon_cuda_event_create(out: *mut *mut c_void) -> i32;
        fn phonon_cuda_event_destroy(event: *mut c_void) -> i32;
        fn phonon_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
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

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = phonon_cuda_free_host(self.ptr as *mut c_void);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = phonon_cuda_stream_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = phonon_cuda_event_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    pub fn alloc_bytes(bytes: usize) -> Result<DeviceBuf, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_malloc(&mut ptr, bytes) })?;
        Ok(DeviceBuf { ptr, len_bytes: bytes })
    }

    pub fn alloc_pinned_bytes(bytes: usize) -> Result<PinnedBuf, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_malloc_host(&mut ptr, bytes) })?;
        Ok(PinnedBuf {
            ptr: ptr as *mut u8,
            len_bytes: bytes,
        })
    }

    pub fn create_stream() -> Result<CudaStream, CudaError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_stream_create(&mut raw) })?;
        Ok(CudaStream { raw })
    }

    pub fn stream_sync(stream: &CudaStream) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_stream_sync(stream.raw()) })
    }

    pub fn stream_wait_event(stream: &CudaStream, event: &CudaEvent) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_stream_wait_event(stream.raw(), event.raw()) })
    }

    pub fn create_event() -> Result<CudaEvent, CudaError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_event_create(&mut raw) })?;
        Ok(CudaEvent { raw })
    }

    pub fn event_record(event: &CudaEvent, stream: &CudaStream) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_event_record(event.raw(), stream.raw()) })
    }

    pub fn copy_h2d_async(
        dst: &mut DeviceBuf,
        dst_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if dst_offset + src.len() > dst.len_bytes() {
            return Err(CudaError(1));
        }
        if src.is_empty() {
            return Ok(());
        }
        let dst_ptr = unsafe { (dst.as_mut_ptr() as *mut u8).add(dst_offset) as *mut c_void };
        check(unsafe {
            phonon_cuda_memcpy_h2d_async(dst_ptr, src.as_ptr() as *const c_void, src.len(), stream.raw())
        })
    }

    pub fn copy_d2h_async(
        src: &DeviceBuf,
        src_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if src_offset + dst.len() > src.len_bytes() {
            return Err(CudaError(1));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let src_ptr = unsafe { (src.as_ptr() as *const u8).add(src_offset) as *const c_void };
        check(unsafe {
            phonon_cuda_memcpy_d2h_async(dst.as_mut_ptr() as *mut c_void, src_ptr, dst.len(), stream.raw())
        })
    }

    pub fn memset_zero_async(
        dst: &mut DeviceBuf,
        dst_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if dst_offset + bytes > dst.len_bytes() {
            return Err(CudaError(1));
        }
        if bytes == 0 {
            return Ok(());
        }
        let dst_ptr = unsafe { (dst.as_mut_ptr() as *mut u8).add(dst_offset) as *mut c_void };
        check(unsafe { phonon_cuda_memset_async(dst_ptr, 0, bytes, stream.raw()) })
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

    #[allow(clippy::too_many_arguments)]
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
    impl Drop for PinnedBuf {
        fn drop(&mut self) {}
    }
    impl Drop for CudaStream {
        fn drop(&mut self) {}
    }
    impl Drop for CudaEvent {
        fn drop(&mut self) {}
    }

    pub fn alloc_bytes(_bytes: usize) -> Result<DeviceBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn alloc_pinned_bytes(_bytes: usize) -> Result<PinnedBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn create_stream() -> Result<CudaStream, CudaError> {
        Err(CudaError(-1))
    }
    pub fn stream_sync(_stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn stream_wait_event(_stream: &CudaStream, _event: &CudaEvent) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn create_event() -> Result<CudaEvent, CudaError> {
        Err(CudaError(-1))
    }
    pub fn event_record(_event: &CudaEvent, _stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn copy_h2d_async(_dst: &mut DeviceBuf, _dst_offset: usize, _src: &[u8], _stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn copy_d2h_async(_src: &DeviceBuf, _src_offset: usize, _dst: &mut [u8], _stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn memset_zero_async(_dst: &mut DeviceBuf, _dst_offset: usize, _bytes: usize, _stream: &CudaStream) -> Result<(), CudaError> {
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
    #[allow(clippy::too_many_arguments)]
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
    alloc_bytes, alloc_pinned_bytes, copy_d2h_async, copy_h2d_async, create_event, create_stream,
    download_bytes, download_f32, event_record, gemm_f32_host, gemma_rmsnorm_host, hello_inplace,
    linear_bf16_w_dev, memset_zero_async, silu_mul_host, stream_sync, stream_wait_event, sync,
    upload_bytes, upload_f32, w4a4_expert_host,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_kernel_runs_on_5080() {
        if !has_cuda() {
            let mut buf = vec![1.0f32; 8];
            assert_eq!(hello_inplace(&mut buf), Err(CudaError(-1)));
            return;
        }
        let mut buf: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        hello_inplace(&mut buf).expect("hello sm_120 kernel failed");
        for (i, &v) in buf.iter().enumerate() {
            assert_eq!(v, (i as f32) * 2.0 + 1.0, "mismatch at {i}");
        }
    }

    #[test]
    fn device_buf_roundtrip_and_page_lock() {
        if !has_cuda() {
            assert!(alloc_bytes(64).is_err());
            return;
        }
        let src: Vec<f32> = (0..256).map(|i| i as f32 * 0.25 - 10.0).collect();
        let dev = upload_f32(&src).expect("upload_f32");
        assert_eq!(dev.len_bytes(), src.len() * 4);
        let mut dst = vec![0.0f32; src.len()];
        download_f32(&dev, &mut dst).expect("download_f32");
        assert_eq!(src, dst);
        sync().expect("cuda sync");

        let host = vec![0x42u8; 64 * 1024];
        page_lock(&host).expect("page_lock");
        page_unlock(&host).expect("page_unlock");
    }

    #[test]
    fn pinned_buf_async_roundtrip() {
        if !has_cuda() {
            assert!(alloc_pinned_bytes(64).is_err());
            assert!(create_stream().is_err());
            assert!(create_event().is_err());
            return;
        }
        let n = 4 * 1024 * 1024;
        let mut h_src = alloc_pinned_bytes(n).expect("alloc_pinned_bytes src");
        let mut h_dst = alloc_pinned_bytes(n).expect("alloc_pinned_bytes dst");
        for (i, b) in h_src.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        let mut dev = alloc_bytes(n).expect("alloc_bytes");
        let s_copy = create_stream().expect("create_stream copy");
        let s_read = create_stream().expect("create_stream read");
        let ev = create_event().expect("create_event");

        copy_h2d_async(&mut dev, 0, h_src.as_slice(), &s_copy).expect("h2d_async");
        event_record(&ev, &s_copy).expect("event_record");
        stream_wait_event(&s_read, &ev).expect("stream_wait_event");
        copy_d2h_async(&dev, 0, h_dst.as_mut_slice(), &s_read).expect("d2h_async");
        stream_sync(&s_read).expect("stream_sync");
        assert_eq!(h_src.as_slice(), h_dst.as_slice());
    }
}
