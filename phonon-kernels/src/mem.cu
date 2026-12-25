// Device memory, pinned host memory, stream, and event helpers.
#include <cuda_runtime.h>
#include <stddef.h>
#include <sys/mman.h>

extern "C" int phonon_cuda_malloc(void** out, size_t bytes) {
    if (out == nullptr) return 1;
    *out = nullptr;
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMalloc(out, bytes));
}

extern "C" int phonon_cuda_free(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaFree(ptr));
}

extern "C" int phonon_cuda_malloc_host(void** out, size_t bytes) {
    if (out == nullptr) return 1;
    *out = nullptr;
    if (bytes == 0) return 0;
    return static_cast<int>(cudaHostAlloc(out, bytes, cudaHostAllocMapped));
}

extern "C" int phonon_cuda_malloc_host_wc(void** out, size_t bytes) {
    if (out == nullptr) return 1;
    *out = nullptr;
    if (bytes == 0) return 0;
    return static_cast<int>(cudaHostAlloc(out, bytes, cudaHostAllocWriteCombined));
}

extern "C" int phonon_cuda_malloc_host_mapped(void** out_host, void** out_dev, size_t bytes) {
    if (out_host == nullptr || out_dev == nullptr) return 1;
    *out_host = nullptr;
    *out_dev = nullptr;
    if (bytes == 0) return 0;
    cudaError_t err = cudaHostAlloc(out_host, bytes, cudaHostAllocMapped | cudaHostAllocWriteCombined);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaHostGetDevicePointer(out_dev, *out_host, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(*out_host);
        *out_host = nullptr;
        return static_cast<int>(err);
    }
    return 0;
}

extern "C" int phonon_cuda_malloc_host_mapped_cached(void** out_host, void** out_dev, size_t bytes) {
    if (out_host == nullptr || out_dev == nullptr) return 1;
    *out_host = nullptr;
    *out_dev = nullptr;
    if (bytes == 0) return 0;
    cudaError_t err = cudaHostAlloc(out_host, bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaHostGetDevicePointer(out_dev, *out_host, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(*out_host);
        *out_host = nullptr;
        return static_cast<int>(err);
    }
    return 0;
}

extern "C" int phonon_cuda_malloc_host_thp(void** out, size_t bytes) {
    if (out == nullptr) return 1;
    *out = nullptr;
    if (bytes == 0) return 0;
    void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return static_cast<int>(cudaErrorMemoryAllocation);
#ifdef MADV_HUGEPAGE
    (void)madvise(ptr, bytes, MADV_HUGEPAGE);
#endif
    cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
    }
    if (err != cudaSuccess) {
        munmap(ptr, bytes);
        return static_cast<int>(err);
    }
    *out = ptr;
    return 0;
}

// Register an existing anonymous mapping (see phonon_cuda_malloc_host_thp) as
// mapped pinned memory. On failure the mapping is released.
extern "C" int phonon_cuda_register_host_thp(void* ptr, size_t bytes) {
    if (ptr == nullptr || bytes == 0) return 1;
    cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
    }
    if (err != cudaSuccess) {
        munmap(ptr, bytes);
        return static_cast<int>(err);
    }
    return 0;
}

extern "C" int phonon_cuda_free_host_thp(void* ptr, size_t bytes) {
    if (ptr == nullptr) return 0;
    cudaError_t err = cudaHostUnregister(ptr);
    munmap(ptr, bytes);
    return static_cast<int>(err);
}

extern "C" int phonon_cuda_free_host(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaFreeHost(ptr));
}

extern "C" int phonon_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return 1;
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

extern "C" int phonon_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return 1;
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

extern "C" int phonon_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return 1;
    return static_cast<int>(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return 1;
    return static_cast<int>(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return 1;
    return static_cast<int>(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_memset_async(void* dst, int value, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst == nullptr) return 1;
    return static_cast<int>(cudaMemsetAsync(dst, value, bytes, static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_sync() {
    return static_cast<int>(cudaDeviceSynchronize());
}

extern "C" int phonon_cuda_stream_create(void** out) {
    if (out == nullptr) return 1;
    *out = nullptr;
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess) *out = static_cast<void*>(s);
    return static_cast<int>(err);
}

extern "C" int phonon_cuda_stream_destroy(void* stream) {
    if (stream == nullptr) return 0;
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_stream_sync(void* stream) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_stream_wait_event(void* stream, void* event) {
    if (event == nullptr) return 1;
    return static_cast<int>(cudaStreamWaitEvent(
        static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0));
}

extern "C" int phonon_cuda_event_create(void** out) {
    if (out == nullptr) return 1;
    *out = nullptr;
    cudaEvent_t e = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    if (err == cudaSuccess) *out = static_cast<void*>(e);
    return static_cast<int>(err);
}

extern "C" int phonon_cuda_event_destroy(void* event) {
    if (event == nullptr) return 0;
    return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
}

extern "C" int phonon_cuda_event_record(void* event, void* stream) {
    if (event == nullptr) return 1;
    return static_cast<int>(cudaEventRecord(
        static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_event_query(void* event) {
    if (event == nullptr) return 1;
    cudaError_t err = cudaEventQuery(static_cast<cudaEvent_t>(event));
    if (err == cudaSuccess) return 0;
    if (err == cudaErrorNotReady) return -1;
    return static_cast<int>(err);
}

extern "C" int phonon_cuda_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    if (free_bytes == nullptr || total_bytes == nullptr) return 1;
    *free_bytes = 0;
    *total_bytes = 0;
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

extern "C" int phonon_cuda_stream_begin_capture(void* stream) {
    return static_cast<int>(cudaStreamBeginCapture(
        static_cast<cudaStream_t>(stream), cudaStreamCaptureModeRelaxed));
}

extern "C" int phonon_cuda_stream_end_capture(void* stream, void** out_graph) {
    if (out_graph == nullptr) return 1;
    *out_graph = nullptr;
    cudaGraph_t g = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &g);
    if (err == cudaSuccess) *out_graph = static_cast<void*>(g);
    return static_cast<int>(err);
}

extern "C" int phonon_cuda_graph_instantiate(void* graph, void** out_exec) {
    if (graph == nullptr || out_exec == nullptr) return 1;
    *out_exec = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t err = cudaGraphInstantiate(&exec, static_cast<cudaGraph_t>(graph), 0);
    if (err == cudaSuccess) *out_exec = static_cast<void*>(exec);
    return static_cast<int>(err);
}

extern "C" int phonon_cuda_graph_launch(void* exec, void* stream) {
    if (exec == nullptr) return 1;
    return static_cast<int>(cudaGraphLaunch(
        static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
}

extern "C" int phonon_cuda_graph_destroy(void* graph) {
    if (graph == nullptr) return 0;
    return static_cast<int>(cudaGraphDestroy(static_cast<cudaGraph_t>(graph)));
}

extern "C" int phonon_cuda_graph_exec_destroy(void* exec) {
    if (exec == nullptr) return 0;
    return static_cast<int>(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

extern "C" int phonon_cuda_host_get_device_pointer(void** dev_ptr, void* host_ptr) {
    if (dev_ptr == nullptr || host_ptr == nullptr) return 1;
    *dev_ptr = nullptr;
    return static_cast<int>(cudaHostGetDevicePointer(dev_ptr, host_ptr, 0));
}

__global__ void copy_mapped_to_dev_kernel(
    uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n_vec16) {
    for (size_t i = threadIdx.x; i < n_vec16; i += blockDim.x) {
        dst[i] = src[i];
    }
}

extern "C" int phonon_copy_mapped_to_dev(
    void* dst_dev, const void* src_mapped_dev, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (dst_dev == nullptr || src_mapped_dev == nullptr) return 1;
    size_t n_vec16 = (bytes + 15) >> 4;
    copy_mapped_to_dev_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint4*>(dst_dev),
        static_cast<const uint4*>(src_mapped_dev),
        n_vec16);
    return static_cast<int>(cudaGetLastError());
}
