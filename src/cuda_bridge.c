// CUDA driver bridge: the bc_* functions of metal_bridge.h on Linux and Windows.
// The driver is opened at run time, so the build needs no CUDA SDK and a machine without an
// NVIDIA driver gets a clear error. Kernels come from kernels/cuda/*.cu through tools/build_cuda.sh.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#endif
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// When this file is compiled together with hip_bridge.c (the unified Linux bridge, docs/
// amd-strategy.md §2.3 option (i)), the 24 bc_* exports are renamed so both backends can share one
// symbol surface; hip_bridge.c probes the driver at run time and forwards to these. The rename must
// match -DBC_CUDA_RENAMED=cb_cuda_ in src/package.blood. The block sits before the header include
// so the declarations are renamed with it. Alone (macOS tests, Windows), nothing here changes and
// the names stay as they are.
#ifdef BC_CUDA_RENAMED
#define BC_CAT2(a, b) a##b
#define BC_CAT(a, b) BC_CAT2(a, b)
#define BC_CUDA_RENAME(name) BC_CAT(BC_CUDA_RENAMED, name)
#define bc_last_error BC_CUDA_RENAME(bc_last_error)
#define bc_device_open BC_CUDA_RENAME(bc_device_open)
#define bc_device_info BC_CUDA_RENAME(bc_device_info)
#define bc_map_file BC_CUDA_RENAME(bc_map_file)
#define bc_upload_range BC_CUDA_RENAME(bc_upload_range)
#define bc_buffer_new BC_CUDA_RENAME(bc_buffer_new)
#define bc_buffer_write BC_CUDA_RENAME(bc_buffer_write)
#define bc_buffer_read BC_CUDA_RENAME(bc_buffer_read)
#define bc_buffer_copy BC_CUDA_RENAME(bc_buffer_copy)
#define bc_disk_free BC_CUDA_RENAME(bc_disk_free)
#define bc_library_new BC_CUDA_RENAME(bc_library_new)
#define bc_pipeline_new BC_CUDA_RENAME(bc_pipeline_new)
#define bc_pipeline_info BC_CUDA_RENAME(bc_pipeline_info)
#define bc_residency_new BC_CUDA_RENAME(bc_residency_new)
#define bc_cb_begin BC_CUDA_RENAME(bc_cb_begin)
#define bc_enc_pipeline BC_CUDA_RENAME(bc_enc_pipeline)
#define bc_enc_buffer BC_CUDA_RENAME(bc_enc_buffer)
#define bc_enc_u32s BC_CUDA_RENAME(bc_enc_u32s)
#define bc_enc_threadgroup_mem BC_CUDA_RENAME(bc_enc_threadgroup_mem)
#define bc_enc_dispatch BC_CUDA_RENAME(bc_enc_dispatch)
#define bc_enc_barrier BC_CUDA_RENAME(bc_enc_barrier)
#define bc_cb_commit BC_CUDA_RENAME(bc_cb_commit)
#define bc_cb_wait BC_CUDA_RENAME(bc_cb_wait)
#define bc_release BC_CUDA_RENAME(bc_release)
#endif

#include "metal_bridge.h"

#if __has_include("kernels/cuda/kernels_fatbin.h")
#include "kernels/cuda/kernels_fatbin.h"
#define BC_HAVE_KERNELS 1
#else
#define BC_HAVE_KERNELS 0
#endif

// The part of the CUDA driver API that this file uses (cuda.h, CUDA 12).
typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef struct CUgraph_st *CUgraph;
typedef struct CUgraphNode_st *CUgraphNode;
typedef struct CUgraphExec_st *CUgraphExec;
typedef struct { // CUDA_KERNEL_NODE_PARAMS_v2
    CUfunction fn;
    unsigned gx, gy, gz, tx, ty, tz, shared_bytes;
    void **args, **extra;
    void *kern;
    CUcontext ctx;
} bc_node_params;
enum { CU_FUNC_MAX_THREADS = 0, CU_FUNC_SHARED_BYTES = 1, CU_FUNC_MAX_DYNAMIC_SHARED = 8 };

#define BC_CUDA_API(X)                                                                              \
    X(cuInit, "cuInit", (unsigned))                                                                 \
    X(cuGetErrorName, "cuGetErrorName", (CUresult, const char **))                                  \
    X(cuDeviceGetCount, "cuDeviceGetCount", (int *))                                                \
    X(cuDeviceGet, "cuDeviceGet", (CUdevice *, int))                                                \
    X(cuDeviceTotalMem, "cuDeviceTotalMem_v2", (size_t *, CUdevice))                                \
    X(cuPrimaryRetain, "cuDevicePrimaryCtxRetain", (CUcontext *, CUdevice))                         \
    X(cuPrimaryRelease, "cuDevicePrimaryCtxRelease_v2", (CUdevice))                                 \
    X(cuCtxSetCurrent, "cuCtxSetCurrent", (CUcontext))                                              \
    X(cuCtxSynchronize, "cuCtxSynchronize", (void))                                                 \
    X(cuStreamCreate, "cuStreamCreate", (CUstream *, unsigned))                                     \
    X(cuStreamDestroy, "cuStreamDestroy_v2", (CUstream))                                            \
    X(cuMemAlloc, "cuMemAlloc_v2", (CUdeviceptr *, size_t))                                         \
    X(cuMemFree, "cuMemFree_v2", (CUdeviceptr))                                                     \
    X(cuMemAllocHost, "cuMemAllocHost_v2", (void **, size_t))                                       \
    X(cuMemFreeHost, "cuMemFreeHost", (void *))                                                     \
    X(cuMemsetD8, "cuMemsetD8_v2", (CUdeviceptr, unsigned char, size_t))                            \
    X(cuMemcpyHtoD, "cuMemcpyHtoD_v2", (CUdeviceptr, const void *, size_t))                         \
    X(cuMemcpyDtoH, "cuMemcpyDtoH_v2", (void *, CUdeviceptr, size_t))                               \
    X(cuMemcpyDtoD, "cuMemcpyDtoD_v2", (CUdeviceptr, CUdeviceptr, size_t))                          \
    X(cuModuleLoadData, "cuModuleLoadData", (CUmodule *, const void *))                             \
    X(cuModuleUnload, "cuModuleUnload", (CUmodule))                                                 \
    X(cuModuleGetFunction, "cuModuleGetFunction", (CUfunction *, CUmodule, const char *))           \
    X(cuFuncGetAttribute, "cuFuncGetAttribute", (int *, int, CUfunction))                           \
    X(cuFuncSetAttribute, "cuFuncSetAttribute", (CUfunction, int, int))                             \
    X(cuFuncGetParamInfo, "cuFuncGetParamInfo", (CUfunction, size_t, size_t *, size_t *))           \
    X(cuLaunchKernel, "cuLaunchKernel", (CUfunction, unsigned, unsigned, unsigned, unsigned,        \
                                         unsigned, unsigned, unsigned, CUstream, void **, void **)) \
    X(cuEventCreate, "cuEventCreate", (CUevent *, unsigned))                                        \
    X(cuEventDestroy, "cuEventDestroy_v2", (CUevent))                                               \
    X(cuEventRecord, "cuEventRecord", (CUevent, CUstream))                                          \
    X(cuEventSynchronize, "cuEventSynchronize", (CUevent))                                          \
    X(cuEventElapsedTime, "cuEventElapsedTime", (float *, CUevent, CUevent))                        \
    X(cuGraphCreate, "cuGraphCreate", (CUgraph *, unsigned))                                        \
    X(cuGraphDestroy, "cuGraphDestroy", (CUgraph))                                                  \
    X(cuGraphAddKernelNode, "cuGraphAddKernelNode_v2", (CUgraphNode *, CUgraph, const CUgraphNode *, \
                                                        size_t, const bc_node_params *))            \
    X(cuGraphInstantiate, "cuGraphInstantiateWithFlags", (CUgraphExec *, CUgraph, unsigned long long)) \
    X(cuGraphExecDestroy, "cuGraphExecDestroy", (CUgraphExec))                                      \
    X(cuGraphLaunch, "cuGraphLaunch", (CUgraphExec, CUstream))

static struct {
#define X(field, symbol, args) CUresult (*field) args;
    BC_CUDA_API(X)
#undef X
} cu;

static _Thread_local char bc_err[2048];
static int32_t bc_fail(const char *msg) { snprintf(bc_err, sizeof bc_err, "%s", msg ? msg : "unknown error"); return -1; }
static int32_t bc_fail_cu(CUresult r, const char *what) {
    const char *name = NULL;
    if (cu.cuGetErrorName(r, &name) != 0 || !name) name = "unknown CUDA error";
    snprintf(bc_err, sizeof bc_err, "%s: %s (%d)", what, name, r);
    return -1;
}
// Returns from the calling function when a driver call fails.
#define CU_TRY(call, what) do { CUresult r_ = (call); if (r_ != 0) return bc_fail_cu(r_, what); } while (0)

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(bc_err);
    memcpy(buf, bc_err, n < len ? n : len);
    return n < len ? n : len;
}

// Loads the driver once per process. bc_err is per thread, so the text is kept for later callers.
static char bc_driver_err[256];
static void bc_load_driver(void) {
#ifdef _WIN32
    HMODULE so = LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!so) { snprintf(bc_driver_err, sizeof bc_driver_err, "no NVIDIA driver found (cannot load nvcuda.dll)"); return; }
#define BC_SYM GetProcAddress
#else
    void *so = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) { snprintf(bc_driver_err, sizeof bc_driver_err, "no NVIDIA driver found (cannot load libcuda.so.1)"); return; }
#define BC_SYM dlsym
#endif
#define X(field, symbol, args)                                                                      \
    cu.field = (CUresult (*) args)BC_SYM(so, symbol);                                               \
    if (!cu.field) { snprintf(bc_driver_err, sizeof bc_driver_err, "the NVIDIA driver is too old: no %s", symbol); return; }
    BC_CUDA_API(X)
#undef X
#undef BC_SYM
    CUresult r = cu.cuInit(0);
    if (r != 0) {
        const char *name = NULL;
        cu.cuGetErrorName(r, &name);
        snprintf(bc_driver_err, sizeof bc_driver_err, "no NVIDIA GPU available: cuInit: %s", name ? name : "unknown CUDA error");
    }
}

// Every handle points to one of these. `kind` comes first, so bc_release knows what it holds.
enum { BC_SLOTS = 31, BC_WORDS = 64 };
enum { BC_DEV = 0xB1D0, BC_QUEUE, BC_BUF, BC_LIB, BC_PIPE, BC_CB, BC_ENC };

// Everything made from a device keeps it alive, as Metal objects do. The same holds for a library
// and its pipelines.
typedef struct { uint32_t kind; atomic_uint refs; CUdevice id; CUcontext ctx; uint64_t total; _Atomic uint64_t allocated; } bc_dev;
typedef struct { uint32_t kind; bc_dev *dev; CUdeviceptr ptr; uint64_t len; uint8_t *map; } bc_buf; // map: host view of a model file
typedef struct { uint32_t kind; atomic_uint refs; bc_dev *dev; CUmodule mod; } bc_lib;
typedef struct { uint32_t kind; bc_lib *lib; CUfunction fn; uint32_t consts[5]; uint32_t side, max_threads, shared_bytes, dynamic_bytes, n_args, words_mask, req_tx, req_ty, req_tz, arg_bytes[BC_SLOTS + 1]; } bc_pipe;

// Dispatches are kept as a list and launched at commit, as on Metal. A decode step commits the same list
// every time, because its inputs change in place, so the second time a list comes it is made into a CUDA
// graph, and from then on one call launches all of it. In a graph, the kernels between two barriers run at
// the same time. The list is compared as bytes, so a node has no padding and unused bytes are zero.
// No kernel waits for ik_fetch, which only warms the L2 cache: its nodes have BC_SIDE in `group`.
enum { BC_ARG_BYTES = 160, BC_GRAPHS = 64 };
#define BC_SIDE 0x80000000u
typedef struct {
    CUfunction fn;
    uint32_t grid[3], block[3], shared_bytes, group; // group: barriers before it
    uint32_t n_args, arg_at[BC_SLOTS];               // where each argument starts in args
    _Alignas(8) uint8_t args[BC_ARG_BYTES];
} bc_node;
static_assert(sizeof(bc_node) == 8 + 4 * (9 + BC_SLOTS) + BC_ARG_BYTES, "bc_node has padding");
typedef struct { bc_node *nodes; uint32_t n, cap; bc_lib *lib; } bc_list;           // lib: owner of the kernels, not counted
typedef struct { bc_list list; CUgraphExec exec; uint64_t used; } bc_graph;         // holds a reference to list.lib
typedef struct { uint32_t kind; bc_dev *dev; CUstream stream; CUevent epoch; uint64_t epoch_ns, commits; bc_graph graphs[BC_GRAPHS]; } bc_queue;
typedef struct { uint32_t kind; bc_queue *queue; CUevent start, end; bc_list list; uint32_t group; int mixed; } bc_cb;

// Arguments by index. The kernel receives index 0, 1, ... in order, buffers as pointers and u32 blocks
// as structs by value, then the 5 constants. common.cuh lists the order for every kernel.
typedef struct { uint32_t bytes; int is_words; CUdeviceptr ptr; uint32_t words[BC_WORDS]; } bc_slot; // bytes: 0 when not bound
typedef struct { uint32_t kind; bc_cb *cb; bc_pipe *pipe; uint32_t shared_bytes; bc_slot slots[BC_SLOTS]; } bc_enc;

static void *bc_get(uint64_t h, uint32_t kind) {
    void *p = (void *)(uintptr_t)h;
    return p && *(uint32_t *)p == kind ? p : NULL;
}
static uint64_t bc_handle(void *p) { return (uint64_t)(uintptr_t)p; }
static int32_t bc_use(bc_dev *d) { CU_TRY(cu.cuCtxSetCurrent(d->ctx), "cuCtxSetCurrent"); return 0; }
static bc_dev *bc_dev_ref(bc_dev *d) { atomic_fetch_add(&d->refs, 1); return d; }
static void bc_dev_unref(bc_dev *d) {
    if (atomic_fetch_sub(&d->refs, 1) != 1) return;
    cu.cuPrimaryRelease(d->id);
    free(d);
}
static void bc_lib_unref(bc_lib *l) {
    if (atomic_fetch_sub(&l->refs, 1) != 1) return;
    if (l->mod) cu.cuModuleUnload(l->mod);
    bc_dev_unref(l->dev);
    free(l);
}
static uint64_t bc_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER t, freq;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&freq);
    uint64_t ticks = t.QuadPart, hz = freq.QuadPart;
    return ticks / hz * 1000000000u + ticks % hz * 1000000000u / hz;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
#endif
}

#ifdef _WIN32
static BOOL CALLBACK bc_init_driver(PINIT_ONCE once, void *arg, void **ctx) {
    (void)once; (void)arg; (void)ctx;
    bc_load_driver();
    return TRUE;
}
#endif

static size_t bc_page_size(void) {
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    return (size_t)getpagesize();
#endif
}

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
#ifdef _WIN32
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce(&once, bc_init_driver, NULL, NULL);
#else
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, bc_load_driver);
#endif
    if (bc_driver_err[0]) return bc_fail(bc_driver_err);
    int n = 0;
    CU_TRY(cu.cuDeviceGetCount(&n), "cuDeviceGetCount");
    if (n < 1) return bc_fail("no NVIDIA GPU found");
    CUdevice id;
    size_t total = 0;
    CU_TRY(cu.cuDeviceGet(&id, 0), "cuDeviceGet");
    CU_TRY(cu.cuDeviceTotalMem(&total, id), "cuDeviceTotalMem");
    bc_dev *d = calloc(1, sizeof *d);
    if (!d) return bc_fail("out of memory");
    // The primary context is shared, so a second Gpu.open costs no extra GPU memory.
    CUresult r = cu.cuPrimaryRetain(&d->ctx, id);
    if (r != 0) { free(d); return bc_fail_cu(r, "cuDevicePrimaryCtxRetain"); }
    d->kind = BC_DEV; d->id = id; d->total = total;
    atomic_store(&d->refs, 1);
    bc_queue *q = calloc(1, sizeof *q);
    if (!q) { bc_dev_unref(d); return bc_fail("out of memory"); }
    q->kind = BC_QUEUE; q->dev = bc_dev_ref(d);
    r = cu.cuCtxSetCurrent(d->ctx);
    // Flags 0: the stream runs in order with the plain copy calls below.
    if (r == 0) r = cu.cuStreamCreate(&q->stream, 0);
    if (r == 0) r = cu.cuEventCreate(&q->epoch, 0);
    if (r == 0) r = cu.cuEventRecord(q->epoch, q->stream);
    if (r == 0) r = cu.cuEventSynchronize(q->epoch);
    if (r != 0) { bc_fail_cu(r, "cannot create a CUDA stream"); bc_release(bc_handle(q)); bc_dev_unref(d); return -1; }
    q->epoch_ns = bc_now_ns();
    *out_dev = bc_handle(d); *out_queue = bc_handle(q);
    return 0;
}
uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return 0;
    switch (what) {
        case 0: case 1: return d->total;
        case 2: return atomic_load(&d->allocated);
        case 5: return bc_page_size();
        default: return 0;
    }
}

static int32_t bc_alloc(uint64_t dev, uint64_t len, bc_buf **out) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    if (bc_use(d) != 0) return -1;
    CUdeviceptr p = 0;
    CU_TRY(cu.cuMemAlloc(&p, len), "cuMemAlloc");
    bc_buf *b = calloc(1, sizeof *b);
    if (!b) { cu.cuMemFree(p); return bc_fail("out of memory"); }
    *b = (bc_buf){ .kind = BC_BUF, .dev = bc_dev_ref(d), .ptr = p, .len = len };
    atomic_fetch_add(&d->allocated, len);
    *out = b;
    return 0;
}
#ifdef _WIN32
static int bc_path(const uint8_t *path, size_t len, wchar_t out[4096]) {
    if (!len || len >= 4096 || memchr(path, 0, len)) return bc_fail("invalid path");
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)len, out, 4095);
    if (!n) return bc_fail("invalid UTF-8 path");
    out[n] = 0;
    return 0;
}
#endif

static void bc_unmap(void *p, size_t len) {
#ifdef _WIN32
    (void)len;
    UnmapViewOfFile(p);
#else
    munmap(p, len);
#endif
}

// Uploads the file through one pinned staging block. The mapping stays, so the header reads that
// follow need no GPU copy. bc_release drops both.
int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
#ifdef _WIN32
    wchar_t p[4096];
    if (bc_path(path, path_len, p) != 0) return -1;
    HANDLE file = CreateFileW(p, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return bc_fail("cannot open model file");
    LARGE_INTEGER size;
    if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0) { CloseHandle(file); return bc_fail("cannot stat model file"); }
    HANDLE mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(file);
    if (!mapping) return bc_fail("cannot create model mapping");
    void *m = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);
    if (!m) return bc_fail("cannot map model file");
    size_t file_len = (size_t)size.QuadPart;
    size_t map_len = file_len;
#else
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len); p[path_len] = 0;
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return bc_fail("cannot stat model file"); }
    size_t file_len = (size_t)st.st_size;
    size_t page = bc_page_size();
    size_t map_len = (file_len + page - 1) & ~(page - 1);
    void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
    int map_errno = errno;
    close(fd);
    if (m == MAP_FAILED) return bc_fail(strerror(map_errno));
#endif
    bc_buf *b = NULL;
    if (bc_alloc(dev, map_len, &b) != 0) { bc_unmap(m, map_len); return -1; }
    b->map = m;
    const size_t chunk = (size_t)64 << 20;
    void *staging = NULL;
    CUresult r = cu.cuMemAllocHost(&staging, map_len < chunk ? map_len : chunk);
    for (size_t off = 0; r == 0 && off < map_len; off += chunk) {
        size_t n = map_len - off < chunk ? map_len - off : chunk;
        memcpy(staging, (const uint8_t *)m + off, n);
        r = cu.cuMemcpyHtoD(b->ptr + off, staging, n);
    }
    if (staging) cu.cuMemFreeHost(staging);
    if (r != 0) { bc_fail_cu(r, "model upload"); bc_release(bc_handle(b)); return -1; }
    *out_buf = bc_handle(b); *out_file_len = file_len;
    return 0;
}
#ifdef _WIN32
int32_t bc_upload_range(uint64_t dst, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len) {
    (void)dst; (void)dst_off; (void)path; (void)path_len; (void)file_off; (void)len;
    return bc_fail("Inkling 2 models are not supported on Windows yet");
}
#else
// Copies bytes of a file to a buffer. Several threads read, because a network volume answers one at a time slowly.
enum { BC_READERS = 8, BC_READ_BYTES = 16 << 20 };
typedef struct { bc_dev *dev; CUdeviceptr to; int fd; uint64_t off, len; _Atomic uint64_t next; atomic_int failed; char err[256]; } bc_upload;
static void bc_upload_fail(bc_upload *u, const char *what) {
    if (atomic_exchange(&u->failed, 1) == 0) snprintf(u->err, sizeof u->err, "%s", what);
}
static void *bc_upload_run(void *arg) {
    bc_upload *u = arg;
    void *block = NULL;
    if (cu.cuCtxSetCurrent(u->dev->ctx) != 0 || cu.cuMemAllocHost(&block, u->len < BC_READ_BYTES ? u->len : BC_READ_BYTES) != 0) {
        bc_upload_fail(u, "cannot get pinned memory");
        return NULL;
    }
    while (!atomic_load(&u->failed)) {
        const uint64_t at = atomic_fetch_add(&u->next, BC_READ_BYTES);
        if (at >= u->len) break;
        const size_t want = u->len - at < BC_READ_BYTES ? (size_t)(u->len - at) : BC_READ_BYTES;
        size_t have = 0;
        while (have < want) {
            const ssize_t n = pread(u->fd, (uint8_t *)block + have, want - have, (off_t)(u->off + at + have));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { bc_upload_fail(u, n < 0 ? strerror(errno) : "the file ends early"); break; }
            have += (size_t)n;
        }
        if (have == want && cu.cuMemcpyHtoD(u->to + at, block, want) != 0) bc_upload_fail(u, "cuMemcpyHtoD failed");
    }
    cu.cuMemFreeHost(block);
    return NULL;
}
int32_t bc_upload_range(uint64_t dst, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len) {
    bc_buf *b = bc_get(dst, BC_BUF);
    if (!b || b->map) return bc_fail("file upload without a buffer");
    if (dst_off > b->len || len > b->len - dst_off) return bc_fail("file upload out of range");
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len); p[path_len] = 0;
    if (len == 0) return 0;
    bc_upload u = { .dev = b->dev, .to = b->ptr + dst_off, .fd = open(p, O_RDONLY | O_CLOEXEC), .off = file_off, .len = len };
    if (u.fd < 0) return bc_fail(strerror(errno));
    pthread_t t[BC_READERS];
    int n = 0;
    while (n < BC_READERS - 1 && (uint64_t)(n + 1) * BC_READ_BYTES < len && pthread_create(&t[n], NULL, bc_upload_run, &u) == 0) n++;
    bc_upload_run(&u);
    for (int i = 0; i < n; i++) pthread_join(t[i], NULL);
    close(u.fd);
    return atomic_load(&u.failed) ? bc_fail(u.err) : 0;
}
#endif
int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    bc_buf *b = NULL;
    if (bc_alloc(dev, len, &b) != 0) return -1;
    // A new Metal buffer holds zeros, and callers rely on it.
    CUresult r = cu.cuMemsetD8(b->ptr, 0, len);
    if (r != 0) { bc_fail_cu(r, "cuMemsetD8"); bc_release(bc_handle(b)); return -1; }
    *out_buf = bc_handle(b);
    return 0;
}
int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer write without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer write out of range");
    if (b->map) return bc_fail("a mapped file is read-only");
    if (len == 0) return 0;
    if (bc_use(b->dev) != 0) return -1;
    CU_TRY(cu.cuMemcpyHtoD(b->ptr + off, src, len), "cuMemcpyHtoD");
    return 0;
}
int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer read without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer read out of range");
    if (len == 0) return 0;
    if (b->map) { memcpy(dst, b->map + off, len); return 0; }
    if (bc_use(b->dev) != 0) return -1;
    CU_TRY(cu.cuMemcpyDtoH(dst, b->ptr + off, len), "cuMemcpyDtoH");
    return 0;
}
int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    bc_buf *d = bc_get(dst, BC_BUF), *s = bc_get(src, BC_BUF);
    if (!d || !s) return bc_fail("buffer copy without a buffer");
    if (doff > d->len || len > d->len - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > s->len || len > s->len - soff) return bc_fail("buffer copy out of range of the source");
    if (d->map) return bc_fail("a mapped file is read-only");
    if (len == 0 || (d == s && doff == soff)) return 0;
    if (bc_use(d->dev) != 0) return -1;
    CUdeviceptr to = d->ptr + doff, from = s->ptr + soff, tmp = 0;
    // cuMemcpyDtoD does not allow overlapping ranges, so those go through a second allocation.
    if (d == s && to < from + len && from < to + len) {
        CU_TRY(cu.cuMemAlloc(&tmp, len), "cuMemAlloc");
        CUresult r = cu.cuMemcpyDtoD(tmp, from, len);
        if (r != 0) { cu.cuMemFree(tmp); return bc_fail_cu(r, "cuMemcpyDtoD"); }
        from = tmp;
    }
    CUresult r = cu.cuMemcpyDtoD(to, from, len);
    // The copy must be done on return, as it is on Metal.
    if (r == 0) r = cu.cuCtxSynchronize();
    if (tmp) cu.cuMemFree(tmp);
    if (r != 0) return bc_fail_cu(r, "cuMemcpyDtoD");
    return 0;
}
int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
#ifdef _WIN32
    wchar_t p[4096];
    if (bc_path(path, path_len, p) != 0) return -1;
    ULARGE_INTEGER free_bytes;
    if (!GetDiskFreeSpaceExW(p, &free_bytes, NULL, NULL)) return bc_fail("cannot query free disk space");
    *out_bytes = free_bytes.QuadPart;
#else
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len); p[path_len] = 0;
    struct statvfs v;
    if (statvfs(p, &v) != 0) return bc_fail(strerror(errno));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
#endif
    return 0;
}

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
#if BC_HAVE_KERNELS
    if (bc_use(d) != 0) return -1;
    CUmodule mod = NULL;
    CU_TRY(cu.cuModuleLoadData(&mod, bc_kernels_fatbin), "cannot load the CUDA kernels");
    bc_lib *l = calloc(1, sizeof *l);
    if (!l) { cu.cuModuleUnload(mod); return bc_fail("out of memory"); }
    l->kind = BC_LIB; l->dev = bc_dev_ref(d); l->mod = mod;
    atomic_store(&l->refs, 1);
    *out_lib = bc_handle(l);
    return 0;
#else
    (void)out_lib;
    return bc_fail("built without CUDA kernels: run tools/build_cuda.sh, then build again");
#endif
}
// The Inkling 2 kernels take 3 buffers and InkGeo. Their block sizes, from kernels/cuda/inkling/*.cu.
static const struct { const char *name; uint32_t block; } bc_ink[] = {
    {"ik_pack", 256}, {"ik_pack_check", 256}, {"ik_layout", 256}, {"ik_snap", 256}, {"ik_embed", 288}, {"ik_mid", 288}, {"ik_sum", 288}, {"ik_post", 288}, {"ik_history", 256},
    {"ik_ctrl_down_t1", 256}, {"ik_ctrl_down_t4", 256}, {"ik_ctrl_up_t1", 128}, {"ik_ctrl_up_t8", 128}, {"ik_ctrl_blend", 288},
    {"ik_proj_t1", 128}, {"ik_proj_t4", 128}, {"ik_proj_t8", 128}, {"ik_wo_t1", 128}, {"ik_wo_t4", 128}, {"ik_wo_t8", 128},
    {"ik_router_t1", 128}, {"ik_router_t4", 128}, {"ik_router_t8", 128}, {"ik_head_t1", 128}, {"ik_head_t4", 128}, {"ik_head_t8", 128},
    {"ik_d_head_t1", 128}, {"ik_d_head_t4", 128}, {"ik_d_head_t8", 128},
    {"ik_pro", 128}, {"ik_attn_shared", 128}, {"ik_attn_wide", 128}, {"ik_attn_own", 128}, {"ik_attn_run", 256}, {"ik_merge", 96},
    {"ik_route", 288}, {"ik_group", 512}, {"ik_act", 160}, {"ik_up_nv4_t1", 128}, {"ik_up_nv4_t4", 128}, {"ik_up_mx8_t1", 128}, {"ik_up_mx8_t4", 128},
    {"ik_down_nv4_t1", 128}, {"ik_down_nv4_t4", 128}, {"ik_down_mx8_t1", 128}, {"ik_down_mx8_t4", 128}, {"ik_fetch", 64}, {"ik_argmax", 256},
    {"ik_d_fc_t1", 128}, {"ik_d_fc_t4", 128}, {"ik_d_fc_t8", 128}, {"ik_d_context", 288}, {"ik_d_kv_t1", 128}, {"ik_d_kv_t4", 128}, {"ik_d_kv_t8", 128}, {"ik_d_keep", 128},
    {"ik_d_open", 288}, {"ik_d_mix", 288}, {"ik_d_act", 288}, {"ik_d_add", 288}, {"ik_d_attn", 256}, {"ik_d_top", 256}, {"ik_top", 256}, {"ik_d_walk", 256}, {"ik_d_hid_t4", 128},
    {"ik_d_coef_t1", 128}, {"ik_d_coef_t4", 128}, {"ik_d_coef_t8", 128}, {"ik_d_qkv_t1", 128}, {"ik_d_qkv_t4", 128}, {"ik_d_qkv_t8", 128},
    {"ik_d_o_t1", 128}, {"ik_d_o_t4", 128}, {"ik_d_o_t8", 128}, {"ik_d_up_t1", 128}, {"ik_d_up_t4", 128}, {"ik_d_up_t8", 128},
    {"ik_d_down_t1", 128}, {"ik_d_down_t4", 128}, {"ik_d_down_t8", 128},
};
// Maps each kernel name to its parameter-vs-buffer bitmask and required block geometry (matches common.cuh).
static int bc_kernel_contract(const char *s, const uint32_t consts[5], uint32_t *words_mask,
                              uint32_t *req_tx, uint32_t *req_ty, uint32_t *req_tz) {
    *req_ty = 1; *req_tz = 1;
    for (size_t i = 0; i < sizeof bc_ink / sizeof bc_ink[0]; i++)
        if (strcmp(s, bc_ink[i].name) == 0) { *words_mask = 1u << 3; *req_tx = bc_ink[i].block; return 1; }
    if (strncmp(s, "mul_mm_pre_", 11) == 0) { *words_mask = 1u << 3; *req_tx = 256; return 1; }
    if (strncmp(s, "mul_mm_dec_", 11) == 0) {
        *words_mask = 1u << 3;
        size_t len = strlen(s);
        if (len >= 3 && strcmp(s + len - 3, "_r1") == 0) *req_tx = 128;
        else if (len >= 4 && strcmp(s + len - 4, "_r16") == 0) *req_tx = 256;
        else if (len >= 3 && strcmp(s + len - 3, "_r8") == 0)
            *req_tx = (strncmp(s + 11, "q4_0_", 5) == 0 || strncmp(s + 11, "q4_1_", 5) == 0) ? 512 : 256;
        else return 0;
        return 1;
    }
    if (strncmp(s, "embed_", 6) == 0) { *words_mask = 1u << 3; *req_tx = 256; return 1; }
    if (strcmp(s, "rms_norm") == 0) { *words_mask = 1u << 3; *req_tx = 256; return 1; }
    if (strcmp(s, "add_rms_norm") == 0) { *words_mask = 1u << 4; *req_tx = 256; return 1; }
    if (strcmp(s, "rms_norm_now") == 0) { *words_mask = 1u << 2; *req_tx = 256; return 1; }
    if (strcmp(s, "sigmoid_mul") == 0) { *words_mask = 1u << 3; *req_tx = 256; return 1; }
    if (strcmp(s, "logit_softcap") == 0) { *words_mask = 1u << 1; *req_tx = 256; return 1; }
    if (strncmp(s, "rope_q", 6) == 0) { *words_mask = 1u << 4; *req_tx = 64; return 1; }
    if (strncmp(s, "kv_store", 8) == 0) { *words_mask = (1u << 7) | (1u << 8); *req_tx = 64; return 1; }
    if (strcmp(s, "swiglu") == 0 || strcmp(s, "add") == 0) { *words_mask = 1u << 3; *req_tx = 256; return 1; }
    if (strcmp(s, "argmax") == 0) { *words_mask = 1u << 2; *req_tx = 1024; return 1; }
    if (strncmp(s, "attn_prefix_", 12) == 0) { *words_mask = 1u << 5; *req_tx = consts[3]; return consts[3] > 0; }
    if (strcmp(s, "attn_merge") == 0) { *words_mask = 1u << 3; *req_tx = consts[3] / 4; return consts[3] >= 4; }
    if (strncmp(s, "attn_tail_", 10) == 0) { *words_mask = 1u << 5; *req_tx = 128; return 1; }
    if (strncmp(s, "attn_prefill_", 13) == 0) { *words_mask = (1u << 4) | (1u << 5); *req_tx = consts[3]; return consts[3] > 0; }
    return 0;
}

int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    bc_dev *d = bc_get(dev, BC_DEV);
    bc_lib *l = bc_get(lib, BC_LIB);
    if (!d || !l) return bc_fail("pipeline without a device or a library");
    char s[128];
    if (name_len >= sizeof s) return bc_fail("kernel name too long");
    memcpy(s, name, name_len); s[name_len] = 0;
    if (n_consts > 5) return bc_fail("a kernel takes at most 5 constants");
    uint32_t c_vals[5] = {0};
    if (n_consts) memcpy(c_vals, consts, n_consts * 4);
    if (bc_use(d) != 0) return -1;
    CUfunction fn = NULL;
    CUresult r = cu.cuModuleGetFunction(&fn, l->mod, s);
    if (r != 0) {
        char what[192];
        snprintf(what, sizeof what, "no CUDA kernel %s", s);
        return bc_fail_cu(r, what);
    }
    uint32_t words_mask = 0, req_tx = 0, req_ty = 1, req_tz = 1;
    if (!bc_kernel_contract(s, c_vals, &words_mask, &req_tx, &req_ty, &req_tz)) {
        char what[192];
        snprintf(what, sizeof what, "unknown CUDA kernel contract for %s", s);
        return bc_fail(what);
    }
    int threads = 0, shared = 0;
    CU_TRY(cu.cuFuncGetAttribute(&threads, CU_FUNC_MAX_THREADS, fn), "cuFuncGetAttribute");
    CU_TRY(cu.cuFuncGetAttribute(&shared, CU_FUNC_SHARED_BYTES, fn), "cuFuncGetAttribute");
    if ((uint64_t)req_tx * req_ty * req_tz > (uint32_t)threads) {
        char what[192];
        snprintf(what, sizeof what, "%s: blocks of %u threads, and its registers allow %d", s, req_tx * req_ty * req_tz, threads);
        return bc_fail(what);
    }
    // The argument sizes the kernel declares. Consts is last and no other argument has its size, so the
    // walk stops there: asking for an index past the end is an API error that memcheck reports.
    uint32_t n_args = 0, arg_bytes[BC_SLOTS + 1];
    size_t off, bytes;
    while (n_args <= BC_SLOTS && cu.cuFuncGetParamInfo(fn, n_args, &off, &bytes) == 0) {
        arg_bytes[n_args++] = (uint32_t)bytes;
        if (bytes == sizeof(uint32_t[5])) break;
    }
    if (n_args == 0 || arg_bytes[n_args - 1] != sizeof(uint32_t[5])) return bc_fail("a CUDA kernel must take Consts as its last argument");
    bc_pipe *p = calloc(1, sizeof *p);
    if (!p) return bc_fail("out of memory");
    p->n_args = n_args;
    p->words_mask = words_mask;
    p->req_tx = req_tx; p->req_ty = req_ty; p->req_tz = req_tz;
    memcpy(p->arg_bytes, arg_bytes, n_args * sizeof arg_bytes[0]);
    p->kind = BC_PIPE; p->lib = l; p->fn = fn; p->side = strcmp(s, "ik_fetch") == 0 ? BC_SIDE : 0;
    p->max_threads = (uint32_t)threads; p->shared_bytes = (uint32_t)shared;
    atomic_fetch_add(&l->refs, 1);
    memcpy(p->consts, c_vals, sizeof c_vals);
    *out_pipe = bc_handle(p);
    return 0;
}
uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    return !p ? 0 : what == 0 ? p->max_threads : what == 1 ? 32 : p->shared_bytes;
}
// cuMemAlloc memory always stays on the GPU.
int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    *out_set = 0;
    return 0;
}

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    bc_queue *q = bc_get(queue, BC_QUEUE);
    if (!q) return bc_fail("not a queue");
    if (bc_use(q->dev) != 0) return -1;
    bc_cb *c = calloc(1, sizeof *c);
    bc_enc *e = calloc(1, sizeof *e);
    if (!c || !e) { free(c); free(e); return bc_fail("out of memory"); }
    c->kind = BC_CB; c->queue = q;
    e->kind = BC_ENC; e->cb = c;
    CUresult r = cu.cuEventCreate(&c->start, 0);
    if (r == 0) r = cu.cuEventCreate(&c->end, 0);
    if (r != 0) { bc_release(bc_handle(c)); free(e); return bc_fail_cu(r, "cuEventCreate"); }
    *out_cb = bc_handle(c); *out_enc = bc_handle(e);
    return 0;
}
// Starts a new argument list: leftovers of the last kernel would hide a missing binding.
int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!e || !p) return bc_fail("bad pipeline binding");
    e->pipe = p; e->shared_bytes = 0;
    for (int i = 0; i < BC_SLOTS; i++) e->slots[i].bytes = 0;
    return 0;
}
int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!e || !b || off >= b->len || index >= BC_SLOTS) return bc_fail("bad buffer binding");
    bc_slot *s = &e->slots[index];
    s->bytes = sizeof s->ptr; s->is_words = 0; s->ptr = b->ptr + off;
    return 0;
}
int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || n == 0 || n > BC_WORDS || index >= BC_SLOTS) return bc_fail("bad params binding");
    bc_slot *s = &e->slots[index];
    s->bytes = (uint32_t)n * 4; s->is_words = 1;
    memcpy(s->words, src, n * 4);
    return 0;
}
int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (bytes % 16 != 0) return bc_fail("threadgroup memory must be a multiple of 16");
    if (!e || index != 0 || bytes > UINT32_MAX) return bc_fail("bad threadgroup memory binding");
    e->shared_bytes = (uint32_t)bytes;
    return 0;
}
int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || !e->pipe) return bc_fail("dispatch without a pipeline");
    bc_pipe *p = e->pipe;
    bc_cb *c = e->cb;
    // cuLaunchKernel checks neither the count nor the sizes, so a wrong list would run on garbage.
    const uint32_t n = p->n_args - 1;
    void *args[BC_SLOTS + 1];
    for (uint32_t i = 0; i < BC_SLOTS; i++) {
        bc_slot *s = &e->slots[i];
        const uint32_t want = i < n ? p->arg_bytes[i] : 0;
        if (s->bytes != want) {
            char msg[96];
            snprintf(msg, sizeof msg, "kernel argument %u has %u bytes bound, want %u", i, s->bytes, want);
            return bc_fail(msg);
        }
        if (i < n) {
            const int want_words = (int)((p->words_mask >> i) & 1u);
            if (s->is_words != want_words) {
                char msg[96];
                snprintf(msg, sizeof msg, "kernel argument %u kind mismatch (want %s)", i, want_words ? "params" : "buffer");
                return bc_fail(msg);
            }
            args[i] = s->is_words ? (void *)s->words : (void *)&s->ptr;
        }
    }
    args[n] = p->consts;
    const uint64_t threads = (uint64_t)tx * ty * tz;
    if (threads == 0 || !gx || !gy || !gz) return bc_fail("empty dispatch");
    if (threads > p->max_threads) return bc_fail("too many threads for this kernel");
    if (p->req_tx && (tx != p->req_tx || ty != p->req_ty || tz != p->req_tz)) {
        char msg[112];
        snprintf(msg, sizeof msg, "bad block size (%u,%u,%u), kernel requires (%u,%u,%u)", tx, ty, tz, p->req_tx, p->req_ty, p->req_tz);
        return bc_fail(msg);
    }
    // A launch with over 48 KB of dynamic shared memory fails unless the function allows it.
    if (e->shared_bytes > p->dynamic_bytes) {
        CU_TRY(cu.cuFuncSetAttribute(p->fn, CU_FUNC_MAX_DYNAMIC_SHARED, (int)e->shared_bytes), "cuFuncSetAttribute");
        p->dynamic_bytes = e->shared_bytes;
    }
    bc_list *l = &c->list;
    if (l->n == l->cap) {
        const uint32_t cap = l->cap ? 2 * l->cap : 256;
        bc_node *grown = realloc(l->nodes, cap * sizeof *grown);
        if (!grown) return bc_fail("out of memory");
        l->nodes = grown; l->cap = cap;
    }
    bc_node *k = &l->nodes[l->n];
    memset(k, 0, sizeof *k);
    k->fn = p->fn; k->shared_bytes = e->shared_bytes; k->group = c->group | p->side; k->n_args = n + 1;
    k->grid[0] = gx; k->grid[1] = gy; k->grid[2] = gz;
    k->block[0] = tx; k->block[1] = ty; k->block[2] = tz;
    uint32_t at = 0;
    for (uint32_t i = 0; i <= n; i++) {
        if (at + p->arg_bytes[i] > BC_ARG_BYTES) return bc_fail("too many argument bytes for a kernel");
        memcpy(k->args + at, args[i], p->arg_bytes[i]);
        k->arg_at[i] = at;
        at += (p->arg_bytes[i] + 7) / 8 * 8;
    }
    if (l->n && l->lib != p->lib) c->mixed = 1; // a graph keeps one library alive
    l->lib = p->lib;
    l->n++;
    return 0;
}
int32_t bc_enc_barrier(uint64_t enc) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e) return bc_fail("not an encoder");
    bc_cb *c = e->cb;
    if (c->list.n && (c->list.nodes[c->list.n - 1].group & ~BC_SIDE) == c->group) c->group++;
    return 0;
}

static void bc_node_args(bc_node *k, void **args) {
    for (uint32_t i = 0; i < k->n_args; i++) args[i] = k->args + k->arg_at[i];
}
static void bc_graph_drop(bc_graph *g) {
    if (g->exec) cu.cuGraphExecDestroy(g->exec);
    if (g->list.lib) bc_lib_unref(g->list.lib);
    free(g->list.nodes);
    *g = (bc_graph){0};
}
// Every node waits for the nodes of the group before its own, except those with BC_SIDE.
static CUresult bc_graph_build(const bc_list *l, CUgraphExec *exec) {
    CUgraph graph = NULL;
    CUgraphNode *ids = calloc(l->n, sizeof *ids), side; // ids: the nodes that others wait for
    if (!ids) return 2; // CUDA_ERROR_OUT_OF_MEMORY
    CUresult r = cu.cuGraphCreate(&graph, 0);
    uint32_t prev = 0, first = 0, n = 0, group = 0; // the group before is prev to first - 1, and this one starts at first
    for (uint32_t i = 0; r == 0 && i < l->n; i++) {
        bc_node *k = &l->nodes[i];
        if ((k->group & ~BC_SIDE) != group) { group = k->group & ~BC_SIDE; prev = first; first = n; }
        void *args[BC_SLOTS + 1];
        bc_node_args(k, args);
        const bc_node_params np = { .fn = k->fn, .gx = k->grid[0], .gy = k->grid[1], .gz = k->grid[2],
            .tx = k->block[0], .ty = k->block[1], .tz = k->block[2], .shared_bytes = k->shared_bytes, .args = args };
        r = cu.cuGraphAddKernelNode(k->group & BC_SIDE ? &side : &ids[n++], graph, ids + prev, first - prev, &np);
    }
    if (r == 0) r = cu.cuGraphInstantiate(exec, graph, 0);
    if (graph) cu.cuGraphDestroy(graph);
    free(ids);
    return r;
}
// Launches the list of c, through its graph when it has one.
static int32_t bc_launch(bc_cb *c) {
    bc_queue *q = c->queue;
    bc_list *l = &c->list;
    bc_graph *old = &q->graphs[0];
    q->commits++;
    for (int i = 0; i < BC_GRAPHS && l->n && !c->mixed; i++) {
        bc_graph *g = &q->graphs[i];
        if (g->list.n == l->n && g->list.lib == l->lib && memcmp(g->list.nodes, l->nodes, l->n * sizeof *l->nodes) == 0) {
            if (!g->exec) CU_TRY(bc_graph_build(&g->list, &g->exec), "cannot build a CUDA graph");
            g->used = q->commits;
            CU_TRY(cu.cuGraphLaunch(g->exec, q->stream), "cuGraphLaunch");
            return 0;
        }
        if (g->used < old->used) old = g;
    }
    for (uint32_t i = 0; i < l->n; i++) {
        bc_node *k = &l->nodes[i];
        void *args[BC_SLOTS + 1];
        bc_node_args(k, args);
        CU_TRY(cu.cuLaunchKernel(k->fn, k->grid[0], k->grid[1], k->grid[2], k->block[0], k->block[1], k->block[2],
                                 k->shared_bytes, q->stream, args, NULL), "cuLaunchKernel");
    }
    // Remember the list in place of the one used longest ago, and build its graph if it comes again.
    if (l->n && !c->mixed) {
        bc_graph_drop(old);
        atomic_fetch_add(&l->lib->refs, 1);
        *old = (bc_graph){ .list = *l, .used = q->commits };
        *l = (bc_list){0};
    }
    return 0;
}
int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    bc_cb *c = bc_get(cb, BC_CB);
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!c || !e) return bc_fail("commit without a command buffer");
    free(e);
    if (bc_use(c->queue->dev) != 0) return -1;
    CU_TRY(cu.cuEventRecord(c->start, c->queue->stream), "cuEventRecord");
    if (bc_launch(c) != 0) return -1;
    CU_TRY(cu.cuEventRecord(c->end, c->queue->stream), "cuEventRecord");
    return 0;
}
int32_t bc_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without a command buffer");
    bc_queue *q = c->queue;
    float since_epoch = 0, span = 0;
    if (bc_use(q->dev) != 0) { bc_release(cb); return -1; }
    CUresult r = cu.cuEventSynchronize(c->end);
    if (r == 0) r = cu.cuEventElapsedTime(&since_epoch, q->epoch, c->start);
    if (r == 0) r = cu.cuEventElapsedTime(&span, c->start, c->end);
    bc_release(cb);
    if (r != 0) return bc_fail_cu(r, "command buffer failed");
    // The span is measured on its own, because a float of milliseconds since the epoch is too coarse.
    *t0 = q->epoch_ns + (uint64_t)((double)since_epoch * 1e6);
    *t1 = *t0 + (uint64_t)((double)span * 1e6);
    return 0;
}

void bc_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case BC_DEV: bc_dev_unref(p); return;
        case BC_QUEUE: {
            bc_queue *q = p;
            cu.cuCtxSetCurrent(q->dev->ctx);
            for (int i = 0; i < BC_GRAPHS; i++) bc_graph_drop(&q->graphs[i]);
            if (q->epoch) cu.cuEventDestroy(q->epoch);
            if (q->stream) cu.cuStreamDestroy(q->stream);
            bc_dev_unref(q->dev);
            break;
        }
        case BC_BUF: {
            bc_buf *b = p;
            cu.cuCtxSetCurrent(b->dev->ctx);
            cu.cuMemFree(b->ptr);
            if (b->map) bc_unmap(b->map, b->len);
            atomic_fetch_sub(&b->dev->allocated, b->len);
            bc_dev_unref(b->dev);
            break;
        }
        case BC_LIB: bc_lib_unref(p); return;
        case BC_PIPE: bc_lib_unref(((bc_pipe *)p)->lib); break;
        case BC_CB: {
            bc_cb *c = p;
            cu.cuCtxSetCurrent(c->queue->dev->ctx);
            if (c->start) cu.cuEventDestroy(c->start);
            if (c->end) cu.cuEventDestroy(c->end);
            free(c->list.nodes);
            break;
        }
        default: break;
    }
    free(p);
}
