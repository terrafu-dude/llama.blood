// Vulkan 1.3 compute bridge implementing metal_bridge.h (bc_*) on Linux.
// Loads libvulkan.so.1 via dlopen and uses VK_KHR_buffer_device_address + push constants
// so large GGUF files (15 GB+) work without descriptor pools or 4 GiB storage limits.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#include "vk_min.h"
#include "metal_bridge.h"

#include "kernels/vulkan/kernels_spv.h"

static _Thread_local char g_err[2048];

static int32_t bc_fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
    return -1;
}

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(g_err);
    if (n > len) n = len;
    if (n) memcpy(buf, g_err, n);
    return (uint64_t)n;
}

enum {
    BC_DEV = 0x564B4456u, BC_QUEUE = 0x564B5155u, BC_BUF = 0x564B4246u, BC_LIB = 0x564B4C42u,
    BC_PIPE = 0x564B5050u, BC_CB = 0x564B4342u, BC_ENC = 0x564B454Eu, BC_RES = 0x564B5253u,
};
#define BC_MAX_SLOTS 10
#define BC_MAX_U32S  16

#define VK_DEV_FNS(X) \
    X(destroyDevice, "vkDestroyDevice", PFN_vkDestroyDevice) \
    X(getDeviceQueue, "vkGetDeviceQueue", PFN_vkGetDeviceQueue) \
    X(createCommandPool, "vkCreateCommandPool", PFN_vkCreateCommandPool) \
    X(destroyCommandPool, "vkDestroyCommandPool", PFN_vkDestroyCommandPool) \
    X(createPipelineCache, "vkCreatePipelineCache", PFN_vkCreatePipelineCache) \
    X(destroyPipelineCache, "vkDestroyPipelineCache", PFN_vkDestroyPipelineCache) \
    X(createBuffer, "vkCreateBuffer", PFN_vkCreateBuffer) \
    X(destroyBuffer, "vkDestroyBuffer", PFN_vkDestroyBuffer) \
    X(getBufferMemReq, "vkGetBufferMemoryRequirements", PFN_vkGetBufferMemoryRequirements) \
    X(allocateMemory, "vkAllocateMemory", PFN_vkAllocateMemory) \
    X(freeMemory, "vkFreeMemory", PFN_vkFreeMemory) \
    X(bindBufferMemory, "vkBindBufferMemory", PFN_vkBindBufferMemory) \
    X(mapMemory, "vkMapMemory", PFN_vkMapMemory) \
    X(unmapMemory, "vkUnmapMemory", PFN_vkUnmapMemory) \
    X(getBufferDeviceAddress, "vkGetBufferDeviceAddress", PFN_vkGetBufferDeviceAddress) \
    X(createShaderModule, "vkCreateShaderModule", PFN_vkCreateShaderModule) \
    X(destroyShaderModule, "vkDestroyShaderModule", PFN_vkDestroyShaderModule) \
    X(createPipelineLayout, "vkCreatePipelineLayout", PFN_vkCreatePipelineLayout) \
    X(destroyPipelineLayout, "vkDestroyPipelineLayout", PFN_vkDestroyPipelineLayout) \
    X(createComputePipelines, "vkCreateComputePipelines", PFN_vkCreateComputePipelines) \
    X(destroyPipeline, "vkDestroyPipeline", PFN_vkDestroyPipeline) \
    X(allocateCommandBuffers, "vkAllocateCommandBuffers", PFN_vkAllocateCommandBuffers) \
    X(freeCommandBuffers, "vkFreeCommandBuffers", PFN_vkFreeCommandBuffers) \
    X(beginCommandBuffer, "vkBeginCommandBuffer", PFN_vkBeginCommandBuffer) \
    X(endCommandBuffer, "vkEndCommandBuffer", PFN_vkEndCommandBuffer) \
    X(resetCommandBuffer, "vkResetCommandBuffer", PFN_vkResetCommandBuffer) \
    X(cmdBindPipeline, "vkCmdBindPipeline", PFN_vkCmdBindPipeline) \
    X(cmdPushConstants, "vkCmdPushConstants", PFN_vkCmdPushConstants) \
    X(cmdDispatch, "vkCmdDispatch", PFN_vkCmdDispatch) \
    X(cmdPipelineBarrier, "vkCmdPipelineBarrier", PFN_vkCmdPipelineBarrier) \
    X(cmdResetQueryPool, "vkCmdResetQueryPool", PFN_vkCmdResetQueryPool) \
    X(cmdWriteTimestamp, "vkCmdWriteTimestamp", PFN_vkCmdWriteTimestamp) \
    X(createQueryPool, "vkCreateQueryPool", PFN_vkCreateQueryPool) \
    X(destroyQueryPool, "vkDestroyQueryPool", PFN_vkDestroyQueryPool) \
    X(getQueryPoolResults, "vkGetQueryPoolResults", PFN_vkGetQueryPoolResults) \
    X(createFence, "vkCreateFence", PFN_vkCreateFence) \
    X(destroyFence, "vkDestroyFence", PFN_vkDestroyFence) \
    X(resetFences, "vkResetFences", PFN_vkResetFences) \
    X(waitForFences, "vkWaitForFences", PFN_vkWaitForFences) \
    X(queueSubmit, "vkQueueSubmit", PFN_vkQueueSubmit) \
    X(deviceWaitIdle, "vkDeviceWaitIdle", PFN_vkDeviceWaitIdle)

typedef struct bc_dev {
    uint32_t tag;
    atomic_uint refs;
    void *dl;
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    uint32_t q_family, min_sg, max_sg, max_wg_size_x, max_wg_invocations, max_shared_mem;
    VkQueue queue;
    VkCommandPool pool;
    VkPipelineCache pcache;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint64_t max_buf_size, working_set;
    double ts_period_ns;
    bool has_timestamps, has_sg_ctrl, has_coopmat, cached_in_use;
    atomic_uint_fast64_t allocated;
    pthread_mutex_t queue_mu;
    VkCommandBuffer cached_cmd;
    VkFence cached_fence;
    VkQueryPool cached_qpool;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyInstance destroyInstance;
    #define DECL_FN(f, sym, ty) ty f;
    VK_DEV_FNS(DECL_FN)
    #undef DECL_FN
} bc_dev;

typedef struct { uint32_t tag; bc_dev *dev; } bc_queue;
typedef struct { uint32_t tag; bc_dev *dev; VkBuffer buf; VkDeviceMemory mem; void *mapped; uint64_t bda, len; } bc_buf;
typedef struct { uint32_t tag; atomic_uint refs; bc_dev *dev; VkPipelineLayout layout; VkShaderModule *modules; size_t n_modules; } bc_lib;
typedef struct { uint32_t tag; bc_lib *lib; VkPipeline pipe; const char *sig; uint32_t local_x, gx_div; } bc_pipe;
typedef struct { uint32_t tag; bc_queue *queue; VkCommandBuffer cmd; VkFence fence; VkQueryPool qpool; uint64_t host_t0; bool pooled; } bc_cb;
typedef struct { bool is_buf, set; uint64_t addr; uint32_t n_u32, u32s[BC_MAX_U32S]; } bc_slot;
typedef struct { uint32_t tag; bc_cb *cb; bc_pipe *pipe; bc_slot slots[BC_MAX_SLOTS]; } bc_enc;
typedef struct { uint32_t tag; } bc_res;

static void *bc_get(uint64_t h, uint32_t tag) {
    if (!h) return NULL;
    void *p = (void *)(uintptr_t)h;
    return (*(uint32_t *)p == tag) ? p : NULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void bc_dev_unref(bc_dev *d) {
    if (atomic_fetch_sub(&d->refs, 1) != 1) return;
    if (d->dev) {
        d->deviceWaitIdle(d->dev);
        if (d->cached_qpool) d->destroyQueryPool(d->dev, d->cached_qpool, NULL);
        if (d->cached_fence) d->destroyFence(d->dev, d->cached_fence, NULL);
        if (d->cached_cmd) d->freeCommandBuffers(d->dev, d->pool, 1, &d->cached_cmd);
        if (d->pcache) d->destroyPipelineCache(d->dev, d->pcache, NULL);
        if (d->pool) d->destroyCommandPool(d->dev, d->pool, NULL);
        d->destroyDevice(d->dev, NULL);
    }
    if (d->inst) d->destroyInstance(d->inst, NULL);
    pthread_mutex_destroy(&d->queue_mu);
    if (d->dl) dlclose(d->dl);
    free(d);
}

static void bc_lib_unref(bc_lib *l) {
    if (atomic_fetch_sub(&l->refs, 1) != 1) return;
    bc_dev *d = l->dev;
    if (l->modules) {
        for (size_t i = 0; i < l->n_modules; i++)
            if (l->modules[i]) d->destroyShaderModule(d->dev, l->modules[i], NULL);
        free(l->modules);
    }
    if (l->layout) d->destroyPipelineLayout(d->dev, l->layout, NULL);
    bc_dev_unref(d);
    free(l);
}

static bool has_dev_ext(bc_dev *d, const char *want) {
    PFN_vkEnumerateDeviceExtensionProperties fn =
        (PFN_vkEnumerateDeviceExtensionProperties)d->gipa(d->inst, "vkEnumerateDeviceExtensionProperties");
    uint32_t ne = 0;
    if (!fn || fn(d->pd, NULL, &ne, NULL) != VK_SUCCESS || ne == 0) return false;
    VkExtensionProperties *exts = calloc(ne, sizeof *exts);
    if (!exts) return false;
    fn(d->pd, NULL, &ne, exts);
    bool ok = false;
    for (uint32_t i = 0; i < ne && !ok; i++) ok = (strcmp(exts[i].extensionName, want) == 0);
    free(exts);
    return ok;
}

static bool has_coopmat(bc_dev *d, PFN_vkGetPhysicalDeviceProperties2 get_props) {
    const char *disabled = getenv("LLAMA_BLOOD_NO_COOPMAT");
    if ((disabled && strcmp(disabled, "1") == 0) || !d->has_sg_ctrl || d->min_sg > 16 || d->max_sg < 16 ||
        !has_dev_ext(d, "VK_KHR_cooperative_matrix")) return false;

    PFN_vkGetPhysicalDeviceFeatures2 get_features = (PFN_vkGetPhysicalDeviceFeatures2)d->gipa(d->inst, "vkGetPhysicalDeviceFeatures2");
    if (!get_features) return false;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_features = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    VkPhysicalDeviceFeatures2 features = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &coop_features };
    get_features(d->pd, &features);
    if (!coop_features.cooperativeMatrix) return false;

    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coop_props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
    VkPhysicalDeviceProperties2 properties = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &coop_props };
    get_props(d->pd, &properties);
    if (!(coop_props.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) return false;

    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)d->gipa(d->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!fn) return false;
    uint32_t n = 0;
    VkResult r = fn(d->pd, &n, NULL);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0) return false;
    VkCooperativeMatrixPropertiesKHR *props = calloc(n, sizeof *props);
    if (!props) return false;
    for (uint32_t i = 0; i < n; i++) props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    r = fn(d->pd, &n, props);
    bool ok = false;
    for (uint32_t i = 0; (r == VK_SUCCESS || r == VK_INCOMPLETE) && i < n && !ok; i++) {
        const VkCooperativeMatrixPropertiesKHR *c = &props[i];
        ok = c->MSize == 8 && c->NSize == 16 && c->KSize == 16 &&
             c->AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c->BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
             c->CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
             c->scope == VK_SCOPE_SUBGROUP_KHR && !c->saturatingAccumulation;
    }
    free(props);
    return ok;
}

static void vk_vis_heap_limits(const VkPhysicalDeviceMemoryProperties *mp, uint64_t *out_max, uint64_t *out_total) {
    const VkFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t vis_heaps = 0;
    uint64_t vis_max = 0, vis_total = 0;
    for (uint32_t t = 0; t < mp->memoryTypeCount && t < 32; t++) {
        if ((mp->memoryTypes[t].propertyFlags & vis) != vis) continue;
        uint32_t h = mp->memoryTypes[t].heapIndex;
        if (h >= mp->memoryHeapCount || h >= 16 || (vis_heaps & (1u << h))) continue;
        vis_heaps |= 1u << h;
        uint64_t sz = mp->memoryHeaps[h].size;
        if (sz > vis_max) vis_max = sz;
        vis_total = (UINT64_MAX - vis_total < sz) ? UINT64_MAX : vis_total + sz;
    }
    *out_max = vis_max;
    *out_total = vis_total;
}

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    bc_dev *d = calloc(1, sizeof *d);
    if (!d) return bc_fail("out of memory");
    d->tag = BC_DEV;
    atomic_init(&d->refs, 1);
    pthread_mutex_init(&d->queue_mu, NULL);

    d->dl = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!d->dl) { bc_dev_unref(d); return bc_fail("cannot load libvulkan.so.1: %s", dlerror()); }
    d->gipa = (PFN_vkGetInstanceProcAddr)dlsym(d->dl, "vkGetInstanceProcAddr");
    PFN_vkCreateInstance createInst = d->gipa ? (PFN_vkCreateInstance)d->gipa(NULL, "vkCreateInstance") : NULL;
    if (!createInst) { bc_dev_unref(d); return bc_fail("missing vkCreateInstance"); }

    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "llama.blood", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkResult r = createInst(&ici, NULL, &d->inst);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreateInstance failed (%d)", (int)r); }

    d->destroyInstance = (PFN_vkDestroyInstance)d->gipa(d->inst, "vkDestroyInstance");
    d->gdpa = (PFN_vkGetDeviceProcAddr)d->gipa(d->inst, "vkGetDeviceProcAddr");
    PFN_vkEnumeratePhysicalDevices enumDev = (PFN_vkEnumeratePhysicalDevices)d->gipa(d->inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties2 getProps2 = (PFN_vkGetPhysicalDeviceProperties2)d->gipa(d->inst, "vkGetPhysicalDeviceProperties2");
    PFN_vkGetPhysicalDeviceMemoryProperties getMem = (PFN_vkGetPhysicalDeviceMemoryProperties)d->gipa(d->inst, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getQ = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)d->gipa(d->inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkCreateDevice createDev = (PFN_vkCreateDevice)d->gipa(d->inst, "vkCreateDevice");

    uint32_t nd = 0;
    enumDev(d->inst, &nd, NULL);
    VkPhysicalDevice pds[16];
    if (nd > 16) nd = 16;
    if (nd == 0 || enumDev(d->inst, &nd, pds) != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("no Vulkan physical devices found"); }

    const char *allow_cpu_env = getenv("LLAMA_BLOOD_VK_ALLOW_CPU");
    bool allow_cpu = allow_cpu_env && strcmp(allow_cpu_env, "1") == 0;
    bool saw_cpu = false;
    int best = -1, best_score = -1;
    uint32_t best_qf = 0;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        getProps2(pds[i], &p2);
        if (p2.properties.apiVersion < VK_API_VERSION_1_3) continue;
        uint32_t nq = 0;
        getQ(pds[i], &nq, NULL);
        VkQueueFamilyProperties qp[16];
        if (nq > 16) nq = 16;
        getQ(pds[i], &nq, qp);
        int qf = -1;
        for (uint32_t q = 0; q < nq && qf < 0; q++)
            if (qp[q].queueFlags & VK_QUEUE_COMPUTE_BIT) qf = (int)q;
        if (qf < 0) continue;
        uint32_t dt = p2.properties.deviceType;
        if (dt == VK_PHYSICAL_DEVICE_TYPE_CPU && !allow_cpu) { saw_cpu = true; continue; }
        int score = (dt == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 3 :
                    (dt == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 2 :
                    (dt == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) ? 1 : 0;
        if (score > best_score) { best = (int)i; best_score = score; best_qf = (uint32_t)qf; }
    }
    if (best < 0) {
        bc_dev_unref(d);
        if (saw_cpu) return bc_fail("no hardware Vulkan 1.3+ compute GPU found (set LLAMA_BLOOD_VK_ALLOW_CPU=1 to allow software Vulkan)");
        return bc_fail("no Vulkan 1.3+ compute device found");
    }
    d->pd = pds[best];
    d->q_family = best_qf;

    VkPhysicalDeviceSubgroupSizeControlProperties ssc = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
    VkPhysicalDeviceMaintenance3Properties m3 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, .pNext = &ssc };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &m3 };
    getProps2(d->pd, &p2);
    d->ts_period_ns = (double)p2.properties.limits.timestampPeriod;
    d->max_wg_size_x = p2.properties.limits.maxComputeWorkGroupSize[0];
    d->max_wg_invocations = p2.properties.limits.maxComputeWorkGroupInvocations;
    d->max_shared_mem = p2.properties.limits.maxComputeSharedMemorySize;
    d->min_sg = ssc.minSubgroupSize;
    d->max_sg = ssc.maxSubgroupSize;
    d->has_sg_ctrl = (ssc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    d->has_coopmat = has_coopmat(d, getProps2);

    uint32_t nq = 0;
    getQ(d->pd, &nq, NULL);
    VkQueueFamilyProperties qp[16];
    if (nq > 16) nq = 16;
    getQ(d->pd, &nq, qp);
    d->has_timestamps = (qp[d->q_family].timestampValidBits > 0 && d->ts_period_ns > 0.0);

    getMem(d->pd, &d->mem_props);
    uint64_t vis_max = 0, vis_total = 0;
    vk_vis_heap_limits(&d->mem_props, &vis_max, &vis_total);
    d->working_set = vis_total;
    d->max_buf_size = (m3.maxMemoryAllocationSize && m3.maxMemoryAllocationSize < vis_max) ? m3.maxMemoryAllocationSize : vis_max;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = d->q_family, .queueCount = 1, .pQueuePriorities = &prio };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = d->has_coopmat ? &fcm : NULL,
        .subgroupSizeControl = d->has_sg_ctrl ? VK_TRUE : VK_FALSE, .computeFullSubgroups = d->has_sg_ctrl ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13,
        .storageBuffer8BitAccess = VK_TRUE, .shaderFloat16 = VK_TRUE, .shaderInt8 = VK_TRUE, .scalarBlockLayout = VK_TRUE, .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures feats = { .shaderInt64 = VK_TRUE, .shaderInt16 = VK_TRUE };
    const char *dev_exts[1] = { "VK_KHR_cooperative_matrix" };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = d->has_coopmat ? 1u : 0u, .ppEnabledExtensionNames = d->has_coopmat ? dev_exts : NULL,
        .pEnabledFeatures = &feats,
    };
    if ((r = createDev(d->pd, &dci, NULL, &d->dev)) != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreateDevice failed (%d)", (int)r); }

    #define LOAD_FN(f, sym, ty) if (!(d->f = (ty)d->gdpa(d->dev, sym))) { bc_dev_unref(d); return bc_fail("Vulkan: missing %s", sym); }
    VK_DEV_FNS(LOAD_FN)
    #undef LOAD_FN

    d->getDeviceQueue(d->dev, d->q_family, 0, &d->queue);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = d->q_family };
    if ((r = d->createCommandPool(d->dev, &cpci, NULL, &d->pool)) != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreateCommandPool failed (%d)", (int)r); }
    VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    if ((r = d->createPipelineCache(d->dev, &pcci, NULL, &d->pcache)) != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreatePipelineCache failed (%d)", (int)r); }

    bc_queue *q = calloc(1, sizeof *q);
    if (!q) { bc_dev_unref(d); return bc_fail("out of memory"); }
    *q = (bc_queue){ .tag = BC_QUEUE, .dev = d };
    atomic_fetch_add(&d->refs, 1);
    *out_dev = (uint64_t)(uintptr_t)d;
    *out_queue = (uint64_t)(uintptr_t)q;
    return 0;
}

uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return 0;
    if (what == 0) return d->max_buf_size;
    if (what == 1) return d->working_set;
    if (what == 2) return atomic_load(&d->allocated);
    if (what == 5) return (uint64_t)sysconf(_SC_PAGESIZE);
    if (what == 6) return 1;
    return 0;
}

static void push_mem_tier(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, uint64_t size,
                          VkFlags req, VkFlags forbid, uint32_t *seen, uint32_t *cands, uint32_t *n_cands) {
    for (uint32_t i = 0; i < mp->memoryTypeCount && i < 32; i++) {
        uint32_t mask = 1u << i;
        if (!(bits & mask) || (*seen & mask)) continue;
        VkFlags pf = mp->memoryTypes[i].propertyFlags;
        if ((pf & req) != req || (pf & forbid)) continue;
        uint32_t h = mp->memoryTypes[i].heapIndex;
        if (h >= mp->memoryHeapCount || h >= 16 || mp->memoryHeaps[h].size < size) continue;
        *seen |= mask;
        cands[(*n_cands)++] = i;
    }
}

int32_t bc_upload_range(uint64_t dst, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len) {
    (void)dst; (void)dst_off; (void)path; (void)path_len; (void)file_off; (void)len;
    return bc_fail("Inkling 2 models need an NVIDIA GPU");
}

static int32_t bc_alloc_buf(bc_dev *d, uint64_t len, bool zero_init, bc_buf **out) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = len > 0 ? len : 16, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VkResult r = d->createBuffer(d->dev, &bci, NULL, &buf);
    if (r != VK_SUCCESS) return bc_fail("vkCreateBuffer(%llu) failed (%d)", (unsigned long long)len, (int)r);

    VkMemoryRequirements mr;
    d->getBufferMemReq(d->dev, buf, &mr);
    const VkFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkFlags dl_vis = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vis;
    const char *pref = getenv("LLAMA_BLOOD_VK_MEM");
    bool prefer_wc = !(pref && strcmp(pref, "cached") == 0) && len >= (1ULL << 20);
    uint32_t seen = 0, cands[32], n_cands = 0;
    // Prefer uncached WC for large UMA/ReBAR buffers to avoid CPU cache snooping on GPU reads,
    // and fall back across eligible heaps when a small host-visible VRAM heap cannot fit the buffer.
    if (prefer_wc) push_mem_tier(&d->mem_props, mr.memoryTypeBits, mr.size, dl_vis, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &seen, cands, &n_cands);
    push_mem_tier(&d->mem_props, mr.memoryTypeBits, mr.size, dl_vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0, &seen, cands, &n_cands);
    push_mem_tier(&d->mem_props, mr.memoryTypeBits, mr.size, dl_vis, 0, &seen, cands, &n_cands);
    if (prefer_wc) push_mem_tier(&d->mem_props, mr.memoryTypeBits, mr.size, vis, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &seen, cands, &n_cands);
    push_mem_tier(&d->mem_props, mr.memoryTypeBits, mr.size, vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0, &seen, cands, &n_cands);
    push_mem_tier(&d->mem_props, mr.memoryTypeBits, mr.size, vis, 0, &seen, cands, &n_cands);
    if (n_cands == 0) {
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("no host-visible Vulkan memory for %llu bytes", (unsigned long long)len);
    }

    VkMemoryAllocateFlagsInfo afi = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *mapped = NULL;
    VkResult last_err = VK_SUCCESS;
    for (uint32_t ci = 0; ci < n_cands; ci++) {
        VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &afi, .allocationSize = mr.size, .memoryTypeIndex = cands[ci] };
        VkDeviceMemory try_mem = VK_NULL_HANDLE;
        if ((last_err = d->allocateMemory(d->dev, &mai, NULL, &try_mem)) != VK_SUCCESS) continue;
        void *try_map = NULL;
        if ((last_err = d->mapMemory(d->dev, try_mem, 0, VK_WHOLE_SIZE, 0, &try_map)) != VK_SUCCESS) {
            d->freeMemory(d->dev, try_mem, NULL);
            continue;
        }
        mem = try_mem;
        mapped = try_map;
        break;
    }
    if (!mem) {
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkAllocateMemory(%llu) failed (%d)", (unsigned long long)mr.size, (int)last_err);
    }
    if ((r = d->bindBufferMemory(d->dev, buf, mem, 0)) != VK_SUCCESS) {
        d->unmapMemory(d->dev, mem);
        d->freeMemory(d->dev, mem, NULL);
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkBindBufferMemory failed (%d)", (int)r);
    }
    if (zero_init && len > 0) memset(mapped, 0, len);

    VkBufferDeviceAddressInfo bdai = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf };
    bc_buf *b = calloc(1, sizeof *b);
    if (!b) { d->unmapMemory(d->dev, mem); d->freeMemory(d->dev, mem, NULL); d->destroyBuffer(d->dev, buf, NULL); return bc_fail("out of memory"); }
    *b = (bc_buf){ .tag = BC_BUF, .dev = d, .buf = buf, .mem = mem, .mapped = mapped, .bda = d->getBufferDeviceAddress(d->dev, &bdai), .len = len };
    atomic_fetch_add(&d->refs, 1);
    atomic_fetch_add(&d->allocated, len);
    *out = b;
    return 0;
}

int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    bc_dev *d = bc_get(dev, BC_DEV);
    bc_buf *b = NULL;
    if (!d) return bc_fail("invalid device handle");
    if (bc_alloc_buf(d, len, true, &b) != 0) return -1;
    *out_buf = (uint64_t)(uintptr_t)b;
    return 0;
}

typedef struct { int fd, err; uint8_t *dst; uint64_t start, end; } pread_job;
static void *pread_worker(void *arg) {
    pread_job *j = arg;
    for (uint64_t off = j->start; off < j->end; ) {
        uint64_t chunk = j->end - off;
        if (chunk > (32ULL << 20)) chunk = 32ULL << 20;
        ssize_t n = pread(j->fd, j->dst + off, chunk, (off_t)off);
        if (n < 0) { if (errno == EINTR) continue; j->err = errno; return NULL; }
        if (n == 0) { j->err = EIO; return NULL; }
        off += (uint64_t)n;
    }
    return NULL;
}

static char *dup_cstr(const uint8_t *s, size_t n) {
    char *p = malloc(n + 1);
    if (p) { memcpy(p, s, n); p[n] = '\0'; }
    return p;
}

int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("invalid device handle");
    char *cpath = dup_cstr(path, path_len);
    if (!cpath) return bc_fail("out of memory");
    int fd = open(cpath, O_RDONLY);
    int oerr = errno;
    free(cpath);
    if (fd < 0) return bc_fail("cannot open %.*s: %s", (int)path_len, (const char *)path, strerror(oerr));

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int err = errno;
        close(fd);
        return bc_fail("cannot stat model file: %s", strerror(err));
    }
    if (st.st_size <= 0) { close(fd); return bc_fail("empty model file"); }
    uint64_t flen = (uint64_t)st.st_size;
    bc_buf *b = NULL;
    if (bc_alloc_buf(d, flen, false, &b) != 0) { close(fd); return -1; }

    int nt = (flen >= (256ULL << 20)) ? 4 : 1;
    pread_job jobs[4] = {0};
    pthread_t tids[4];
    bool started[4] = {0};
    uint64_t slice = (flen + (uint64_t)nt - 1) / (uint64_t)nt;
    for (int i = 0; i < nt; i++) {
        uint64_t s = (uint64_t)i * slice, e = s + slice;
        if (s > flen) s = flen;
        if (e > flen) e = flen;
        jobs[i] = (pread_job){ .fd = fd, .dst = b->mapped, .start = s, .end = e };
        started[i] = nt > 1 && pthread_create(&tids[i], NULL, pread_worker, &jobs[i]) == 0;
        if (!started[i]) pread_worker(&jobs[i]);
    }
    int rerr = 0;
    for (int i = 0; i < nt; i++) {
        if (started[i]) pthread_join(tids[i], NULL);
        if (jobs[i].err && !rerr) rerr = jobs[i].err;
    }
    close(fd);
    if (rerr) { bc_release((uint64_t)(uintptr_t)b); return bc_fail("reading model file failed: %s", strerror(rerr)); }
    *out_buf = (uint64_t)(uintptr_t)b;
    *out_file_len = flen;
    return 0;
}

int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b || off > b->len || len > b->len - off) return bc_fail("buffer write out of range");
    if (len) memcpy((uint8_t *)b->mapped + off, src, len);
    return 0;
}

int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b || off > b->len || len > b->len - off) return bc_fail("buffer read out of range");
    if (len) memcpy(dst, (const uint8_t *)b->mapped + off, len);
    return 0;
}

int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    bc_buf *db = bc_get(dst, BC_BUF), *sb = bc_get(src, BC_BUF);
    if (!db || !sb) return bc_fail("buffer copy without a buffer");
    if (doff > db->len || len > db->len - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > sb->len || len > sb->len - soff) return bc_fail("buffer copy out of range of the source");
    if (len) memmove((uint8_t *)db->mapped + doff, (const uint8_t *)sb->mapped + soff, len);
    return 0;
}

int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    char *cpath = dup_cstr(path, path_len);
    if (!cpath) return bc_fail("out of memory");
    struct statvfs v;
    int r = statvfs(cpath, &v), e = errno;
    free(cpath);
    if (r != 0) return bc_fail("statvfs failed: %s", strerror(e));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
    return 0;
}

static bool is_coopmat_module(const char *name) {
    return strncmp(name, "mul_mm_pre_coop_", 16) == 0 || strncmp(name, "mul_mm_dec_coop_", 16) == 0;
}

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("invalid device handle");
    bc_lib *l = calloc(1, sizeof *l);
    if (!l) return bc_fail("out of memory");
    *l = (bc_lib){ .tag = BC_LIB, .dev = d };
    atomic_init(&l->refs, 1);
    atomic_fetch_add(&d->refs, 1);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 128 };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkResult r = d->createPipelineLayout(d->dev, &plci, NULL, &l->layout);
    if (r != VK_SUCCESS) { bc_lib_unref(l); return bc_fail("vkCreatePipelineLayout failed (%d)", (int)r); }

    l->n_modules = bc_spv_count;
    l->modules = calloc(l->n_modules, sizeof *l->modules);
    if (!l->modules) { bc_lib_unref(l); return bc_fail("out of memory"); }
    for (size_t i = 0; i < bc_spv_count; i++) {
        if (!d->has_coopmat && is_coopmat_module(bc_spv_table[i].name)) continue;
        VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bc_spv_table[i].bytes, .pCode = bc_spv_table[i].words };
        if ((r = d->createShaderModule(d->dev, &smci, NULL, &l->modules[i])) != VK_SUCCESS) {
            bc_lib_unref(l);
            return bc_fail("vkCreateShaderModule(%s) failed (%d)", bc_spv_table[i].name, (int)r);
        }
    }
    *out_lib = (uint64_t)(uintptr_t)l;
    return 0;
}

static int find_spv(const char *name) {
    for (size_t i = 0; i < bc_spv_count; i++)
        if (strcmp(bc_spv_table[i].name, name) == 0) return (int)i;
    return -1;
}

// Push-constant slots: 'p'=ptr, 'o'=optional ptr, '1'..'9'=N u32s, 'A'=8 or 9 attention words.
static const struct { const char *name, *sig; uint32_t lx; } k_fixed[] = {
    { "rms_norm", "pop3", 256 }, { "swiglu", "ppp3", 256 }, { "add", "ppp3", 256 },
    { "add_rms_norm", "pppp3", 256 }, { "rope_q", "pppp4", 64 }, { "rope_q_split", "pppp4", 64 },
    { "kv_store", "ppppppp41", 64 }, { "kv_store_split", "ppppppp41", 64 }, { "argmax", "pp3", 256 },
    { "kv_store_nope", "ppppppp41", 64 }, { "sigmoid_mul", "ppp3", 256 }, { "logit_softcap", "p3", 256 },
    { "tap_copy", "pp4", 256 }, { "dflash_conv", "pppp4", 256 },
    { "topk16", "ppp3", 256 }, { "dflash_select", "pppppp5", 256 },
};

int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    bc_dev *d = bc_get(dev, BC_DEV);
    bc_lib *l = bc_get(lib, BC_LIB);
    if (!d || !l || name_len == 0 || name_len >= 128) return bc_fail("invalid pipeline arguments");

    char kname[128], mod_buf[128 + sizeof "_coop"];
    memcpy(kname, name, name_len);
    kname[name_len] = '\0';

    uint32_t cvals[5] = { 1, 32, 8, 128, 512 }, spec_data[8], n_spec = 0, local_x = 256, gx_div = 1;
    uint64_t shared_bytes = 0;
    for (size_t i = 0; i < n_consts && i < 5; i++) cvals[i] = consts[i];
    VkSpecializationMapEntry spec_map[8];
    const char *mod_name = kname, *sig = NULL;
    #define ADD_SPEC(id, val) do { spec_map[n_spec] = (VkSpecializationMapEntry){ (id), n_spec * 4u, 4u }; spec_data[n_spec++] = (val); } while (0)

    for (size_t i = 0; i < sizeof k_fixed / sizeof k_fixed[0]; i++) {
        if (strcmp(kname, k_fixed[i].name) == 0) { sig = k_fixed[i].sig; local_x = k_fixed[i].lx; break; }
    }
    if (!sig && strncmp(kname, "embed_", 6) == 0) {
        sig = "ppp3";
    } else if (!sig && strncmp(kname, "mul_mm_pre_", 11) == 0) {
        sig = "ppp4";
        if (d->has_coopmat) { snprintf(mod_buf, sizeof mod_buf, "mul_mm_pre_coop_%s", kname + 11); mod_name = mod_buf; }
    } else if (!sig && strncmp(kname, "mul_mm_dec_", 11) == 0) {
        const char *rpos = strstr(kname, "_r");
        if (!rpos) return bc_fail("bad matmul_dec kernel name: %s", kname);
        size_t plen = (size_t)(rpos - kname);
        memcpy(mod_buf, kname, plen); mod_buf[plen] = '\0'; mod_name = mod_buf;
        uint32_t m_rows = (uint32_t)strtoul(rpos + 2, NULL, 10);
        if (d->has_coopmat && (strcmp(kname, "mul_mm_dec_q4_K_r8") == 0 || strcmp(kname, "mul_mm_dec_q4_K_r16") == 0)) {
            mod_name = (m_rows == 16) ? "mul_mm_dec_coop_q4_K_r16" : "mul_mm_dec_coop_q4_K_r8";
            local_x = (m_rows == 16) ? 128 : 64;
            gx_div = 2;
        } else {
            bool is_q4_01 = (strcmp(mod_name, "mul_mm_dec_q4_0") == 0 || strcmp(mod_name, "mul_mm_dec_q4_1") == 0);
            uint32_t out_tile = (m_rows == 16) ? 32u : 16u;
            uint32_t threads = (m_rows == 1) ? 128u : ((m_rows == 16 || !is_q4_01) ? 256u : 512u);
            ADD_SPEC(0, threads); ADD_SPEC(1, m_rows); ADD_SPEC(2, out_tile); ADD_SPEC(3, threads / out_tile);
            local_x = threads;
        }
        sig = "ppp4";
    } else if (!sig && strncmp(kname, "attn_", 5) == 0) {
        uint32_t b_arg = 1, r_gqa = 1, dim = cvals[3];
        for (uint32_t i = 0; i < 5; i++) ADD_SPEC(i, cvals[i]);
        if (sscanf(kname, "attn_prefix_b%u_r%u_d%u", &b_arg, &r_gqa, &dim) == 3) {
            mod_name = "attn_prefix"; ADD_SPEC(5, dim); ADD_SPEC(6, b_arg); local_x = dim; sig = "pppppAp";
            shared_bytes = 8ULL * local_x * sizeof(float);
        } else if (sscanf(kname, "attn_tail_b%u_r%u_d%u", &b_arg, &r_gqa, &dim) == 3) {
            mod_name = "attn_tail"; ADD_SPEC(5, dim); local_x = dim; sig = "pppppAp";
            shared_bytes = 8ULL * local_x * sizeof(float);
        } else if (sscanf(kname, "attn_prefill_dflash_r%u_d%u", &r_gqa, &dim) == 2) {
            mod_name = "attn_prefill_dflash"; ADD_SPEC(5, dim); local_x = dim; sig = "ppppA1";
            shared_bytes = 8ULL * local_x * sizeof(float);
        } else if (sscanf(kname, "attn_prefill_r%u_d%u", &r_gqa, &dim) == 2) {
            mod_name = "attn_prefill"; ADD_SPEC(5, dim); local_x = dim; sig = "ppppA1";
            shared_bytes = 8ULL * local_x * sizeof(float);
        } else if (strcmp(kname, "attn_merge") == 0) {
            uint32_t lx = dim / 4u;
            ADD_SPEC(5, lx); local_x = lx; sig = "pppA";
        } else return bc_fail("unknown attn kernel: %s", kname);
        if (dim == 0 || (dim & 3u) != 0 || dim != cvals[3])
            return bc_fail("unsupported Vulkan attention head_dim %u (shape %u)", dim, cvals[3]);
    }
    #undef ADD_SPEC
    if (!sig) return bc_fail("unknown Vulkan kernel: %s", kname);
    if (local_x == 0 || (d->max_wg_size_x && local_x > d->max_wg_size_x) ||
        (d->max_wg_invocations && local_x > d->max_wg_invocations))
        return bc_fail("Vulkan kernel %s workgroup size %u exceeds device limit (%u/%u)",
                       kname, local_x, d->max_wg_size_x, d->max_wg_invocations);
    if (shared_bytes && d->max_shared_mem && shared_bytes > d->max_shared_mem)
        return bc_fail("Vulkan kernel %s shared memory %llu exceeds device limit %u",
                       kname, (unsigned long long)shared_bytes, d->max_shared_mem);

    int idx = find_spv(mod_name);
    if (idx < 0) return bc_fail("missing SPIR-V module for %s (%s)", kname, mod_name);

    VkSpecializationInfo sinfo = { .mapEntryCount = n_spec, .pMapEntries = spec_map, .dataSize = n_spec * 4u, .pData = spec_data };
    bool sg16 = is_coopmat_module(mod_name);
    bool sg32 = !sg16 && (strcmp(kname, "mul_mm_dec_q4_K_r1") == 0 || strcmp(kname, "mul_mm_dec_q4_K_r8") == 0) &&
                d->has_sg_ctrl && d->min_sg <= 32 && d->max_sg >= 32;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = sg16 ? 16u : 32u,
    };
    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = l->layout,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = (sg16 || sg32) ? &rss : NULL,
            .flags = (sg16 || sg32) ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = l->modules[idx], .pName = "main",
            .pSpecializationInfo = n_spec ? &sinfo : NULL,
        },
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = d->createComputePipelines(d->dev, d->pcache, 1, &pci, NULL, &pipe);
    if (r != VK_SUCCESS) return bc_fail("vkCreateComputePipelines(%s) failed (%d)", kname, (int)r);

    bc_pipe *p = calloc(1, sizeof *p);
    if (!p) { d->destroyPipeline(d->dev, pipe, NULL); return bc_fail("out of memory"); }
    *p = (bc_pipe){ .tag = BC_PIPE, .lib = l, .pipe = pipe, .sig = sig, .local_x = local_x, .gx_div = gx_div };
    atomic_fetch_add(&l->refs, 1);
    *out_pipe = (uint64_t)(uintptr_t)p;
    return 0;
}

uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    if (!bc_get(pipe, BC_PIPE)) return 0;
    return (what == 0) ? 1024 : (what == 1 ? 32 : 0);
}

int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    bc_res *r = calloc(1, sizeof *r);
    if (!r) return bc_fail("out of memory");
    r->tag = BC_RES;
    *out_set = (uint64_t)(uintptr_t)r;
    return 0;
}

static VkResult alloc_cb_objs(bc_dev *d, VkCommandBuffer *cmd, VkFence *fence, VkQueryPool *qp) {
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = d->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkResult r = d->allocateCommandBuffers(d->dev, &cbai, cmd);
    if (r != VK_SUCCESS) return r;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if ((r = d->createFence(d->dev, &fci, NULL, fence)) != VK_SUCCESS) {
        d->freeCommandBuffers(d->dev, d->pool, 1, cmd); *cmd = VK_NULL_HANDLE; return r;
    }
    *qp = VK_NULL_HANDLE;
    if (d->has_timestamps) {
        VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
        if (d->createQueryPool(d->dev, &qpci, NULL, qp) != VK_SUCCESS) *qp = VK_NULL_HANDLE;
    }
    return VK_SUCCESS;
}

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    bc_queue *q = bc_get(queue, BC_QUEUE);
    if (!q) return bc_fail("invalid queue handle");
    bc_dev *d = q->dev;
    bc_cb *c = calloc(1, sizeof *c);
    bc_enc *e = calloc(1, sizeof *e);
    if (!c || !e) { free(c); free(e); return bc_fail("out of memory"); }
    *c = (bc_cb){ .tag = BC_CB, .queue = q };
    *e = (bc_enc){ .tag = BC_ENC, .cb = c };

    VkResult r = VK_SUCCESS;
    pthread_mutex_lock(&d->queue_mu);
    if (!d->cached_in_use) {
        if (!d->cached_cmd) alloc_cb_objs(d, &d->cached_cmd, &d->cached_fence, &d->cached_qpool);
        if (d->cached_cmd) {
            d->cached_in_use = true;
            c->cmd = d->cached_cmd; c->fence = d->cached_fence; c->qpool = d->cached_qpool; c->pooled = true;
            d->resetCommandBuffer(c->cmd, 0);
            d->resetFences(d->dev, 1, &c->fence);
        }
    }
    if (!c->pooled) r = alloc_cb_objs(d, &c->cmd, &c->fence, &c->qpool);
    pthread_mutex_unlock(&d->queue_mu);
    if (r != VK_SUCCESS) { free(c); free(e); return bc_fail("alloc command buffer failed (%d)", (int)r); }

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if ((r = d->beginCommandBuffer(c->cmd, &bi)) != VK_SUCCESS) {
        bc_release((uint64_t)(uintptr_t)c); free(e); return bc_fail("vkBeginCommandBuffer failed (%d)", (int)r);
    }
    if (c->qpool) {
        d->cmdResetQueryPool(c->cmd, c->qpool, 0, 2);
        d->cmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qpool, 0);
    }
    *out_cb = (uint64_t)(uintptr_t)c;
    *out_enc = (uint64_t)(uintptr_t)e;
    return 0;
}

int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    bc_enc *e = bc_get(enc, BC_ENC); bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!e || !p) return bc_fail("invalid encoder or pipeline handle");
    e->pipe = p;
    memset(e->slots, 0, sizeof e->slots);
    return 0;
}

int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || index >= BC_MAX_SLOTS) return bc_fail("invalid encoder or slot %u", index);
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b || off > b->len) return bc_fail("invalid buffer or offset at slot %u", index);
    e->slots[index] = (bc_slot){ .is_buf = true, .set = true, .addr = b->bda + off };
    return 0;
}

int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || index >= BC_MAX_SLOTS || n > BC_MAX_U32S) return bc_fail("u32 slot %u (n=%zu) out of range", index, n);
    e->slots[index].is_buf = false; e->slots[index].set = true; e->slots[index].n_u32 = (uint32_t)n;
    if (n) memcpy(e->slots[index].u32s, src, n * 4u);
    return 0;
}

int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) { (void)enc; (void)index; (void)bytes; return 0; }

int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    (void)tx; (void)ty; (void)tz;
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || !e->pipe) return bc_fail("dispatch without encoder or pipeline");
    bc_pipe *p = e->pipe;
    bc_dev *d = p->lib->dev;

    uint8_t pc[128] = {0};
    uint32_t off = 0;
    for (uint32_t i = 0; p->sig[i]; i++) {
        char k = p->sig[i];
        bc_slot bs = e->slots[i];
        if (k == 'p' || k == 'o') {
            if ((k == 'p' && !bs.set) || (bs.set && !bs.is_buf)) return bc_fail("slot %u expects buffer", i);
            uint64_t addr = bs.set ? bs.addr : 0;
            off = (off + 7u) & ~7u;
            memcpy(pc + off, &addr, 8);
            off += 8;
        } else if (k == 'A') {
            if (!bs.set || bs.is_buf || (bs.n_u32 != 8 && bs.n_u32 != 9)) return bc_fail("slot %u expects 8 or 9 attention words", i);
            memcpy(pc + off, bs.u32s, bs.n_u32 * 4u);
            off += 36;  // pc starts zeroed, so legacy encoders get a zero window.
        } else {
            uint32_t cnt = (uint32_t)(k - '0');
            if (!bs.set || bs.is_buf || bs.n_u32 != cnt) return bc_fail("slot %u expects %u u32s, got %u", i, cnt, bs.n_u32);
            memcpy(pc + off, bs.u32s, cnt * 4u);
            off += cnt * 4u;
        }
    }
    d->cmdBindPipeline(e->cb->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    d->cmdPushConstants(e->cb->cmd, p->lib->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, off, pc);
    if (p->gx_div == 0) gx *= 2u;
    else if (p->gx_div > 1) gx = (gx + p->gx_div - 1u) / p->gx_div;
    d->cmdDispatch(e->cb->cmd, gx, gy, gz);
    return 0;
}

int32_t bc_enc_barrier(uint64_t enc) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e) return bc_fail("invalid encoder handle");
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    e->cb->queue->dev->cmdPipelineBarrier(e->cb->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    bc_cb *c = bc_get(cb, BC_CB); bc_enc *e = bc_get(enc, BC_ENC);
    if (!c || !e) return bc_fail("commit without command buffer or encoder");
    free(e);
    bc_dev *d = c->queue->dev;
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT };
    d->cmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (c->qpool) d->cmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qpool, 1);
    VkResult r = d->endCommandBuffer(c->cmd);
    if (r != VK_SUCCESS) return bc_fail("vkEndCommandBuffer failed (%d)", (int)r);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd };
    c->host_t0 = now_ns();
    pthread_mutex_lock(&d->queue_mu);
    r = d->queueSubmit(d->queue, 1, &si, c->fence);
    pthread_mutex_unlock(&d->queue_mu);
    return (r == VK_SUCCESS) ? 0 : bc_fail("vkQueueSubmit failed (%d)", (int)r);
}

int32_t bc_cb_wait(uint64_t cb, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without command buffer");
    bc_dev *d = c->queue->dev;
    VkResult r = d->waitForFences(d->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    uint64_t t0 = c->host_t0, t1 = now_ns(), ts[2] = {0, 0};
    if (r == VK_SUCCESS && c->qpool &&
        d->getQueryPoolResults(d->dev, c->qpool, 0, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
        ts[1] >= ts[0]) {
        t1 = t0 + (uint64_t)((double)(ts[1] - ts[0]) * d->ts_period_ns);
    }
    bc_release(cb);
    if (r != VK_SUCCESS) return bc_fail("vkWaitForFences failed (%d)", (int)r);
    *out_gpu_start_ns = t0;
    *out_gpu_end_ns = t1;
    return 0;
}

void bc_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case BC_DEV: bc_dev_unref(p); return;
        case BC_LIB: bc_lib_unref(p); return;
        case BC_QUEUE: bc_dev_unref(((bc_queue *)p)->dev); break;
        case BC_BUF: {
            bc_buf *b = p; bc_dev *d = b->dev;
            if (b->mapped) d->unmapMemory(d->dev, b->mem);
            if (b->buf) d->destroyBuffer(d->dev, b->buf, NULL);
            if (b->mem) d->freeMemory(d->dev, b->mem, NULL);
            atomic_fetch_sub(&d->allocated, b->len);
            bc_dev_unref(d);
            break;
        }
        case BC_PIPE: {
            bc_pipe *pp = p;
            pp->lib->dev->destroyPipeline(pp->lib->dev->dev, pp->pipe, NULL);
            bc_lib_unref(pp->lib);
            break;
        }
        case BC_CB: {
            bc_cb *c = p; bc_dev *d = c->queue->dev;
            if (c->pooled) { pthread_mutex_lock(&d->queue_mu); d->cached_in_use = false; pthread_mutex_unlock(&d->queue_mu); }
            else {
                if (c->qpool) d->destroyQueryPool(d->dev, c->qpool, NULL);
                if (c->fence) d->destroyFence(d->dev, c->fence, NULL);
                if (c->cmd) { pthread_mutex_lock(&d->queue_mu); d->freeCommandBuffers(d->dev, d->pool, 1, &c->cmd); pthread_mutex_unlock(&d->queue_mu); }
            }
            break;
        }
        default: break;
    }
    free(p);
}
