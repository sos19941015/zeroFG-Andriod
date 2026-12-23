#include "android_vk_session.hpp"

#include <volk.h>

#include <android/log.h>

#include <cstring>
#include <cstdio>
#include <algorithm>
#include <vector>

#include "crash_reporter.hpp"

#define LOG_TAG "lsfg-vk-session"
#define LOGE(...) ::lsfg_android::ring_logf(LOG_TAG, ANDROID_LOG_ERROR, __VA_ARGS__)
#define LOGW(...) ::lsfg_android::ring_logf(LOG_TAG, ANDROID_LOG_WARN,  __VA_ARGS__)
#define LOGI(...) ::lsfg_android::ring_logf(LOG_TAG, ANDROID_LOG_INFO,  __VA_ARGS__)

namespace lsfg_android {

namespace {

// The remaining AHB dependencies are core in Vulkan 1.1.
constexpr const char *kRequiredDeviceExt[] = {
    VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
    VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
};

constexpr const char *kOptionalDeviceExt[] = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
};

// Optional instance extensions for the WSI path. Both are required to present
// on an ANativeWindow via Vulkan. If either is missing at instance level we
// disable the WSI path entirely (hasSwapchain stays false).
constexpr const char *kOptionalInstanceExt[] = {
    VK_KHR_SURFACE_EXTENSION_NAME,
    VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
};

bool has_extension(const std::vector<VkExtensionProperties> &avail, const char *name) {
    for (const auto &e : avail) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

bool has_instance_extension(const std::vector<VkExtensionProperties> &avail, const char *name) {
    for (const auto &e : avail) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

// Build the instance with the WSI extensions when they're available. Falling
// back silently is the right move here — the worst case is we miss the
// swapchain fast path, and the CPU blit still works.
VkInstance make_instance(bool &hasSurfaceExts) {
    hasSurfaceExts = false;
    uint32_t loaderVersion = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&loaderVersion);
    const VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "lsfg-android",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "lsfg-vk",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = std::min(loaderVersion, VK_API_VERSION_1_3),
    };

    uint32_t extCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> avail(extCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, avail.data());

    std::vector<const char *> enabled;
    bool surfaceAll = true;
    for (const char *opt : kOptionalInstanceExt) {
        if (has_instance_extension(avail, opt)) {
            enabled.push_back(opt);
        } else {
            surfaceAll = false;
        }
    }
    hasSurfaceExts = surfaceAll;

    VkInstanceCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
        .enabledExtensionCount = static_cast<uint32_t>(enabled.size()),
        .ppEnabledExtensionNames = enabled.data(),
    };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&info, nullptr, &inst) != VK_SUCCESS) return VK_NULL_HANDLE;
    return inst;
}

VkPhysicalDevice pick_physical_device(VkInstance inst) {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, nullptr);
    if (count == 0) return VK_NULL_HANDLE;
    std::vector<VkPhysicalDevice> devs(count);
    vkEnumeratePhysicalDevices(inst, &count, devs.data());
    // First device is the only one on a typical Android phone. If we ever
    // run on a system with a real discrete + integrated split, prefer the
    // one that exposes all required extensions.
    for (auto d : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(d, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) continue;
        uint32_t extCount = 0;
        vkEnumerateDeviceExtensionProperties(d, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &extCount, exts.data());

        bool ok = true;
        for (const char *req : kRequiredDeviceExt) {
            if (!has_extension(exts, req)) {
                LOGW("%s does not advertise %s", props.deviceName, req);
                ok = false;
            }
        }
        if (ok) return d;
    }
    return VK_NULL_HANDLE;
}

uint32_t find_compute_family(VkPhysicalDevice phys) {
    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> q(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, q.data());
    for (uint32_t i = 0; i < qCount; ++i) {
        if (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) return i;
    }
    return UINT32_MAX;
}

} // namespace

int create_session(VulkanSession &out) {
    if (out.initialized()) return kSessionAlreadyInitialized;

    if (volkInitialize() != VK_SUCCESS) {
        LOGE("volkInitialize failed");
        return kSessionNoVulkan;
    }

    bool hasSurfaceExts = false;
    out.instance = make_instance(hasSurfaceExts);
    if (out.instance == VK_NULL_HANDLE) {
        LOGE("vkCreateInstance failed");
        return kSessionNoVulkan;
    }
    volkLoadInstance(out.instance);

    // Resolve vkCreateAndroidSurfaceKHR against OUR instance and stash the
    // pointer in the session. Two reasons we can't rely on the volk global:
    //   1. On some drivers (observed on Adreno 840 / Vulkan 1.4 and various
    //      Mali firmwares, also HyperOS Adreno builds) volk's normal load
    //      path doesn't populate the symbol even when VK_KHR_android_surface
    //      was accepted by vkCreateInstance — vkGetInstanceProcAddr resolves
    //      it manually.
    //   2. Even if volkLoadInstance loaded it correctly, framegen's
    //      Instance::Instance() will later call volkLoadInstance() against
    //      its own VkInstance (created without surface extensions), which
    //      overwrites the global pointer to NULL. The render loop reads the
    //      pointer at swapchain-creation time, after framegen init, so the
    //      global is unreliable.
    // The render loop reads out.pfnCreateAndroidSurfaceKHR instead.
    if (hasSurfaceExts) {
        out.pfnCreateAndroidSurfaceKHR = reinterpret_cast<PFN_vkCreateAndroidSurfaceKHR>(
            vkGetInstanceProcAddr(out.instance, "vkCreateAndroidSurfaceKHR"));
        out.pfnDestroySurfaceKHR = reinterpret_cast<PFN_vkDestroySurfaceKHR>(
            vkGetInstanceProcAddr(out.instance, "vkDestroySurfaceKHR"));
        out.pfnGetPhysicalDeviceSurfaceCapabilitiesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
            vkGetInstanceProcAddr(out.instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
        out.pfnGetPhysicalDeviceSurfaceFormatsKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(
            vkGetInstanceProcAddr(out.instance, "vkGetPhysicalDeviceSurfaceFormatsKHR"));
        out.pfnGetPhysicalDeviceSurfaceSupportKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceSupportKHR>(
            vkGetInstanceProcAddr(out.instance, "vkGetPhysicalDeviceSurfaceSupportKHR"));

        if (out.pfnCreateAndroidSurfaceKHR != nullptr &&
            out.pfnDestroySurfaceKHR != nullptr &&
            out.pfnGetPhysicalDeviceSurfaceCapabilitiesKHR != nullptr &&
            out.pfnGetPhysicalDeviceSurfaceFormatsKHR != nullptr &&
            out.pfnGetPhysicalDeviceSurfaceSupportKHR != nullptr) {
            LOGI("vkCreateAndroidSurfaceKHR and related WSI functions resolved and cached on session");
        } else {
            LOGW("WSI surface functions unresolvable on this driver — disabling WSI");
            hasSurfaceExts = false;
        }
    }

    out.physicalDevice = pick_physical_device(out.instance);
    if (out.physicalDevice == VK_NULL_HANDLE) {
        LOGE("No physical device with all required extensions");
        return kSessionMissingExtension;
    }

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(out.physicalDevice, &props);
    out.deviceUuid =
        (static_cast<uint64_t>(props.vendorID) << 32) | props.deviceID;
    LOGI("Using GPU: %s (API %u.%u.%u, vendor=0x%x device=0x%x uuid=0x%llx)",
         props.deviceName,
         VK_VERSION_MAJOR(props.apiVersion),
         VK_VERSION_MINOR(props.apiVersion),
         VK_VERSION_PATCH(props.apiVersion),
         props.vendorID, props.deviceID,
         (unsigned long long)out.deviceUuid);

    out.computeFamilyIdx = find_compute_family(out.physicalDevice);
    if (out.computeFamilyIdx == UINT32_MAX) {
        LOGE("No compute queue family");
        return kSessionNoSuitableGpu;
    }

    // Probe optional extensions and build the final list.
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(out.physicalDevice, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> avail(extCount);
    vkEnumerateDeviceExtensionProperties(out.physicalDevice, nullptr, &extCount, avail.data());

    // Log key extension availability for diagnostics.
    {
        static const char* kDiagExts[] = {
            "VK_KHR_timeline_semaphore",
            "VK_KHR_synchronization2",
            "VK_KHR_vulkan_memory_model",
                    VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
            VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME,
            VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
            VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
            VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        };
        LOGI("Device extension availability (%u total):", extCount);
        for (const char* ext : kDiagExts) {
            LOGI("  [%s] %s", has_extension(avail, ext) ? "Y" : "N", ext);
        }
    }

    std::vector<const char *> enabledExts;
    for (const char *req : kRequiredDeviceExt) enabledExts.push_back(req);
    out.hasQueueFamilyForeign = true;
    bool hasSwapchainDevExt = false;
    for (const char *opt : kOptionalDeviceExt) {
        if (has_extension(avail, opt)) {
            enabledExts.push_back(opt);
            if (std::strcmp(opt, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
                hasSwapchainDevExt = true;
            }
        } else {
            LOGW("Optional extension %s not available", opt);
        }
    }
    out.hasSwapchain = hasSurfaceExts && hasSwapchainDevExt;
    out.hasDisplayTiming = out.hasSwapchain &&
        has_extension(avail, VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
    if (out.hasDisplayTiming) enabledExts.push_back(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);

    bool filterCubicEnabled = false;
    if (has_extension(avail, VK_EXT_FILTER_CUBIC_EXTENSION_NAME)) {
        enabledExts.push_back(VK_EXT_FILTER_CUBIC_EXTENSION_NAME);
        filterCubicEnabled = true;
    } else if (has_extension(avail, VK_IMG_FILTER_CUBIC_EXTENSION_NAME)) {
        enabledExts.push_back(VK_IMG_FILTER_CUBIC_EXTENSION_NAME);
        filterCubicEnabled = true;
    }

    const bool hasKhrGlobalPriority = has_extension(avail, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME);
    const bool hasExtGlobalPriority = !hasKhrGlobalPriority &&
        has_extension(avail, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME);
    out.hasGlobalPriority = hasKhrGlobalPriority || hasExtGlobalPriority;
    if (hasKhrGlobalPriority) enabledExts.push_back(VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME);
    else if (hasExtGlobalPriority) enabledExts.push_back(VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME);

    if (!out.hasSwapchain) {
        LOGW("WSI path disabled (surface=%d, swapchain=%d); falling back to CPU blit for output",
             (int)hasSurfaceExts, (int)hasSwapchainDevExt);
    }

    uint32_t loaderVersion = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&loaderVersion);
    out.apiVersion = std::min({loaderVersion, props.apiVersion, VK_API_VERSION_1_3});

    VkPhysicalDeviceVulkan11Features features11{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features features12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    };
    VkPhysicalDeviceVulkan13Features features13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceFeatures2 supported{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    };
    if (out.apiVersion >= VK_API_VERSION_1_3) {
        supported.pNext = &features11;
        features11.pNext = &features12;
        features12.pNext = &features13;
    } else if (out.apiVersion >= VK_API_VERSION_1_2) {
        supported.pNext = &features11;
        features11.pNext = &features12;
    }
    if (vkGetPhysicalDeviceFeatures2) vkGetPhysicalDeviceFeatures2(out.physicalDevice, &supported);

    VkPhysicalDeviceSubgroupProperties subgroupProps{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceSubgroupSizeControlProperties subgroupSizeProps{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 props2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &subgroupProps,
    };
    if (out.apiVersion >= VK_API_VERSION_1_3) {
        subgroupProps.pNext = &subgroupSizeProps;
    }
    if (vkGetPhysicalDeviceProperties2) vkGetPhysicalDeviceProperties2(out.physicalDevice, &props2);

    VkPhysicalDeviceVulkan11Features enabled11{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .storageBuffer16BitAccess = features11.storageBuffer16BitAccess,
    };
    VkPhysicalDeviceVulkan12Features enabled12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .shaderFloat16 = features12.shaderFloat16,
        .shaderInt8 = features12.shaderInt8,
    };
    VkPhysicalDeviceVulkan13Features enabled13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .subgroupSizeControl = features13.subgroupSizeControl,
        .computeFullSubgroups = features13.computeFullSubgroups,
        .synchronization2 = features13.synchronization2,
        .maintenance4 = features13.maintenance4,
    };
    out.supportsZeroFG = out.apiVersion >= VK_API_VERSION_1_3 &&
        enabled13.synchronization2 && supported.features.shaderStorageImageExtendedFormats;
    VkPhysicalDeviceFeatures enabled{};
    enabled.shaderStorageImageExtendedFormats = supported.features.shaderStorageImageExtendedFormats;

    out.zerofgCaps = {};
    out.zerofgCaps.effective_api_version = out.apiVersion;
    out.zerofgCaps.synchronization2_enabled = enabled13.synchronization2 == VK_TRUE;
    out.zerofgCaps.shader_storage_image_extended_formats_enabled =
        enabled.shaderStorageImageExtendedFormats == VK_TRUE;
    out.zerofgCaps.shader_float16_supported = features12.shaderFloat16 == VK_TRUE;
    out.zerofgCaps.shader_float16_enabled = enabled12.shaderFloat16 == VK_TRUE;
    out.zerofgCaps.shader_int8_supported = features12.shaderInt8 == VK_TRUE;
    out.zerofgCaps.shader_int8_enabled = enabled12.shaderInt8 == VK_TRUE;
    out.zerofgCaps.storage_buffer_16bit_access_supported = features11.storageBuffer16BitAccess == VK_TRUE;
    out.zerofgCaps.storage_buffer_16bit_access_enabled = enabled11.storageBuffer16BitAccess == VK_TRUE;
    out.zerofgCaps.subgroup_size = subgroupProps.subgroupSize;
    out.zerofgCaps.subgroup_supported_stages = subgroupProps.supportedStages;
    out.zerofgCaps.subgroup_supported_operations = subgroupProps.supportedOperations;
    if (out.apiVersion >= VK_API_VERSION_1_3) {
        out.zerofgCaps.subgroup_min_size = subgroupSizeProps.minSubgroupSize;
        out.zerofgCaps.subgroup_max_size = subgroupSizeProps.maxSubgroupSize;
        out.zerofgCaps.max_compute_workgroup_subgroups = subgroupSizeProps.maxComputeWorkgroupSubgroups;
        out.zerofgCaps.required_subgroup_size_stages = subgroupSizeProps.requiredSubgroupSizeStages;
    }
    out.zerofgCaps.subgroup_size_control_supported = features13.subgroupSizeControl == VK_TRUE;
    out.zerofgCaps.subgroup_size_control_enabled = enabled13.subgroupSizeControl == VK_TRUE;
    out.zerofgCaps.compute_full_subgroups_supported = features13.computeFullSubgroups == VK_TRUE;
    out.zerofgCaps.compute_full_subgroups_enabled = enabled13.computeFullSubgroups == VK_TRUE;
    out.zerofgCaps.maintenance4_supported = features13.maintenance4 == VK_TRUE;
    out.zerofgCaps.maintenance4_enabled = enabled13.maintenance4 == VK_TRUE;
    out.zerofgCaps.filter_cubic_supported = filterCubicEnabled;
    out.zerofgCaps.filter_cubic_enabled = filterCubicEnabled;

    void *devPNext = nullptr;
    if (out.apiVersion >= VK_API_VERSION_1_3) {
        enabled11.pNext = &enabled12;
        enabled12.pNext = &enabled13;
        devPNext = &enabled11;
    } else if (out.apiVersion >= VK_API_VERSION_1_2) {
        enabled11.pNext = &enabled12;
        devPNext = &enabled11;
    }

    const float prio = 1.0f;
    VkDeviceQueueGlobalPriorityCreateInfoKHR globalPrioInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
        .globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR,
    };
    VkDeviceQueueCreateInfo qInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .pNext = out.hasGlobalPriority ? &globalPrioInfo : nullptr,
        .queueFamilyIndex = out.computeFamilyIdx,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const VkDeviceCreateInfo devInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = devPNext,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qInfo,
        .enabledExtensionCount = static_cast<uint32_t>(enabledExts.size()),
        .ppEnabledExtensionNames = enabledExts.data(),
        .pEnabledFeatures = &enabled,
    };
    VkResult devRes = vkCreateDevice(out.physicalDevice, &devInfo, nullptr, &out.device);
    if (devRes != VK_SUCCESS && out.hasGlobalPriority) {
        LOGW("vkCreateDevice with HIGH global priority returned %d; retrying with default priority",
             static_cast<int>(devRes));
        qInfo.pNext = nullptr;
        out.hasGlobalPriority = false;
        devRes = vkCreateDevice(out.physicalDevice, &devInfo, nullptr, &out.device);
    }
    if (devRes != VK_SUCCESS) {
        LOGE("vkCreateDevice failed rc=%d", static_cast<int>(devRes));
        return kSessionDeviceCreateFailed;
    }
    // Populate per-device table — these pointers stay valid for our device
    // even after framegen's volkLoadDevice() clobbers the globals.
    volkLoadDeviceTable(&out.fn, out.device);

    out.fn.vkGetDeviceQueue(out.device, out.computeFamilyIdx, 0, &out.computeQueue);

    const VkCommandPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = out.computeFamilyIdx,
    };
    if (out.fn.vkCreateCommandPool(out.device, &poolInfo, nullptr, &out.commandPool) != VK_SUCCESS) {
        LOGE("vkCreateCommandPool failed");
        return kSessionDeviceCreateFailed;
    }

    // Pre-allocate the ring. A single vkAllocateCommandBuffers for all N slots
    // is cheaper than N individual calls, and since the pool has
    // RESET_COMMAND_BUFFER_BIT we can reset each CB independently in
    // acquireCommandRing().
    VkCommandBufferAllocateInfo cbai{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = out.commandPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = kCommandRingSize,
    };
    if (out.fn.vkAllocateCommandBuffers(out.device, &cbai,
            out.ringCommandBuffers.data()) != VK_SUCCESS) {
        LOGE("vkAllocateCommandBuffers(ring) failed");
        return kSessionDeviceCreateFailed;
    }
    for (uint32_t i = 0; i < kCommandRingSize; ++i) {
        const VkFenceCreateInfo fi{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            // Unsignaled: first acquireCommandRing on this slot skips the wait.
        };
        if (out.fn.vkCreateFence(out.device, &fi, nullptr, &out.ringFences[i]) != VK_SUCCESS) {
            LOGE("vkCreateFence(ring %u) failed", i);
            return kSessionDeviceCreateFailed;
        }
        out.ringFenceArmed[i] = false;
    }
    out.ringNext = 0;

    if (out.fn.vkCreateCommandPool(out.device, &poolInfo, nullptr, &out.presentCommandPool) != VK_SUCCESS) {
        LOGE("vkCreateCommandPool(present) failed");
        return kSessionDeviceCreateFailed;
    }
    VkCommandBufferAllocateInfo pcbai{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = out.presentCommandPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = kPresentRingSize,
    };
    if (out.fn.vkAllocateCommandBuffers(out.device, &pcbai,
            out.presentCommandBuffers.data()) != VK_SUCCESS) {
        LOGE("vkAllocateCommandBuffers(present ring) failed");
        return kSessionDeviceCreateFailed;
    }
    for (uint32_t i = 0; i < kPresentRingSize; ++i) {
        const VkFenceCreateInfo fi{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        };
        if (out.fn.vkCreateFence(out.device, &fi, nullptr, &out.presentFences[i]) != VK_SUCCESS) {
            LOGE("vkCreateFence(present ring %u) failed", i);
            return kSessionDeviceCreateFailed;
        }
        out.presentFenceArmed[i] = false;
    }
    out.presentRingNext = 0;

    LOGI("Vulkan session ready (compute family=%u, %zu extensions, ReallyZero=%s, fp16=%d, subgroup=%u, cubic=%d, highPrio=%d, swapchain=%s, displayTiming=%s)",
         out.computeFamilyIdx, enabledExts.size(),
         out.supportsZeroFG ? "yes" : "no",
         (int)out.zerofgCaps.shader_float16_enabled,
         out.zerofgCaps.subgroup_size,
         (int)out.zerofgCaps.filter_cubic_enabled,
         (int)out.hasGlobalPriority,
         out.hasSwapchain ? "yes" : "no",
         out.hasDisplayTiming ? "yes" : "no");
    return kOk;
}

bool acquireCommandRing(VulkanSession &vk, VkCommandBuffer &outCb, VkFence &outFence) {
    if (vk.device == VK_NULL_HANDLE) return false;
    const uint32_t idx = vk.ringNext;
    vk.ringNext = (vk.ringNext + 1) % kCommandRingSize;

    VkFence fence = vk.ringFences[idx];
    VkCommandBuffer cb = vk.ringCommandBuffers[idx];

    // Wait for the previous submission on this slot to retire — only if it
    // was actually armed. First use of each slot skips the wait because the
    // fence starts unsignaled and no previous submit targeted it.
    //
    // Don't proceed past a timeout: vkResetFences on an unsignaled (still
    // pending) fence is undefined behaviour per the Vulkan spec and has been
    // observed to corrupt driver state on Adreno, killing the process on a
    // subsequent submit. Better to fail the acquire and let the caller skip
    // this frame.
    if (vk.ringFenceArmed[idx]) {
        // 500 ms is a generous upper bound: a frame that takes this long on
        // the compute queue is catastrophic and we want to surface it as a
        // warning rather than deadlock forever.
        const VkResult r = vk.fn.vkWaitForFences(vk.device, 1, &fence,
                                                 VK_TRUE, 500ULL * 1'000'000ULL);
        if (r != VK_SUCCESS) {
            LOGW("acquireCommandRing: vkWaitForFences slot=%u returned %d — skipping frame", idx, (int)r);
            return false;
        }
        if (vk.fn.vkResetFences(vk.device, 1, &fence) != VK_SUCCESS) {
            LOGW("acquireCommandRing: vkResetFences slot=%u failed", idx);
            return false;
        }
        vk.ringFenceArmed[idx] = false;
    }

    if (vk.fn.vkResetCommandBuffer(cb, 0) != VK_SUCCESS) {
        LOGW("vkResetCommandBuffer failed on ring slot %u", idx);
        return false;
    }
    outCb = cb;
    outFence = fence;
    return true;
}

bool acquirePresentRing(VulkanSession &vk, VkCommandBuffer &outCb, VkFence &outFence) {
    if (vk.device == VK_NULL_HANDLE) return false;
    const uint32_t idx = vk.presentRingNext;
    vk.presentRingNext = (vk.presentRingNext + 1) % kPresentRingSize;

    VkFence fence = vk.presentFences[idx];
    VkCommandBuffer cb = vk.presentCommandBuffers[idx];

    if (vk.presentFenceArmed[idx]) {
        const VkResult r = vk.fn.vkWaitForFences(vk.device, 1, &fence,
                                                 VK_TRUE, 500ULL * 1'000'000ULL);
        if (r != VK_SUCCESS) {
            LOGW("acquirePresentRing: vkWaitForFences slot=%u returned %d — skipping frame", idx, (int)r);
            return false;
        }
        if (vk.fn.vkResetFences(vk.device, 1, &fence) != VK_SUCCESS) {
            LOGW("acquirePresentRing: vkResetFences slot=%u failed", idx);
            return false;
        }
        vk.presentFenceArmed[idx] = false;
    }

    if (vk.fn.vkResetCommandBuffer(cb, 0) != VK_SUCCESS) {
        LOGW("vkResetCommandBuffer failed on present ring slot %u", idx);
        return false;
    }
    outCb = cb;
    outFence = fence;
    return true;
}

void markPresentFenceArmed(VulkanSession &vk, VkFence fence) {
    for (uint32_t i = 0; i < kPresentRingSize; ++i) {
        if (vk.presentFences[i] == fence) {
            vk.presentFenceArmed[i] = true;
            break;
        }
    }
}

bool submitCommandRing(VulkanSession &vk, VkCommandBuffer cb, VkFence fence) {
    if (vk.device == VK_NULL_HANDLE || cb == VK_NULL_HANDLE) return false;
    const VkSubmitInfo si{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    const VkResult r = vk.fn.vkQueueSubmit(vk.computeQueue, 1, &si, fence);
    if (r != VK_SUCCESS) {
        LOGW("vkQueueSubmit failed rc=%d", (int)r);
        return false;
    }
    // Mark the slot whose fence we just armed. Find it by scanning — ring is
    // tiny (8 slots) so linear search is noise vs the submit cost itself.
    for (uint32_t i = 0; i < kCommandRingSize; ++i) {
        if (vk.ringFences[i] == fence) {
            vk.ringFenceArmed[i] = true;
            break;
        }
    }
    return true;
}

bool waitCommandRing(VulkanSession &vk, VkFence fence) {
    if (vk.device == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) return true;
    // Look up whether this fence is actually armed; if not, the caller is
    // waiting on something that never got submitted (e.g. record failed and
    // no submit happened) — treat as trivially done.
    bool armed = false;
    for (uint32_t i = 0; i < kCommandRingSize; ++i) {
        if (vk.ringFences[i] == fence && vk.ringFenceArmed[i]) {
            armed = true;
            break;
        }
    }
    if (!armed) return true;

    const VkResult r = vk.fn.vkWaitForFences(vk.device, 1, &fence,
                                             VK_TRUE, 500ULL * 1'000'000ULL);
    if (r != VK_SUCCESS) {
        LOGW("waitCommandRing: vkWaitForFences returned %d", (int)r);
        return false;
    }
    return true;
}

void destroy_session(VulkanSession &s) {
    if (s.device != VK_NULL_HANDLE) {
        // Drain any in-flight ring work before freeing fences. Safe even if
        // no CBs were ever submitted: unarmed fences aren't waited on.
        if (s.fn.vkWaitForFences != nullptr) {
            for (uint32_t i = 0; i < kCommandRingSize; ++i) {
                if (s.ringFences[i] != VK_NULL_HANDLE && s.ringFenceArmed[i]) {
                    s.fn.vkWaitForFences(s.device, 1, &s.ringFences[i],
                                         VK_TRUE, 500ULL * 1'000'000ULL);
                    s.ringFenceArmed[i] = false;
                }
            }
            for (uint32_t i = 0; i < kPresentRingSize; ++i) {
                if (s.presentFences[i] != VK_NULL_HANDLE && s.presentFenceArmed[i]) {
                    s.fn.vkWaitForFences(s.device, 1, &s.presentFences[i],
                                         VK_TRUE, 500ULL * 1'000'000ULL);
                    s.presentFenceArmed[i] = false;
                }
            }
        }
        if (s.fn.vkDestroyFence != nullptr) {
            for (uint32_t i = 0; i < kCommandRingSize; ++i) {
                if (s.ringFences[i] != VK_NULL_HANDLE) {
                    s.fn.vkDestroyFence(s.device, s.ringFences[i], nullptr);
                    s.ringFences[i] = VK_NULL_HANDLE;
                }
                s.ringCommandBuffers[i] = VK_NULL_HANDLE; // owned by the pool
            }
            for (uint32_t i = 0; i < kPresentRingSize; ++i) {
                if (s.presentFences[i] != VK_NULL_HANDLE) {
                    s.fn.vkDestroyFence(s.device, s.presentFences[i], nullptr);
                    s.presentFences[i] = VK_NULL_HANDLE;
                }
                s.presentCommandBuffers[i] = VK_NULL_HANDLE;
            }
        }
        if (s.commandPool != VK_NULL_HANDLE && s.fn.vkDestroyCommandPool != nullptr) {
            s.fn.vkDestroyCommandPool(s.device, s.commandPool, nullptr);
            s.commandPool = VK_NULL_HANDLE;
        }
        if (s.presentCommandPool != VK_NULL_HANDLE && s.fn.vkDestroyCommandPool != nullptr) {
            s.fn.vkDestroyCommandPool(s.device, s.presentCommandPool, nullptr);
            s.presentCommandPool = VK_NULL_HANDLE;
        }
        if (s.fn.vkDeviceWaitIdle != nullptr) s.fn.vkDeviceWaitIdle(s.device);
        if (s.fn.vkDestroyDevice != nullptr) {
            s.fn.vkDestroyDevice(s.device, nullptr);
        } else {
            // Fallback to global if our table was never populated.
            vkDestroyDevice(s.device, nullptr);
        }
        s.device = VK_NULL_HANDLE;
    }
    if (s.instance != VK_NULL_HANDLE) {
        vkDestroyInstance(s.instance, nullptr);
        s.instance = VK_NULL_HANDLE;
    }
    s.physicalDevice = VK_NULL_HANDLE;
    s.computeQueue = VK_NULL_HANDLE;
    s.computeFamilyIdx = UINT32_MAX;
    s.deviceUuid = 0;
    s.supportsZeroFG = false;
    s.apiVersion = VK_API_VERSION_1_0;
    s.hasQueueFamilyForeign = false;
    s.hasSwapchain = false;
    s.hasDisplayTiming = false;
    s.hasGlobalPriority = false;
    s.zerofgCaps = {};
    s.ringNext = 0;
    s.ringCommandBuffers.fill(VK_NULL_HANDLE);
    s.ringFences.fill(VK_NULL_HANDLE);
    s.ringFenceArmed.fill(false);
    s.presentRingNext = 0;
    s.presentCommandBuffers.fill(VK_NULL_HANDLE);
    s.presentFences.fill(VK_NULL_HANDLE);
    s.presentFenceArmed.fill(false);
    s.fn = {};
}

namespace {

std::string format_vk_version(uint32_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u",
                  VK_VERSION_MAJOR(v), VK_VERSION_MINOR(v), VK_VERSION_PATCH(v));
    return std::string(buf);
}

std::string build_diag_report(const VulkanDiagnostics &d) {
    std::string out;
    out.reserve(768);
    char hexBuf[96];
    out += "supported=";
    out += d.supportsZeroFG ? "1\n" : "0\n";
    out += "gpu=";
    out += d.gpuName.empty() ? "unknown" : d.gpuName;
    out += "\n";
    std::snprintf(hexBuf, sizeof(hexBuf), "vendor=0x%x device=0x%x driver=0x%x\n",
                  d.vendorId, d.deviceId, d.driverVersion);
    out += hexBuf;
    out += "api_loader=" + format_vk_version(d.loaderApiVersion) + "\n";
    out += "api_device=" + format_vk_version(d.deviceApiVersion) + "\n";
    out += "api_effective=" + format_vk_version(d.effectiveApiVersion) + "\n";
    out += std::string("req_vulkan13=") + (d.effectiveApiVersion >= VK_API_VERSION_1_3 ? "PASS\n" : "FAIL\n");
    out += std::string("req_sync2=") + (d.hasSync2 ? "PASS\n" : "FAIL\n");
    out += std::string("req_ext_storage_fmt=") + (d.hasExtendedStorageFormats ? "PASS\n" : "FAIL\n");
    out += std::string("req_ahb=") + (d.hasAhb ? "PASS\n" : "FAIL\n");
    out += std::string("req_foreign_queue=") + (d.hasQueueFamilyForeign ? "PASS\n" : "FAIL\n");
    out += std::string("req_compute_queue=") + (d.hasComputeQueue ? "PASS\n" : "FAIL\n");
    out += std::string("opt_swapchain=") + (d.hasSwapchain ? "YES\n" : "NO\n");
    out += std::string("opt_display_timing=") + (d.hasDisplayTiming ? "YES\n" : "NO\n");
    out += std::string("opt_fp16=") + (d.hasFp16 ? "YES\n" : "NO\n");
    out += std::string("opt_int8=") + (d.hasInt8 ? "YES\n" : "NO\n");
    out += "opt_subgroup_size=" + std::to_string(d.subgroupSize) + "\n";
    out += std::string("opt_filter_cubic=") + (d.hasFilterCubic ? "YES\n" : "NO\n");
    out += std::string("opt_global_priority=") + (d.hasGlobalPriority ? "YES\n" : "NO\n");
    out += "failure_reason=";
    out += d.failureReason.empty() ? "none" : d.failureReason;
    return out;
}

void append_reason(std::string &reasons, const std::string &item) {
    if (!reasons.empty()) reasons += "; ";
    reasons += item;
}

} // namespace

VulkanDiagnostics probe_vulkan_diagnostics() {
    VulkanDiagnostics d{};

    if (volkInitialize() != VK_SUCCESS) {
        d.failureReason = "Vulkan loader unavailable (volkInitialize failed)";
        d.formattedReport = build_diag_report(d);
        return d;
    }
    d.vulkanAvailable = true;

    uint32_t loaderVersion = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion != nullptr) {
        vkEnumerateInstanceVersion(&loaderVersion);
    }
    d.loaderApiVersion = loaderVersion;

    bool hasSurfaceExts = false;
    if (vkEnumerateInstanceExtensionProperties != nullptr) {
        uint32_t instExtCount = 0;
        if (vkEnumerateInstanceExtensionProperties(nullptr, &instExtCount, nullptr) == VK_SUCCESS &&
            instExtCount > 0) {
            std::vector<VkExtensionProperties> instExts(instExtCount);
            if (vkEnumerateInstanceExtensionProperties(nullptr, &instExtCount, instExts.data()) == VK_SUCCESS) {
                hasSurfaceExts = has_instance_extension(instExts, VK_KHR_SURFACE_EXTENSION_NAME) &&
                                 has_instance_extension(instExts, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME);
            }
        }
    }

    const VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "zerofg-probe",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "zerofg",
        .engineVersion = VK_MAKE_VERSION(1, 3, 0),
        .apiVersion = std::min(loaderVersion, VK_API_VERSION_1_3),
    };
    const VkInstanceCreateInfo instInfo{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
        .enabledExtensionCount = 0,
        .ppEnabledExtensionNames = nullptr,
    };

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance == nullptr || vkCreateInstance(&instInfo, nullptr, &inst) != VK_SUCCESS ||
        inst == VK_NULL_HANDLE) {
        d.failureReason = "vkCreateInstance failed";
        d.formattedReport = build_diag_report(d);
        return d;
    }

    // IMPORTANT: resolve instance entry points locally instead of calling
    // volkLoadInstance(inst), so we never clobber volk globals used by any
    // active render session.
    const auto pfnDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(
        vkGetInstanceProcAddr(inst, "vkDestroyInstance"));
    const auto pfnEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDevices"));
    const auto pfnGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties"));
    const auto pfnGetPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
    const auto pfnGetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2"));
    const auto pfnEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        vkGetInstanceProcAddr(inst, "vkEnumerateDeviceExtensionProperties"));
    const auto pfnGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));

    auto cleanup = [&]() {
        if (pfnDestroyInstance != nullptr && inst != VK_NULL_HANDLE) {
            pfnDestroyInstance(inst, nullptr);
            inst = VK_NULL_HANDLE;
        }
    };

    if (!pfnEnumeratePhysicalDevices || !pfnGetPhysicalDeviceProperties ||
        !pfnEnumerateDeviceExtensionProperties || !pfnGetPhysicalDeviceQueueFamilyProperties) {
        d.failureReason = "Required Vulkan instance functions unavailable";
        cleanup();
        d.formattedReport = build_diag_report(d);
        return d;
    }

    uint32_t devCount = 0;
    pfnEnumeratePhysicalDevices(inst, &devCount, nullptr);
    if (devCount == 0) {
        d.failureReason = "No Vulkan physical devices found";
        cleanup();
        d.formattedReport = build_diag_report(d);
        return d;
    }
    std::vector<VkPhysicalDevice> devs(devCount);
    pfnEnumeratePhysicalDevices(inst, &devCount, devs.data());

    // Prefer a device that meets API >= 1.1 and exposes required AHB/foreign
    // extensions; otherwise fall back to devs[0] so incompatible GPUs still
    // get inspected and reported in full.
    VkPhysicalDevice chosen = devs[0];
    for (VkPhysicalDevice candidate : devs) {
        VkPhysicalDeviceProperties cProps{};
        pfnGetPhysicalDeviceProperties(candidate, &cProps);
        if (cProps.apiVersion < VK_API_VERSION_1_1) continue;
        uint32_t extCount = 0;
        pfnEnumerateDeviceExtensionProperties(candidate, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        if (extCount > 0) {
            pfnEnumerateDeviceExtensionProperties(candidate, nullptr, &extCount, exts.data());
        }
        bool ok = true;
        for (const char *req : kRequiredDeviceExt) {
            if (!has_extension(exts, req)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            chosen = candidate;
            break;
        }
    }

    VkPhysicalDeviceProperties props{};
    pfnGetPhysicalDeviceProperties(chosen, &props);
    d.gpuName = props.deviceName;
    d.vendorId = props.vendorID;
    d.deviceId = props.deviceID;
    d.driverVersion = props.driverVersion;
    d.deviceApiVersion = props.apiVersion;
    d.effectiveApiVersion = std::min({loaderVersion, props.apiVersion, VK_API_VERSION_1_3});

    uint32_t qCount = 0;
    pfnGetPhysicalDeviceQueueFamilyProperties(chosen, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> queues(qCount);
    if (qCount > 0) {
        pfnGetPhysicalDeviceQueueFamilyProperties(chosen, &qCount, queues.data());
        for (const auto &q : queues) {
            if (q.queueFlags & VK_QUEUE_COMPUTE_BIT) {
                d.hasComputeQueue = true;
                break;
            }
        }
    }

    uint32_t extCount = 0;
    pfnEnumerateDeviceExtensionProperties(chosen, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> avail(extCount);
    if (extCount > 0) {
        pfnEnumerateDeviceExtensionProperties(chosen, nullptr, &extCount, avail.data());
    }

    d.hasAhb = has_extension(avail, VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
    d.hasQueueFamilyForeign = has_extension(avail, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
    const bool hasSwapchainDevExt = has_extension(avail, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    d.hasSwapchain = hasSurfaceExts && hasSwapchainDevExt;
    d.hasDisplayTiming = d.hasSwapchain && has_extension(avail, VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
    d.hasFilterCubic = has_extension(avail, VK_EXT_FILTER_CUBIC_EXTENSION_NAME) ||
                       has_extension(avail, VK_IMG_FILTER_CUBIC_EXTENSION_NAME);
    d.hasGlobalPriority = has_extension(avail, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME) ||
                          has_extension(avail, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME);

    VkPhysicalDeviceVulkan11Features f11{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features f12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    };
    VkPhysicalDeviceVulkan13Features f13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceFeatures2 supported{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    };
    if (d.effectiveApiVersion >= VK_API_VERSION_1_3) {
        supported.pNext = &f11;
        f11.pNext = &f12;
        f12.pNext = &f13;
    } else if (d.effectiveApiVersion >= VK_API_VERSION_1_2) {
        supported.pNext = &f11;
        f11.pNext = &f12;
    }
    if (pfnGetPhysicalDeviceFeatures2 != nullptr) {
        pfnGetPhysicalDeviceFeatures2(chosen, &supported);
        d.hasExtendedStorageFormats = supported.features.shaderStorageImageExtendedFormats == VK_TRUE;
        d.has16BitStorage = f11.storageBuffer16BitAccess == VK_TRUE;
        d.hasFp16 = f12.shaderFloat16 == VK_TRUE;
        d.hasInt8 = f12.shaderInt8 == VK_TRUE;
        d.hasSubgroupSizeControl = f13.subgroupSizeControl == VK_TRUE;
        d.hasComputeFullSubgroups = f13.computeFullSubgroups == VK_TRUE;
        d.hasSync2 = f13.synchronization2 == VK_TRUE;
    }

    if (pfnGetPhysicalDeviceProperties2 != nullptr) {
        VkPhysicalDeviceSubgroupProperties subgroupProps{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        };
        VkPhysicalDeviceProperties2 props2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &subgroupProps,
        };
        pfnGetPhysicalDeviceProperties2(chosen, &props2);
        d.subgroupSize = subgroupProps.subgroupSize;
    }

    d.supportsZeroFG = d.effectiveApiVersion >= VK_API_VERSION_1_3 &&
                       d.hasSync2 &&
                       d.hasExtendedStorageFormats &&
                       d.hasAhb &&
                       d.hasQueueFamilyForeign &&
                       d.hasComputeQueue;

    if (!d.supportsZeroFG) {
        if (d.effectiveApiVersion < VK_API_VERSION_1_3) {
            append_reason(d.failureReason,
                "Vulkan API " + format_vk_version(d.effectiveApiVersion) + " < 1.3");
        }
        if (!d.hasSync2) append_reason(d.failureReason, "missing synchronization2");
        if (!d.hasExtendedStorageFormats) append_reason(d.failureReason, "missing shaderStorageImageExtendedFormats");
        if (!d.hasAhb) append_reason(d.failureReason, "missing AHB external memory");
        if (!d.hasQueueFamilyForeign) append_reason(d.failureReason, "missing queue_family_foreign");
        if (!d.hasComputeQueue) append_reason(d.failureReason, "no compute queue");
    }

    cleanup();
    d.formattedReport = build_diag_report(d);
    return d;
}

} // namespace lsfg_android
