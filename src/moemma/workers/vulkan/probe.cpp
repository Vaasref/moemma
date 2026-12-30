#include <vulkan/vulkan.h>
#include <cstdio>
#include <vector>

static void report(VkPhysicalDevice gpu) {
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
    vkGetPhysicalDeviceProperties2(gpu, &props);
    auto &p = props.properties;
    if (p.apiVersion < VK_API_VERSION_1_2 || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) return;
    if (!pci.pciBus && !pci.pciDevice && !pci.pciFunction && !pci.pciDomain) return;
    VkPhysicalDeviceShaderFloat16Int8Features fp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &fp};
    vkGetPhysicalDeviceFeatures2(gpu, &features);
    if (!fp.shaderFloat16 || p.limits.maxComputeWorkGroupInvocations < 128) return;

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
    vkGetPhysicalDeviceMemoryProperties2(gpu, &memory);
    VkDeviceSize free = 0;
    for (unsigned i=0; i<memory.memoryProperties.memoryHeapCount; ++i) {
        auto heap = memory.memoryProperties.memoryHeaps[i];
        if (!(heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        if (budget.heapBudget[i] > budget.heapUsage[i])
            free = std::max(free, budget.heapBudget[i]-budget.heapUsage[i]);
    }
    printf("%04x:%02x:%02x.%x %llu %s\n", pci.pciDomain, pci.pciBus, pci.pciDevice,
           pci.pciFunction, (unsigned long long)free, p.deviceName);
}

int main() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion=VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo=&app;
    VkInstance instance{};
    if (vkCreateInstance(&ci,nullptr,&instance)!=VK_SUCCESS) return 1;
    unsigned count=0;
    vkEnumeratePhysicalDevices(instance,&count,nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance,&count,devices.data());
    for (auto gpu:devices) report(gpu);
    vkDestroyInstance(instance,nullptr);
}
