#pragma once

constexpr auto dmaType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
constexpr auto resultUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr const char* externalExtensions[] = {
    VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
    VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME
};

bool canImport(VkPhysicalDevice gpu) {
    uint32_t count=0;
    check(vkEnumerateDeviceExtensionProperties(gpu,nullptr,&count,nullptr));
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(gpu,nullptr,&count,extensions.data()));
    for(auto name:externalExtensions) {
        bool found=false;
        for(auto& ext:extensions) if(!strcmp(ext.extensionName,name)) found=true;
        if(!found) return false;
    }
    VkPhysicalDeviceExternalBufferInfo query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
    query.usage=resultUsage;
    query.handleType=dmaType;
    VkExternalBufferProperties props{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(gpu,&query,&props);
    auto flags=props.externalMemoryProperties.externalMemoryFeatures;
    return (flags & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) &&
           !(flags & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
}

bool importResults(Buffer& buffer,VkDevice dev,int fd,size_t size) {
    auto getProps = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        vkGetDeviceProcAddr(dev,"vkGetMemoryFdPropertiesKHR"));
    VkMemoryFdPropertiesKHR props{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if(!getProps || getProps(dev,dmaType,fd,&props)!=VK_SUCCESS) return false;
    buffer.dev=dev;
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes=dmaType;
    VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,&ext};
    bc.size=size;
    bc.usage=resultUsage;
    if(vkCreateBuffer(dev,&bc,nullptr,&buffer.buf)!=VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev,buffer.buf,&req);
    auto types=props.memoryTypeBits & req.memoryTypeBits;
    if(!types || req.size>size) return false;
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    imp.handleType=dmaType;
    imp.fd=dup(fd);
    if(imp.fd<0) return false;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,&imp};
    ai.memoryTypeIndex=__builtin_ctz(types);
    ai.allocationSize=size;
    if(vkAllocateMemory(dev,&ai,nullptr,&buffer.mem)!=VK_SUCCESS) {
        close(imp.fd);
        return false;
    }
    return vkBindBufferMemory(dev,buffer.buf,buffer.mem,0)==VK_SUCCESS;
}
