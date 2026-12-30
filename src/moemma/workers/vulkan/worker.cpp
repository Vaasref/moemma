// Fixed-shape Vulkan worker. The HIP host function only uses Vulkan and memcpy.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <unistd.h>
#include <cstdio>
#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(VkResult r) {
    if (r != VK_SUCCESS) throw std::runtime_error("Vulkan status " + std::to_string(r));
}
struct Params {
    uint32_t first, count, rows, upWords, downWords, upU, upV, down, downU, downV;
    float limit;
    uint32_t gate, gateU, gateV, gateWords;
};
struct Buffer {
    VkDevice dev{};
    VkBuffer buf{};
    VkDeviceMemory mem{};
    void* ptr{};
    size_t bytes{};
    void alloc(VkDevice device, const VkPhysicalDeviceMemoryProperties& props, size_t size,
               VkMemoryPropertyFlags flags, bool host=false,
               VkBufferUsageFlags usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
               VkMemoryPropertyFlags preferred=0, bool share=false) {
        dev=device;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size=size;
        info.usage=usage;
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        if(share) info.pNext=&ext;
        check(vkCreateBuffer(dev,&info,nullptr,&buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev,buf,&req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        bytes=req.size;
        VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exportInfo.handleTypes=ext.handleTypes;
        if(share) ai.pNext=&exportInfo;
        ai.allocationSize=req.size;
        uint32_t choice = props.memoryTypeCount;
        for (uint32_t i=0;i<props.memoryTypeCount;i++) {
            auto f=props.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits&(1u<<i)) || (f&flags)!=flags) continue;
            if (choice == props.memoryTypeCount) choice=i;
            if ((f&preferred)==preferred) {
                choice=i;
                break;
            }
        }
        if (choice == props.memoryTypeCount)
            throw std::runtime_error("No suitable memory type for the Vulkan expert buffers");
        ai.memoryTypeIndex=choice;
        check(vkAllocateMemory(dev,&ai,nullptr,&mem));
        check(vkBindBufferMemory(dev,buf,mem,0));
        if (host) check(vkMapMemory(dev,mem,0,size,0,&ptr));
    }
    ~Buffer() {
        if (ptr) vkUnmapMemory(dev,mem);
        if (buf) vkDestroyBuffer(dev,buf,nullptr);
        if (mem) vkFreeMemory(dev,mem,nullptr);
    }
};
constexpr auto coherent=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr auto local=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
#include "shared.h"
// The packet contains three contiguous arrays across all verification rows.
#ifndef EXPERT_PROMPT_ROWS
#define EXPERT_PROMPT_ROWS 32
#endif
#ifndef EXPERT_RETURNS
#define EXPERT_RETURNS 0
#endif
#ifndef EXPERT_WIDTH
#define EXPERT_WIDTH 768
#define EXPERT_K 10
#define EXPERT_DEPTH 28
#define EXPERT_INNER 4096
#define EXPERT_GATED 0
#endif
constexpr uint32_t promptRows = EXPERT_PROMPT_ROWS;
constexpr uint32_t layerCapacity = EXPERT_DEPTH;
constexpr uint32_t inner = EXPERT_INNER;
constexpr bool gated = EXPERT_GATED;
constexpr int partCount = gated ? 9 : 6;
constexpr uint32_t width = EXPERT_WIDTH;
constexpr uint32_t topK = EXPERT_K;
constexpr size_t inputBytes = width*sizeof(uint16_t) + topK*(sizeof(uint64_t)+sizeof(uint16_t));
constexpr size_t outputBytes = width*sizeof(float);
constexpr uint32_t vectors = EXPERT_RETURNS ? topK : 1;
constexpr size_t resultBytes = vectors*outputBytes;

struct Worker {
    bool external{}, exportable{};
    uint32_t family{};
    std::unique_ptr<Buffer> results;
    VkInstance instance{};
    VkDevice dev{};
    VkPhysicalDeviceMemoryProperties props{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkDescriptorSetLayout layout{};
    VkDescriptorPool descriptors{};
    VkPipelineLayout pl{};
    VkShaderModule module{};
    std::array<std::array<VkPipeline,9>,5> pipelines{};
    VkFence fence{};
    std::atomic<int> error{0};
    uint32_t rows{};
    uint32_t maxStorage{};
    // One HIP stream serializes calls into the queue. Scratch is shared.
    std::unique_ptr<Buffer[]> io;
    std::vector<uint32_t> picks;
    void init(const uint32_t* code,size_t bytes,uint32_t n,const char* name) {
        rows=n;
        picks.resize(n);
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_2;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&app;
        check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count=0;
        check(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        VkPhysicalDevice gpu{};
        for (auto d:devices) {
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
            vkGetPhysicalDeviceProperties2(d,&props2);
            char address[32];
            snprintf(address,sizeof(address),"%04x:%02x:%02x.%x",pci.pciDomain,pci.pciBus,pci.pciDevice,pci.pciFunction);
            if (strcmp(address,name)==0) {
                gpu=d;
                maxStorage=props2.properties.limits.maxStorageBufferRange;
                break;
            }
        }
        if (!gpu) throw std::runtime_error(std::string("Vulkan cannot find PCI device ")+name);
        vkGetPhysicalDeviceMemoryProperties(gpu,&props);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&count,families.data());
        uint32_t q=0;
        while(q<count && !(families[q].queueFlags&VK_QUEUE_COMPUTE_BIT)) ++q;
        if(q==count) throw std::runtime_error("Missing Vulkan compute queue");
        float priority=1;
        VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qc.queueFamilyIndex=q; qc.queueCount=1; qc.pQueuePriorities=&priority;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        VkPhysicalDeviceShaderFloat16Int8Features fp16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        fp16.shaderFloat16=VK_TRUE;
        family=q;
        external=canImport(gpu);
        if(external) {
            VkPhysicalDeviceExternalBufferInfo query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
            query.usage=resultUsage;
            query.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            VkExternalBufferProperties caps{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
            vkGetPhysicalDeviceExternalBufferProperties(gpu,&query,&caps);
            auto flags=caps.externalMemoryProperties.externalMemoryFeatures;
            exportable=(flags & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) &&
                       !(flags & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
        }
        if(external) {
            dc.enabledExtensionCount=3;
            dc.ppEnabledExtensionNames=externalExtensions;
        }
        dc.pNext=&fp16;
        dc.queueCreateInfoCount=1; dc.pQueueCreateInfos=&qc;
        check(vkCreateDevice(gpu,&dc,nullptr,&dev));
        vkGetDeviceQueue(dev,q,0,&queue);
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex=q;
        check(vkCreateCommandPool(dev,&pc,nullptr,&pool));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(dev,&fc,nullptr,&fence));
        VkDescriptorSetLayoutBinding bindings[5]{};
        for(uint32_t i=0;i<5;i++) bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lc.bindingCount=5; lc.pBindings=bindings;
        check(vkCreateDescriptorSetLayout(dev,&lc,nullptr,&layout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,15*layerCapacity};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets=3*layerCapacity; dp.poolSizeCount=1; dp.pPoolSizes=&ps;
        check(vkCreateDescriptorPool(dev,&dp,nullptr,&descriptors));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Params)};
        VkPipelineLayoutCreateInfo plc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plc.setLayoutCount=1; plc.pSetLayouts=&layout;
        plc.pushConstantRangeCount=1; plc.pPushConstantRanges=&range;
        check(vkCreatePipelineLayout(dev,&plc,nullptr,&pl));
        VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mc.codeSize=bytes; mc.pCode=code;
        check(vkCreateShaderModule(dev,&mc,nullptr,&module));
        io=std::make_unique<Buffer[]>(4);
        io[0].alloc(dev,props,promptRows*inputBytes,coherent,true);
        constexpr uint32_t scratchWidth = gated ? 2*(inner > width ? inner : width) : inner;
        for(int i:{1,2}) io[i].alloc(dev,props,promptRows*topK*scratchWidth*sizeof(float),local);
        io[3].alloc(dev,props,std::max(promptRows*outputBytes,rows*resultBytes),coherent,true,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    VkPipeline pipeline(uint32_t phase, uint32_t words) {
        if (words > 32 || words % 4) throw std::runtime_error("Invalid EXL3 tile width");
        auto& handle = pipelines[phase][words/4];
        if (handle) return handle;
        uint32_t values[] = {phase, words};
        VkSpecializationMapEntry entries[] = {{0,0,4},{1,4,4}};
        VkSpecializationInfo spec{2,entries,sizeof(values),values};
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.layout=pl;
        cp.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,
                  VK_SHADER_STAGE_COMPUTE_BIT,module,"main",&spec};
        check(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cp,nullptr,&handle));
        return handle;
    }
    void upload(Buffer& model, void** parts, size_t* sizes) {
        size_t bytes=0;
        for(int i=0;i<partCount;i++) bytes+=sizes[i];
        if(bytes>maxStorage) throw std::runtime_error("Vulkan per-layer weights exceed maxStorageBufferRange");
        if(exportable) {
            Buffer candidate;
            try {
                candidate.alloc(dev,props,bytes,local,false,resultUsage,0,true);
                model.dev=dev;
                model.bytes=candidate.bytes;
                std::swap(model.buf,candidate.buf);
                std::swap(model.mem,candidate.mem);
            } catch(const std::runtime_error&) {
                exportable=false;
            }
        }
        if(!model.buf) model.alloc(dev,props,bytes,local,false,resultUsage);
        Buffer staging;
        staging.alloc(dev,props,bytes,coherent,true,VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        auto dst=static_cast<char*>(staging.ptr);
        for(int i=0;i<partCount;i++) {memcpy(dst,parts[i],sizes[i]);dst+=sizes[i];}

        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool=pool;
        alloc.commandBufferCount=1;
        VkCommandBuffer cmd{};
        check(vkAllocateCommandBuffers(dev,&alloc,&cmd));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd,&begin));
        VkBufferCopy copy{0,0,bytes};
        vkCmdCopyBuffer(cmd,staging.buf,model.buf,1,&copy);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        check(vkEndCommandBuffer(cmd));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount=1;
        submit.pCommandBuffers=&cmd;
        check(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(dev,pool,1,&cmd);
    }
    ~Worker() {
        if(dev) {
            vkDeviceWaitIdle(dev);
            vkDestroyCommandPool(dev,pool,nullptr);
            vkDestroyDescriptorPool(dev,descriptors,nullptr);
            io.reset();
            results.reset();
            for(auto& phase:pipelines) for(auto p:phase) vkDestroyPipeline(dev,p,nullptr);
            vkDestroyShaderModule(dev,module,nullptr);
            vkDestroyPipelineLayout(dev,pl,nullptr);
            vkDestroyDescriptorSetLayout(dev,layout,nullptr);
            vkDestroyFence(dev,fence,nullptr);
            vkDestroyDevice(dev,nullptr);
        }
        vkDestroyInstance(instance,nullptr);
    }
};
struct Layer {
    Worker* w;
    Buffer model;
    VkCommandBuffer cmd{};
    void *in, *out;
    VkDeviceSize offset{};
    VkCommandBuffer clear{}, prompt{}, single{};

    void ownership(VkCommandBuffer command, bool acquire, bool fill=false) {
        VkBufferMemoryBarrier bar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bar.buffer=w->results->buf;
        bar.offset=offset;
        bar.size=w->rows*resultBytes;
        auto access=fill ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT;
        auto stage=fill ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        bar.srcQueueFamilyIndex=acquire ? VK_QUEUE_FAMILY_FOREIGN_EXT : w->family;
        bar.dstQueueFamilyIndex=acquire ? w->family : VK_QUEUE_FAMILY_FOREIGN_EXT;
        if(acquire) bar.dstAccessMask=access;
        else bar.srcAccessMask=access;
        vkCmdPipelineBarrier(command,acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : stage,
                             acquire ? stage : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0,0,nullptr,1,&bar,0,nullptr);
    }
    uint32_t first, count;
    bool stageInput(const void* input, uint32_t rows) const {
        // A local minimum may fill valid IDs with signed FP16 zero.
        const uint32_t slots = topK*rows;
        const uint32_t idOffset = width*rows*sizeof(uint16_t)/sizeof(uint32_t);
        auto ids = static_cast<const uint32_t*>(input) + idOffset;
        auto weights = reinterpret_cast<const uint16_t*>(ids + 2*slots);
        auto contributes = [weights](uint32_t i) { return (weights[i]&0x7fff) != 0; };

        for (uint32_t i=0; i<slots; ++i) {
            if (ids[2*i]-first >= count || !contributes(i)) continue;
            auto packet = static_cast<uint32_t*>(w->io[0].ptr);
            memcpy(packet, input, rows*inputBytes);
            for (uint32_t j=0; j<slots; ++j)
                if (!contributes(j)) packet[idOffset+2*j] = ~0u;
            return true;
        }
        return false;
    }
    void record(Params p, VkCommandBuffer& cmd, bool shared) {
        first=p.first;
        count=p.count;
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool=w->descriptors; da.descriptorSetCount=1; da.pSetLayouts=&w->layout;
        VkDescriptorSet set;
        check(vkAllocateDescriptorSets(w->dev,&da,&set));
        for(uint32_t i=0;i<5;i++) {
            VkDescriptorBufferInfo buf{i?w->io[i-1].buf:model.buf,0,VK_WHOLE_SIZE};
            if(i==4 && shared) buf={w->results->buf,offset,w->rows*resultBytes};
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstSet=set; wr.dstBinding=i; wr.descriptorCount=1;
            wr.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr.pBufferInfo=&buf;
            vkUpdateDescriptorSets(w->dev,1,&wr,0,nullptr);
        }
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool=w->pool; ca.commandBufferCount=1;
        check(vkAllocateCommandBuffers(w->dev,&ca,&cmd));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        if(shared && !clear) {
            check(vkAllocateCommandBuffers(w->dev,&ca,&clear));
            check(vkBeginCommandBuffer(clear,&begin));
            ownership(clear,true,true);
            vkCmdFillBuffer(clear,w->results->buf,offset,w->rows*resultBytes,0);
            ownership(clear,false,true);
            check(vkEndCommandBuffer(clear));
        }
        check(vkBeginCommandBuffer(cmd,&begin));
        if(shared) ownership(cmd,true);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,w->pl,0,1,&set,0,nullptr);
        vkCmdPushConstants(cmd,w->pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        constexpr uint32_t projections = gated ? 2 : 1;
        constexpr uint32_t sections = gated ? 1 : 4;
        uint32_t groups[]={projections*width/128, projections*inner/16, inner/128,
                           sections*width/16, width/128};
        for(int i=0;i<5;i++) {
            uint32_t words = i==1 ? p.upWords : i==3 ? p.downWords : 0;
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,w->pipeline(i,words));
            uint32_t outputs = p.rows==promptRows ? 1 : vectors;
            vkCmdDispatch(cmd,groups[i],p.rows*(i==4 ? outputs : topK),1);
            if(i==4 && shared) { ownership(cmd,false); break; }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask=i==4?VK_ACCESS_HOST_READ_BIT:VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                i==4?VK_PIPELINE_STAGE_HOST_BIT:VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,1,&mb,0,nullptr,0,nullptr);
        }
        check(vkEndCommandBuffer(cmd));
    }
};
thread_local std::string message;
}
extern "C" const char* vkpeer_error() {return message.c_str();}
extern "C" Worker* vkpeer_create(const uint32_t* code,size_t bytes,uint32_t rows,const char* name) {
    try {
        auto w=std::make_unique<Worker>();
        w->init(code,bytes,rows,name);
        return w.release();
    } catch(const std::exception& e) {message=e.what();return nullptr;}
}
extern "C" void vkpeer_disable_export(Worker* w) {w->exportable=false;}
extern "C" int vkpeer_can_import(Worker* w) {return w->external;}
extern "C" int vkpeer_import(Worker* w,int fd,size_t size) {
    if(!w->external || size<layerCapacity*w->rows*resultBytes || w->results) return 0;
    auto buffer=std::make_unique<Buffer>();
    if(!importResults(*buffer,w->dev,fd,size)) return 0;
    w->results=std::move(buffer);
    return 1;
}
extern "C" Layer* vkpeer_layer(Worker* w,const Params* p,void** parts,size_t* sizes,void* in,void* out,size_t offset) {
    try {
        auto l=std::make_unique<Layer>();
        l->w=w; l->in=in; l->out=out; l->offset=offset;
        w->upload(l->model,parts,sizes);
        l->record(*p, l->cmd, bool(w->results));
        if (w->rows>1) {
            Params single = *p;
            single.rows = 1;
            l->record(single, l->single, bool(w->results));
        }
        Params prompt = *p;
        prompt.rows = promptRows;
        l->record(prompt, l->prompt, false);
        return l.release();
    } catch(const std::exception& e) {message=e.what();return nullptr;}
}
static bool execute(Worker* w, VkCommandBuffer command) {
    VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    s.commandBufferCount=1;
    s.pCommandBuffers=&command;
    VkResult r=vkResetFences(w->dev,1,&w->fence);
    if(r==VK_SUCCESS) r=vkQueueSubmit(w->queue,1,&s,w->fence);
    if(r==VK_SUCCESS) r=vkWaitForFences(w->dev,1,&w->fence,VK_TRUE,UINT64_MAX);
    if(r!=VK_SUCCESS) w->error.store(r);
    return r==VK_SUCCESS;
}

static void run_layer(Layer* l, void* out, const void* input = nullptr, bool single = false) {
    auto w=l->w;
    const bool shared = !input && w->results;
    uint32_t rows = input ? promptRows : (single ? 1 : w->rows);
    size_t bytes = rows*(input ? outputBytes : resultBytes);
    bool active=l->stageInput(input ? input : l->in, rows);
    if (!active && !shared) { memset(out,0,bytes); return; }
    auto decode = single ? l->single : l->cmd;
    bool success = execute(w, input ? l->prompt : (active ? decode : l->clear));
    if(!shared) {
        if(success) memcpy(out,w->io[3].ptr,bytes);
        else memset(out,0,bytes);
    }
}
struct Prompt { Layer* layer; void* input; void* output; };
extern "C" void vkpeer_prompt(void* arg) {
    auto job = static_cast<Prompt*>(arg);
    run_layer(job->layer, job->output, job->input);
}
extern "C" void vkpeer_run(void* arg) {
    auto l=static_cast<Layer*>(arg);
    run_layer(l,l->out);
}
struct HostTarget { Layer* layer; void* output; };
extern "C" void vkpeer_single(void* arg) {
    auto target=static_cast<HostTarget*>(arg);
    run_layer(target->layer,target->output,nullptr,true);
}
extern "C" void vkpeer_run_to(void* arg) {
    auto target=static_cast<HostTarget*>(arg);
    run_layer(target->layer,target->output);
}
extern "C" int vkpeer_status(Worker* w) {return w->error.load();}
extern "C" void vkpeer_free_layer(Layer* l) {delete l;}
extern "C" void vkpeer_destroy(Worker* w) {delete w;}

extern "C" int vkpeer_export(Layer* l,size_t* bytes) {
    auto dev=l->w->dev;
    auto get=reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(dev,"vkGetMemoryFdKHR"));
    if(!get || !l->w->exportable) return -1;
    VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    info.memory=l->model.mem;
    info.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    *bytes=l->model.bytes;
    int fd=-1;
    return get(dev,&info,&fd)==VK_SUCCESS ? fd : -1;
}

#include "bitmap.h"

extern "C" void vkpeer_bitmap(void* arg) {
    auto job = static_cast<BitmapJob*>(arg);
    auto layer = static_cast<Layer*>(job->layer);
    auto w = layer->w;
    if (!unpackOrders(*job, layer->in, width, topK, w->picks.data())) return;
    memcpy(w->io[0].ptr, layer->in, job->rows * inputBytes);
    bool single = job->rows == 1 && w->rows > 1;
    bool success = execute(w, single ? layer->single : layer->cmd);
    if (w->results) return;
    auto src = static_cast<const uint8_t*>(w->io[3].ptr);
    auto dst = static_cast<uint8_t*>(job->output);
    for (uint32_t row = 0; row < job->rows; ++row) {
        if (!w->picks[row]) continue;
        size_t offset = row * resultBytes;
        size_t bytes = w->picks[row] * outputBytes;
        if (success) memcpy(dst + offset, src + offset, bytes);
        else memset(dst + offset, 0, bytes);
    }
}
