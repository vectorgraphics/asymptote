#pragma once

#include <chrono>
#include <cmath>
#include <utility>
#include <memory>
#include <set>
#include <sstream>
#include <stdlib.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <array>

#include "common.h"

#ifdef HAVE_VULKAN

#include "glmCommon.h"
#include "vk.h"
#include <vma_cxx.h>

#include <glslang/Public/ShaderLang.h>

#include "material.h"
#include "pen.h"
#include "triple.h"
#include "seconds.h"
#include "statistics.h"

#include "render.h"
#include "renderBase.h"

namespace camp
{
struct SwapChainDetails {
  vk::SurfaceCapabilitiesKHR capabilities;
  std::vector<vk::SurfaceFormatKHR> formats;
  std::vector<vk::PresentModeKHR> presentModes;

  SwapChainDetails(vk::PhysicalDevice gpu, vk::SurfaceKHR surface);

  operator bool() const;

  vk::SurfaceFormatKHR chooseSurfaceFormat() const;
  vk::PresentModeKHR choosePresentMode() const;
  vk::Extent2D chooseExtent(size_t width, size_t height) const;
  std::uint32_t chooseImageCount() const;
};

struct QueueFamilyIndices {
  uint32_t transferQueueFamily;
  uint32_t renderQueueFamily;
  uint32_t presentQueueFamily;

  bool transferQueueFamilyFound = false;
  bool renderQueueFamilyFound = false;
  bool presentQueueFamilyFound = false;
};

struct UniformBufferObject {
  glm::mat4 projViewMat;
  glm::mat4 viewMat;
  // GLSL mat3 in std140 = 3 columns of vec4 (48 bytes)
  glm::vec4 normMat[3];
};

struct PushConstants
{
  glm::uvec4 constants;
  glm::vec4 background;
  // GRAPHICS:
    // constants[0] = nlights (0 when not in DRAWMODE_NORMAL)
    // constants[1] = width
    // constants[2] = height
    // constants[3] = flags; bit 0: orthographic projection
    //                   bit 1: render output in sRGB (perceptual) space
};

struct ComputePushConstants {
    uint32_t blockSize;
    uint32_t final;
};

class AsyVkRender : public AsyRender, public RenderCallbacks
{
public:

  AsyVkRender() = default;
  ~AsyVkRender();

  // Implementation of base class pure virtual (actual rendering implementation)
  void render(RenderFunctionArgs const& args) override;

  // RenderCallbacks interface implementation (GLFW callbacks)
  void onScroll(double xoffset, double yoffset) override;
  void onMouseButton(int button, int action, int mods) override;
  void onFramebufferResize(int width, int height) override;
  void onCursorPos(double xpos, double ypos) override;
  void onKey(int key, int scancode, int action, int mods) override;
  void onWindowFocus(int focused) override;
  void onClose() override;

  // Virtual overrides called by base class
  void updateHandler(int=0) override;
  void drawFrame() override;
  void swapBuffers() override;
  void Export(int imageIndex=0) override;
  void exportSingleTile(vk::CommandBuffer& cmd, int imageIndex,
      uint32_t srcX, uint32_t srcY, uint32_t srcW, uint32_t srcH,
      vma::cxx::UniqueBuffer& exportBuf, vk::DeviceSize bufOffset);
  void finalizeProcess() override;

  GLFWwindow* getRenderWindow() const;
  GLFWwindow* getGLFWWindow() const { return glfwWindow; }

private:
  bool framebufferResized=false;
  bool recreatePipeline=false;
  bool shouldUpdateBuffers=true;
  bool newUniformBuffer=true;
  bool vkexit=false;
  bool readyForUpdate=false;

  int maxFramesInFlight;
  vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1;
  std::uint32_t pixels;
  const double* dprojView;
  const double* dView;

  static constexpr std::array<const char*, 4> deviceExtensions = {
    VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME,
    VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME,
    VK_KHR_MULTIVIEW_EXTENSION_NAME,
    VK_KHR_MAINTENANCE2_EXTENSION_NAME
  };

  static constexpr auto VB_USAGE_FLAGS = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eVertexBuffer;
  static constexpr auto IB_USAGE_FLAGS = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndexBuffer;

  // Per-frame persistent GPU buffer pair. Each frame has its own device buffers
  // (to avoid races with multiple frames in flight), but they persist across
  // frame cycles -- allocated once, reused with vkCmdCopyBuffer every upload.
  struct FrameBufferPair {
    vma::cxx::UniqueBuffer vertexBuffer;
    vma::cxx::UniqueBuffer indexBuffer;
    vma::cxx::UniqueBuffer vertexStagingBuffer;
    vma::cxx::UniqueBuffer indexStagingBuffer;
    vk::DeviceSize vertexBufferSize = 0;
    vk::DeviceSize indexBufferSize = 0;
    vk::DeviceSize vertexStgSize = 0;
    vk::DeviceSize indexStgSize = 0;
    size_t nobjects = 0;
  };

  bool GPUcompress=false;
  bool fxaa=false;
  bool srgb=false;

  // Transient capture attachment (nointerlock3.md): in a transparency scene the
  // opaque geometry kinds are drawn in subpass 0, which owns both the depth
  // attachment and this float colour attachment.  Rather than demoting every
  // opaque fragment into the transparent fragment[]/depth[] lists, each opaque
  // fragment is shaded once and writes its linear colour plus gl_FragCoord.z
  // into that attachment; because framebuffer writes are gated by the depth test
  // on every implementation (unlike storage-buffer stores, which are not
  // discardable and so defeat early-Z and degenerate to last-writer-wins), the
  // nearest fragment is the one that lands.  The blend pass reads it back through
  // an input attachment.  Single-sample always: it is read through a subpassInput.
  vma::cxx::UniqueImage captureImg;
  vk::UniqueImageView captureImageView;

  vk::UniqueSemaphore renderTimelineSemaphore;
  uint64_t currentTimelineValue = 0;
  vk::UniqueSemaphore createTimelineSemaphore(uint64_t initialValue = 0);
  std::vector<vk::Semaphore> signalSemaphores;

#if defined(DEBUG)
  bool hasDebugMarker=false;
#endif

  std::uint32_t g;
  std::uint32_t localSize;
  std::uint32_t blockSize;
  std::uint32_t groupSize;
  std::uint32_t elements;
  std::uint32_t fragments;
  std::uint32_t maxFragments;
  bool vkinitialize=true;
  uint64_t vkTimeout; // Vulkan wait timeout in nanoseconds; set per-device in pickPhysicalDevice

  size_t nmaterials=1; // Number of materials currently allocated in memory

  vk::UniqueInstance instance;

  std::vector<const char*> validationLayers {};
  bool enableValidation{false};  // set once in createInstance() from ASY_VK_VALIDATION
  vk::UniqueSurfaceKHR surface;

  vk::PhysicalDevice physicalDevice = nullptr;
  uint32_t maxComputeWorkGroupCountX=0; // device compute limit, cached in pickPhysicalDevice
  uint32_t maxComputeWorkGroupCountY=0; // device compute limit, cached in pickPhysicalDevice
  vk::UniqueDevice device;

  // Indices into shaderModules (populated by createShaderModules).
  enum ShaderModuleIndex : std::size_t
  {
    MaterialVert, MaterialFrag,         // also used by lines
    MaterialTransVert, MaterialTransFrag,
    ColorVert, ColorFrag,
    ColorTransVert, ColorTransFrag,
    TriangleVert, TriangleFrag,
    TriangleTransVert, TriangleTransFrag,
    PointVert, PointFrag,
    PointTransVert, PointTransFrag,
    PointCountVert,
    CountVert, CountFrag,               // count pass, non-point sets
    ScreenVert,                         // shared by compress and blend
    CompressFrag,
    BlendFrag,
    BlendFragBig,                       // deep transparent stacks (see blendBig)
    TransparentVert, TransparentFrag,
    Sum1, Sum2, Sum3, Fxaa,
    ModuleCount
  };

  // Compiled shader modules, created once per session.  Shaders depend on
  // width/height only through push constants and on a few session-fixed
  // #defines (srgb, fxaa, ibl, ...), so they never need to be recompiled;
  // pipeline (re)creation (swap chain resize, draw mode change) simply
  // reuses these modules.  Declared after device so the modules are
  // destroyed before it.
  std::vector<vk::UniqueShaderModule> shaderModules;

  vma::cxx::UniqueAllocator allocator;

  QueueFamilyIndices queueFamilyIndices;

  vk::Queue transferQueue;
  vk::Queue renderQueue;
  vk::Queue presentQueue;

  vk::UniqueSwapchainKHR swapChain;
  vk::UniqueCommandBuffer exportCommandBuffer;
  vk::UniqueFence exportFence;
  uint32_t exportViewportWidth = 0;
  uint32_t exportViewportHeight = 0;
  uint32_t exportImageIndex = 0;  // offscreen framebuffer index for export
  vk::Format backbufferImageFormat=vk::Format::eB8G8R8A8Unorm;
  vk::Format postProcFormat;
  vk::Extent2D backbufferExtent;
  vma::cxx::UniqueImage defaultBackbufferImg;
  std::vector<vk::Image> backbufferImages;
  std::vector<vk::UniqueImageView> backbufferImageViews;

// Intermediate frame buffers
  std::vector<vma::cxx::UniqueImage> immediateRenderTargetImgs;
  std::vector<vk::UniqueImageView> immRenderTargetViews;
  std::vector<vk::UniqueSampler> immRenderTargetSampler;

  std::vector<vma::cxx::UniqueImage> prePresentationImages;
  std::vector<vk::UniqueImageView> prePresentationImgViews;
  std::vector<vk::UniqueFramebuffer> depthFramebuffers;
  std::vector<vk::UniqueFramebuffer> opaqueGraphicsFramebuffers;
  std::vector<vk::UniqueFramebuffer> graphicsFramebuffers;

  vma::cxx::UniqueImage depthImg;
  vk::UniqueImageView depthImageView;

  // Single-sample depth attachment for graphicsRenderPass (the transparency
  // path).  That pass is single-sample end to end while opaqueGraphicsRenderPass
  // is multisampled, and an ImageView carries exactly one sample count, so the
  // two paths cannot share one depth image.
  vma::cxx::UniqueImage graphicsDepthImg;
  vk::UniqueImageView graphicsDepthImageView;

  vk::SampleCountFlagBits msaaSamples;
  vma::cxx::UniqueImage colorImg;
  vk::UniqueImageView colorImageView;

  vk::UniqueCommandPool transferCommandPool;
  vk::UniqueCommandPool renderCommandPool;

  vk::UniqueDescriptorPool descriptorPool;

  vk::UniqueRenderPass countRenderPass;
  vk::UniqueRenderPass opaqueGraphicsRenderPass;
  vk::UniqueRenderPass graphicsRenderPass;
  vk::UniqueDescriptorSetLayout materialDescriptorSetLayout;

  vk::UniquePipelineLayout graphicsPipelineLayout;

  enum PipelineType
  {
    PIPELINE_OPAQUE,
    PIPELINE_TRANSPARENT,
    PIPELINE_COUNT,
    PIPELINE_MAX,
    PIPELINE_COMPRESS,
    PIPELINE_DONTCARE
  };
  std::vector<std::string> materialShaderOptions {
    "NORMAL"
  };
  std::vector<std::string> colorShaderOptions {
    "COLOR",
    "NORMAL"
  };
  std::vector<std::string> triangleShaderOptions {
    "COLOR",
    "NORMAL",
    "GENERAL"
  };
  std::vector<std::string> pointShaderOptions {
    "NOLIGHTS",
    "WIDTH"
  };
  std::vector<std::string> transparentShaderOptions {
    "COLOR",
    "NORMAL",
    "GENERAL",
    "TRANSPARENT"
  };

  vk::UniqueDebugUtilsMessengerEXT debugUtilsMsg;
  std::array<vk::UniquePipeline, PIPELINE_MAX> materialPipelines;
  std::array<vk::UniquePipeline, PIPELINE_MAX> colorPipelines;
  std::array<vk::UniquePipeline, PIPELINE_MAX> transparentPipelines;
  std::array<vk::UniquePipeline, PIPELINE_MAX> trianglePipelines;
  std::array<vk::UniquePipeline, PIPELINE_MAX> linePipelines;
  std::array<vk::UniquePipeline, PIPELINE_MAX> pointPipelines;
  vk::UniquePipeline blendPipeline;
  vk::UniquePipeline blendPipelineBig;
  vk::UniquePipeline compressPipeline;

  vk::UniqueDescriptorPool computeDescriptorPool;
  vk::UniqueDescriptorSetLayout computeDescriptorSetLayout;
  vk::UniqueDescriptorSet computeDescriptorSet;
  vk::UniquePipelineLayout sumPipelineLayout;
  vk::UniquePipeline sum1Pipeline;
  vk::UniquePipeline sum2Pipeline;
  vk::UniquePipeline sum3Pipeline;

  vma::cxx::UniqueBuffer materialBf;
  vma::cxx::UniqueBuffer lightBf;

  size_t countBufferSize;
  vma::cxx::UniqueBuffer countBf;

  size_t globalSize;
  vma::cxx::UniqueBuffer globalSumBf;

  size_t offsetBufferSize;
  vma::cxx::UniqueBuffer offsetBf;

  size_t feedbackBufferSize;
  vma::cxx::UniqueBuffer feedbackBf;

  size_t fragmentBufferSize;
  vma::cxx::UniqueBuffer fragmentBf;

  size_t depthBufferSize;
  vma::cxx::UniqueBuffer depthBf;

  size_t indexBufferSize;
  vma::cxx::UniqueBuffer indexBf;

  size_t elementBufferSize;
  vma::cxx::UniqueBuffer elementBf;
  std::unique_ptr<vma::cxx::MemoryMapperLock> elemBfMappedMem = nullptr;
  std::unique_ptr<vma::cxx::MemoryMapperLock> feedbackMappedPtr = nullptr;

  size_t transparencyCapacityPixels=0;

  vma::cxx::UniqueImage irradianceImg;
  vk::UniqueImageView irradianceView;
  vk::UniqueSampler irradianceSampler;

  vma::cxx::UniqueImage brdfImg;
  vk::UniqueImageView brdfView;
  vk::UniqueSampler brdfSampler;

  vma::cxx::UniqueImage reflectionImg;
  vk::UniqueImageView reflectionView;
  vk::UniqueSampler reflectionSampler;
  string iblImageName; // environment image currently bound ("" = placeholders)

// Post-process compute stuff
  vk::Extent2D postProcessThreadGroupCount;

  vk::UniquePipeline postProcessPipeline;
  vk::UniquePipelineLayout postProcessPipelineLayout;
  vk::UniqueDescriptorSetLayout postProcessDescSetLayout;

  vk::UniqueDescriptorPool postProcessDescPool;

  std::vector<vk::UniqueDescriptorSet> postProcessDescSet;

  std::vector<vk::UniqueSemaphore> renderFinishedSemaphore;

  struct FrameObject {
    enum CommandBuffers {
      CMD_DEFAULT,
      CMD_COUNT,
      CMD_COMPUTE,
      CMD_COPY,
      CMD_PARTIAL,
      CMD_MAX
    };

    uint64_t timelineValue = 0;
    uint64_t computeTimelineValue = 0;
    vk::UniqueSemaphore imageAvailableSemaphore;
    vk::UniqueSemaphore inCountBufferCopy;
    vk::UniqueSemaphore transferDoneSemaphore;
    vk::UniqueFence inFlightFence;
    vk::UniqueFence inComputeFence;
    vk::UniqueEvent compressionFinishedEvent;
    vk::UniqueEvent sumFinishedEvent;
    vk::UniqueEvent startTimedSumsEvent;
    vk::UniqueEvent timedSumsFinishedEvent;

    vk::UniqueCommandBuffer commandBuffer;
    vk::UniqueCommandBuffer countCommandBuffer;
    vk::UniqueCommandBuffer computeCommandBuffer;
    vk::UniqueCommandBuffer partialSumsCommandBuffer;
    vk::UniqueCommandBuffer copyCountCommandBuffer;
    vk::UniqueFence transferFence;
    bool transferHasPendingWork = false;

    vk::UniqueDescriptorSet descriptorSet;

    vma::cxx::UniqueBuffer uboBf;
    std::unique_ptr<vma::cxx::MemoryMapperLock> uboMappedMemory;

    FrameBufferPair materialBuffers;
    FrameBufferPair colorBuffers;
    FrameBufferPair triangleBuffers;
    FrameBufferPair transparentBuffers;
    FrameBufferPair lineBuffers;
    FrameBufferPair pointBuffers;

    // Post-process compute stuff
    std::vector<vk::UniqueImage> resolvedColorImages;
    std::vector<vk::ImageView> resolveColorImgViews;
  };

  uint32_t currentFrame = 0;
  vk::CommandBuffer currentCommandBuffer;
  std::vector<FrameObject> frameObjects;

protected:
  void updateModelViewData() override;
  void setProjection() override;
  void exportHandler(int) override;
  virtual void reshape(int width, int height) override;
  virtual void cycleMode() override;

private:
  void initWindow();
  void initVulkan();

  void createDebugMessenger();

  std::set<std::string> getInstanceExtensions();
  std::set<std::string> getDeviceExtensions(vk::PhysicalDevice& device);
  void createInstance();
  void createSurface();
  void createAllocator();
  void pickPhysicalDevice();
  /// Validate that the current physical device is suitable for remote onscreen rendering.
  /// If DISPLAY indicates remote X11 and the device is not a CPU renderer (llvmpipe),
  /// emits a runtime error instructing the user to select a software renderer.
  void checkSoftwareRenderer();
  std::pair<std::uint32_t, vk::SampleCountFlagBits> getMaxMSAASamples( vk::PhysicalDevice& gpu );
  QueueFamilyIndices findQueueFamilies(vk::PhysicalDevice& physicalDevice, vk::SurfaceKHR* surface);
  bool isDeviceSuitable(vk::PhysicalDevice& device);
  bool checkDeviceExtensionSupport(vk::PhysicalDevice& device);
  void createLogicalDevice();
  void transitionImageLayout(vk::CommandBuffer cmd,
                             vk::Image image,
			                       vk::AccessFlags srcAccessMask,
			                       vk::AccessFlags dstAccessMask,
			                       vk::ImageLayout oldImageLayout,
			                       vk::ImageLayout newImageLayout,
			                       vk::PipelineStageFlags srcStageMask,
			                       vk::PipelineStageFlags dstStageMask,
			                       vk::ImageSubresourceRange subresourceRange);
  void transitionFXAAImages();

  void createExportResources();
  void createSwapChain();
  void createOffscreenBuffers();
  void createImageViews();
  void createFramebuffers();
  void createCommandPools();
  void createCommandBuffers();
  void createImmediateRenderTargets();
  void setupPostProcessingComputeParameters();
  vk::CommandBuffer beginSingleCommands();
  void endSingleCommands(vk::CommandBuffer cmd);
  PushConstants buildPushConstants();
  vk::CommandBuffer & getFrameCommandBuffer();

  // Timeline semaphore helper functions
  void waitForTimelineSemaphore(vk::Semaphore semaphore, uint64_t value, uint64_t timeout = UINT64_MAX);
  vk::CommandBuffer & getFrameComputeCommandBuffer();
  vk::UniquePipeline & getPipelineType(std::array<vk::UniquePipeline, PIPELINE_MAX> & pipelines);
  void beginFrameCommands(vk::CommandBuffer cmd);
  void beginCountFrameRender(int imageIndex);
  void beginGraphicsFrameRender(int imageIndex);
   void drawBuffer(FrameBufferPair& bufpair, VertexBuffer * data, vk::Pipeline pipeline);
  void postProcessImage(vk::CommandBuffer& cmdBuffer, uint32_t const& frameIndex);
  void copyToSwapchainImg(vk::CommandBuffer& cmdBuffer, uint32_t const& frameIndex);
  void endFrameRender();
  void endFrameCommands();
  void endFrame(int imageIndex);
  void createSyncObjects();
  void waitForEvent(vk::Event event);

  /**
   * Sets debug object name. This function is inert if compiling under release mode or if
   * hardware does not support Debug Markers
   * @param object Handle to a vulkan object, in uint64_t form
   * @param objType Debug object reporting type
   * @param name Name of the object to set
   */
  void setDebugObjectName(
          uint64_t const& object,
          vk::DebugReportObjectTypeEXT const& objType,
          std::string const& name
          );

  /**
   * Sets debug object name. This function is inert if compiling under release mode or if
   * hardware does not support Debug Markers
   * @tparam TVkObj Type of the Vulkan object. Requires debugReportType static constant.
   * @param object Handle to a vulkan object, under vk:: namespace
   * @param name Name of the object to set
   */
  template<typename TVkObj>
  void setDebugObjectName(
          TVkObj object,
          std::string const& name)
  {
    setDebugObjectName(
            reinterpret_cast<uint64_t>(static_cast<typename TVkObj::NativeType>(object)),
            TVkObj::debugReportObjectType,
            name);
  }

  uint32_t selectMemory(const vk::MemoryRequirements memRequirements, const vk::MemoryPropertyFlags properties);
  vma::cxx::UniqueBuffer createBufferUnique(
          vk::BufferUsageFlags const& usage,
          VkMemoryPropertyFlags const& properties,
          vk::DeviceSize const& size,
          VmaAllocationCreateFlags const& vmaFlags = 0,
          VmaMemoryUsage const& memoryUsage=VMA_MEMORY_USAGE_AUTO,
          const char* bufferName = nullptr);
  void copyBufferToBuffer(const vk::Buffer& srcBuffer, const vk::Buffer& dstBuffer, const vk::DeviceSize size);
  static void recordBufferCopy(vk::CommandBuffer cmd, const vk::Buffer& srcBuffer, const vk::Buffer& dstBuffer, const vk::DeviceSize size);
  void copyToBuffer(
          const vk::Buffer& buffer,
          const void* data,
          vk::DeviceSize size,
          vma::cxx::UniqueBuffer const& stagingBuffer);
  void copyToBuffer(
          const vk::Buffer& buffer,
          const void* data,
          vk::DeviceSize size
  );

  static void zeroBuffer(vk::CommandBuffer const& cmdBuffer,
                         vk::Buffer const& buffer);

  void zeroTransparencyBuffers();
  vma::cxx::UniqueImage createImage(
    std::uint32_t w, std::uint32_t h, vk::SampleCountFlagBits samples, vk::Format fmt,
    vk::ImageUsageFlags usage, VkMemoryPropertyFlags props,
    vk::ImageType type=vk::ImageType::e2D, std::uint32_t depth=1
  );
  void createImageView(
          vk::Format fmt, vk::ImageAspectFlagBits flags, vk::Image const& img,
                       vk::UniqueImageView& imgView, vk::ImageViewType type=vk::ImageViewType::e2D);
  void createImageSampler(vk::UniqueSampler & sampler);
  void copyFromBuffer(const vk::Buffer& buffer, void* data, vk::DeviceSize size);
  void transitionImageLayout(vk::ImageLayout from, vk::ImageLayout to, vk::Image img);
  void copyDataToImage(const void *data, vk::DeviceSize size, vk::Image img,
                       std::uint32_t w, std::uint32_t h, vk::Offset3D const & offset={});
  void uploadPersistentBuffer(FrameBufferPair& bufpair, const void* data,
                              vk::DeviceSize size, size_t nobjects,
                              vk::BufferUsageFlags usage, VkMemoryPropertyFlagBits properties,
                              bool isVertex);

  void createDescriptorSetLayout();
  void createComputeDescriptorSetLayout();
  void createDescriptorPool();
  void createComputeDescriptorPool();
  void createDescriptorSets();
  void writeDescriptorSets();
  void writePostProcessDescSets();
  // Re-write just binding 14 (the opaque capture) after createAttachments(),
  // which is what creates the image view it points at.  See the definition.
  void writeCaptureDescriptor();
  void writeMaterialAndLightDescriptors();
  void updateSceneDependentBuffers();

  void createMaterialVertexBuffer();
  void createMaterialIndexBuffer();

  void createBuffers();
  void createMaterialAndLightBuffers();
  void createDependentBuffers();

  void initIBL();
  void createIBLPlaceholders();
  void writeIBLDescriptors();
  void updateIBL();

  void createCountRenderPass();

  // Two graphics render passes, because the two cases need different sample
  // counts and different attachments (see nointerlock3.md 9):
  //
  //   opaqueGraphicsRenderPass  -- used when Opaque == true.  One subpass, plain
  //                                depth-tested rendering into a *multisampled*
  //                                colour+depth pair resolved to the backbuffer,
  //                                so an opaque-only scene keeps hardware MSAA.
  //   graphicsRenderPass        -- used when Opaque == false (the transparency
  //                                path).  Three subpasses, and single-sample end
  //                                to end: blend.glsl's subpassInput compiles to
  //                                an OpTypeImage with MS operand 0, so the
  //                                capture attachment must be single-sample
  //                                (VUID-RuntimeSpirv-samples-08725), and e1
  //                                pipelines cannot draw into multisampled
  //                                attachments without the
  //                                multisampledRenderToSingleSampled feature,
  //                                which this renderer never requests (VUID-
  //                                VkGraphicsPipelineCreateInfo-multisampled-
  //                                RenderToSingleSampled-06853).
  void createOpaqueGraphicsRenderPass();
  void createGraphicsRenderPass();
  void createGraphicsPipelineLayout();
  void modifyShaderOptions(std::vector<std::string>& options, PipelineType type);
  // True when a pipeline drawing into `subpass` must declare two colour blend
  // attachment states.  graphicsRenderPass's subpass 0 carries the opaque capture
  // attachment, and VUID-VkGraphicsPipelineCreateInfo-renderPass-07609 then
  // requires attachmentCount to equal that subpass's colorAttachmentCount.
  // The count/compress pipelines are exempt: they draw into countRenderPass,
  // whose subpasses declare no attachments at all, so the rule does not reach
  // them -- the same escape hatch subpass 1 already relies on for the
  // transparent pipelines.  PIPELINE_OPAQUE is exempt too: it draws into
  // opaqueGraphicsRenderPass, whose subpass 0 has no capture attachment.
  bool usesCaptureAttachment(PipelineType type, int subpass) const;

  // Sample count for a pipeline of this type.  Derived from the type alone
  // because the two render passes differ but createPipelineSet fills the
  // OPAQUE and TRANSPARENT slots of each geometry array from *one* config: the
  // OPAQUE slot targets opaqueGraphicsRenderPass (msaaSamples) while the
  // TRANSPARENT slot targets graphicsRenderPass (single-sample), so no per-config
  // flag can express that.  At multisample == 1 everything is e1 anyway, so this
  // only changes behaviour for sessions that ask for MSAA > 1.
  vk::SampleCountFlagBits pipelineSamples(PipelineType type) const;

  template<typename V>
  void createGraphicsPipeline(PipelineType type, vk::UniquePipeline & graphicsPipeline, vk::PrimitiveTopology topology,
                              vk::PolygonMode fillMode, vk::ShaderModule vertexModule, vk::ShaderModule fragmentModule,
                              std::string const & name,
                              int graphicsSubpass, bool enableDepthWrite=true,
                              bool screenVertex=false);
  void createBlendPipeline();
  void createComputePipeline(
    vk::UniquePipelineLayout & layout,
    vk::UniquePipeline & pipeline,
    vk::ShaderModule computeModule,
    std::vector<vk::DescriptorSetLayout> const& descSetLayout
  );
  void createComputePipelineOnly(
    vk::PipelineLayout layout,
    vk::UniquePipeline & pipeline,
    vk::ShaderModule computeModule
  );
  void createComputePipelines();

  void createAttachments();

  void updateUniformBuffer(uint32_t currentImage);
  void updateBuffers();
  void drawPoints(FrameObject & object);
  void drawLines(FrameObject & object);
  void drawMaterials(FrameObject & object);
  void drawColors(FrameObject & object);
  void drawTriangles(FrameObject & object);
  void drawTransparent(FrameObject & object);
  void partialSums(FrameObject & object, bool timing=false);
  void resizeFragmentBuffer(FrameObject & object);
  void compressCount(FrameObject & object);
  void refreshBuffers(FrameObject & object, int imageIndex);
  void blendFrame(int imageIndex);
  void preDrawBuffers(FrameObject & object, int imageIndex);
  void drawBuffers(FrameObject & object, int imageIndex);
  void beginTransferRecording(FrameObject & object);
  void endAndSubmitTransfers(FrameObject & object, vk::Queue queue);
  void recreateSwapChain();
  void initializeSwapChainIfNeeded();
  vk::UniqueShaderModule createShaderModule(EShLanguage lang, std::string const & filename, std::vector<std::string> const & options);
  // Populate shaderModules.  A no-op after the first call: the shaders are
  // compiled once per session (see shaderModules).
  void createShaderModules();

  void cleanup();

  struct PipelineConfig {
    vk::PrimitiveTopology topology;
    vk::PolygonMode fillMode;
    // Shader modules (created once per session, see shaderModules) for the
    // OPAQUE, TRANSPARENT and COUNT pipeline variants of this set.
    vk::ShaderModule opaqueVert, opaqueFrag;
    vk::ShaderModule transVert, transFrag;
    vk::ShaderModule countVert, countFrag;
    std::string namePrefix;
    int graphicsSubpass;
    bool enableDepthWrite;
    // Empty vertex input state (screen-space shaders: compress, blend).
    bool screenVertex = false;
  };

  // Pick the (session-unique) shader modules for a pipeline variant.
  static void pipelineModulesForType(PipelineType type, PipelineConfig const& config,
                                     vk::ShaderModule& vertexModule, vk::ShaderModule& fragmentModule);

  template<typename V>
  void createGraphicsPipeline(PipelineType type, vk::UniquePipeline& graphicsPipeline, const PipelineConfig& config);
  void createGraphicsPipelines();

  template<typename V>
  void createPipelineSet(
    std::array<vk::UniquePipeline, PIPELINE_MAX>& pipelines,
    const PipelineConfig& config,
    PipelineType start = PIPELINE_OPAQUE,
    PipelineType end = PIPELINE_MAX
  );
};

} // namespace camp

#endif // HAVE_VULKAN
