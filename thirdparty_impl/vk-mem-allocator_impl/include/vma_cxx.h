/**
 * @file vma_cxx.h
 * @author Supakorn "Jamie" Rassameemasmuang (jamievlin [at] outlook.com)
 * @brief C++ utility classes for VulkanMemoryAllocator
 */

#pragma once
#include <vulkan/vulkan.hpp>
#include <vk_mem_alloc.h>

namespace vma
{
namespace cxx
{
class UniqueBuffer
{
public:
  [[maybe_unused]]
  UniqueBuffer() = default;
  UniqueBuffer(VmaAllocator const& allocator, VmaAllocation const& alloc, VkBuffer const& buf);
  ~UniqueBuffer();

  UniqueBuffer(UniqueBuffer const&) = delete;
  UniqueBuffer& operator=(UniqueBuffer const&) = delete;

  UniqueBuffer(UniqueBuffer&& other) noexcept;
  UniqueBuffer& operator=(UniqueBuffer&& other) noexcept;

  [[nodiscard]]
  VkBuffer getBuffer() const;

  [[nodiscard]]
  VmaAllocation getAllocation() const;

  [[nodiscard]]
  VmaAllocator getAllocator() const;

private:
  VmaAllocator _allocator= VK_NULL_HANDLE;
  VkBuffer _buffer= VK_NULL_HANDLE;
  VmaAllocation _allocation = VK_NULL_HANDLE;
};

class MemoryMapperLock
{
public:
  MemoryMapperLock(UniqueBuffer const& buffer);
  ~MemoryMapperLock();

  MemoryMapperLock(MemoryMapperLock const&) = delete;
  MemoryMapperLock& operator=(MemoryMapperLock const&) = delete;

  MemoryMapperLock(MemoryMapperLock&& other) = delete;
  MemoryMapperLock& operator=(MemoryMapperLock&& other) = delete;

  template<typename T=uint32_t>
  [[nodiscard]]
  T* getCopyPtr() const
  {
    return reinterpret_cast<T*>(copyPtr);
  }

  // Invalidate the mapped memory to ensure we get the latest data from GPU
  void invalidate() const
  {
    vmaInvalidateAllocation(sourceBuffer->getAllocator(), sourceBuffer->getAllocation(), 0, VK_WHOLE_SIZE);
  }

  // Push host writes out to the device. Required by the Vulkan specification
  // for memory types that lack VK_MEMORY_PROPERTY_HOST_COHERENT_BIT; VMA
  // ignores the call when the allocation is coherent, so it is safe to use
  // unconditionally.
  void flush() const
  {
    vmaFlushAllocation(sourceBuffer->getAllocator(), sourceBuffer->getAllocation(), 0, VK_WHOLE_SIZE);
  }

private:
  UniqueBuffer const* sourceBuffer;
  void* copyPtr=nullptr;
};

class UniqueImage
{
public:
  [[maybe_unused]]
  UniqueImage() = default;
  UniqueImage(VmaAllocator const& allocator, VkImage const& image, VmaAllocation const& allocation);
  ~UniqueImage();

  UniqueImage(UniqueImage const&) = delete;
  UniqueImage& operator=(UniqueImage const&) = delete;

  UniqueImage(UniqueImage&& other) noexcept;
  UniqueImage& operator=(UniqueImage&& other) noexcept;

  [[nodiscard]]
  VkImage getImage() const;

  // Destroy the image (if any) and return to the empty state.
  void reset();

private:
  VmaAllocator _allocator= VK_NULL_HANDLE;
  VkImage _image= VK_NULL_HANDLE;
  VmaAllocation _allocation= VK_NULL_HANDLE;
};


class UniqueAllocator
{
public:
  [[maybe_unused]]
  UniqueAllocator() = default;
  UniqueAllocator(VmaAllocatorCreateInfo const& vmaAllocatorCreateInfo);
  ~UniqueAllocator();

  // no copy operations
  UniqueAllocator(UniqueAllocator const&) = delete;
  UniqueAllocator& operator=(UniqueAllocator const&) = delete;

  UniqueAllocator(UniqueAllocator&& other) noexcept;
  UniqueAllocator& operator=(UniqueAllocator&& other) noexcept;

  [[nodiscard]]
  VmaAllocator getAllocator() const;

  [[nodiscard]]
  UniqueBuffer createBuffer(VkBufferCreateInfo const& bufferCreateInfo, VmaAllocationCreateInfo const& allocInfo, VkDeviceSize alignment = 16);

  [[nodiscard]]
  UniqueImage createImage(VkImageCreateInfo const& imgCreateInfo, VmaAllocationCreateInfo const& allocInfo);

private:
  VmaAllocator _allocator = VK_NULL_HANDLE;
};

//

}
}
