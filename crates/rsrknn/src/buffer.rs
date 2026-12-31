use std::io;
use std::slice;

use crate::device::Device;
use crate::ioctl::*;

/// An NPU-visible buffer backed by an `rknpu` GEM object, mapped into the
/// process address space.
pub struct Buffer {
    dev: Device,
    handle: u32,
    obj_addr: u64,
    dma_addr: u64,
    size: usize,
    ptr: *mut u8,
}

impl Buffer {
    pub(crate) fn from_raw(
        dev: Device,
        req: RknpuMemCreate,
        size: usize,
        ptr: *mut u8,
    ) -> Self {
        Self {
            dev,
            handle: req.handle,
            obj_addr: req.obj_addr,
            dma_addr: req.dma_addr,
            size,
            ptr,
        }
    }

    pub fn handle(&self) -> u32 {
        self.handle
    }

    /// Kernel object address (used as the task object in submits).
    pub fn obj_addr(&self) -> u64 {
        self.obj_addr
    }

    /// DMA/IOVA address seen by the NPU.
    pub fn dma_addr(&self) -> u64 {
        self.dma_addr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.size) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// `DRM_IOCTL_RKNPU_MEM_SYNC` for the whole buffer.
    pub fn sync(&self, flags: u32) -> io::Result<()> {
        self.sync_range(flags, 0, self.size as u64)
    }

    /// `DRM_IOCTL_RKNPU_MEM_SYNC` for a byte range of the buffer.
    pub fn sync_range(&self, flags: u32, offset: u64, size: u64) -> io::Result<()> {
        let mut s = RknpuMemSync {
            flags,
            reserved: 0,
            obj_addr: self.obj_addr,
            offset,
            size,
        };
        let ret = unsafe { ioctl(self.dev.fd(), DRM_IOCTL_RKNPU_MEM_SYNC, &mut s) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn sync_to_device_range(&self, offset: usize, size: usize) -> io::Result<()> {
        if size == 0 {
            return Ok(());
        }
        self.sync_range(RKNPU_MEM_SYNC_TO_DEVICE, offset as u64, size as u64)
    }

    pub fn sync_from_device_range(&self, offset: usize, size: usize) -> io::Result<()> {
        if size == 0 {
            return Ok(());
        }
        self.sync_range(RKNPU_MEM_SYNC_FROM_DEVICE, offset as u64, size as u64)
    }

    pub fn sync_to_device(&self) -> io::Result<()> {
        self.sync(RKNPU_MEM_SYNC_TO_DEVICE)
    }

    pub fn sync_from_device(&self) -> io::Result<()> {
        self.sync(RKNPU_MEM_SYNC_FROM_DEVICE)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut core::ffi::c_void, self.size);
        }
        let mut d = RknpuMemDestroy {
            handle: self.handle,
            reserved: 0,
            obj_addr: self.obj_addr,
        };
        unsafe {
            ioctl(self.dev.fd(), DRM_IOCTL_RKNPU_MEM_DESTROY, &mut d);
        }
    }
}

// The mapped memory is process-wide; share the handle freely.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
