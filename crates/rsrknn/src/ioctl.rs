//! Raw ABI of the vendor `rknpu` DRM driver.
//!
//! Layouts and ioctl numbers mirror the kernel's `rknpu_ioctl.h` (GPL-2.0).
//! `rknpu` is a DRM driver, so everything goes through `/dev/dri/*` and the
//! ioctl request encodes the size of the argument structure.

use std::mem::size_of;

/// `_IOWR(type, nr, size)` for the generic Linux ioctl encoding.
pub const fn iowr(type_: u8, nr: u8, size: usize) -> u64 {
    (3u64 << 30) | ((size as u64) << 16) | ((type_ as u64) << 8) | (nr as u64)
}

// ---------------------------------------------------------------------------
// memory flags (`enum e_rknpu_mem_type`)
// ---------------------------------------------------------------------------

pub const RKNPU_MEM_CONTIGUOUS: u32 = 0 << 0;
pub const RKNPU_MEM_NON_CONTIGUOUS: u32 = 1 << 0;
pub const RKNPU_MEM_NON_CACHEABLE: u32 = 0 << 1;
pub const RKNPU_MEM_CACHEABLE: u32 = 1 << 1;
pub const RKNPU_MEM_WRITE_COMBINE: u32 = 1 << 2;
/// Required for the task buffer.
pub const RKNPU_MEM_KERNEL_MAPPING: u32 = 1 << 3;
pub const RKNPU_MEM_IOMMU: u32 = 1 << 4;
pub const RKNPU_MEM_ZEROING: u32 = 1 << 5;
pub const RKNPU_MEM_SECURE: u32 = 1 << 6;
pub const RKNPU_MEM_DMA32: u32 = 1 << 7;
pub const RKNPU_MEM_TRY_ALLOC_SRAM: u32 = 1 << 8;
pub const RKNPU_MEM_TRY_ALLOC_NBUF: u32 = 1 << 9;
pub const RKNPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT: u32 = 1 << 10;

// ---------------------------------------------------------------------------
// sync flags (`enum e_rknpu_mem_sync_mode`)
// ---------------------------------------------------------------------------

pub const RKNPU_MEM_SYNC_TO_DEVICE: u32 = 1 << 0;
pub const RKNPU_MEM_SYNC_FROM_DEVICE: u32 = 1 << 1;

// ---------------------------------------------------------------------------
// job flags (`enum e_rknpu_job_mode`)
// ---------------------------------------------------------------------------

pub const RKNPU_JOB_SLAVE: u32 = 0 << 0;
pub const RKNPU_JOB_PC: u32 = 1 << 0;
pub const RKNPU_JOB_BLOCK: u32 = 0 << 1;
pub const RKNPU_JOB_NONBLOCK: u32 = 1 << 1;
pub const RKNPU_JOB_PINGPONG: u32 = 1 << 2;
pub const RKNPU_JOB_FENCE_IN: u32 = 1 << 3;
pub const RKNPU_JOB_FENCE_OUT: u32 = 1 << 4;

// ---------------------------------------------------------------------------
// actions (`enum e_rknpu_action`)
// ---------------------------------------------------------------------------

pub const RKNPU_GET_HW_VERSION: u32 = 0;
pub const RKNPU_GET_DRV_VERSION: u32 = 1;
pub const RKNPU_GET_FREQ: u32 = 2;
pub const RKNPU_SET_FREQ: u32 = 3;
pub const RKNPU_GET_VOLT: u32 = 4;
pub const RKNPU_SET_VOLT: u32 = 5;
pub const RKNPU_ACT_RESET: u32 = 6;
pub const RKNPU_GET_IOMMU_EN: u32 = 18;
pub const RKNPU_POWER_ON: u32 = 20;
pub const RKNPU_POWER_OFF: u32 = 21;
pub const RKNPU_GET_TOTAL_SRAM_SIZE: u32 = 22;
pub const RKNPU_GET_FREE_SRAM_SIZE: u32 = 23;
pub const RKNPU_GET_IOMMU_DOMAIN_ID: u32 = 24;
pub const RKNPU_SET_IOMMU_DOMAIN_ID: u32 = 25;

/// `MAJOR * 10000 + MINOR * 100 + PATCHLEVEL`
pub const fn drv_version_code(major: u32, minor: u32, patch: u32) -> u32 {
    major * 10000 + minor * 100 + patch
}

// ---------------------------------------------------------------------------
// DRM core ioctl: DRM_IOCTL_VERSION
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DrmVersion {
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
    pub name_len: usize,
    pub name: *mut u8,
    pub date_len: usize,
    pub date: *mut u8,
    pub desc_len: usize,
    pub desc: *mut u8,
}

pub const DRM_IOCTL_VERSION: u64 = iowr(b'd', 0x00, size_of::<DrmVersion>());

// ---------------------------------------------------------------------------
// rknpu ioctls
// ---------------------------------------------------------------------------

const DRM_COMMAND_BASE: u8 = 0x40;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuMemCreate {
    pub handle: u32,
    pub flags: u32,
    pub size: u64,
    pub obj_addr: u64,
    pub dma_addr: u64,
    pub sram_size: u64,
    pub iommu_domain_id: i32,
    pub core_mask: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuMemMap {
    pub handle: u32,
    pub reserved: u32,
    pub offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuMemDestroy {
    pub handle: u32,
    pub reserved: u32,
    pub obj_addr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuMemSync {
    pub flags: u32,
    pub reserved: u32,
    pub obj_addr: u64,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuAction {
    pub flags: u32,
    pub value: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuTask {
    pub flags: u32,
    pub op_idx: u32,
    pub enable_mask: u32,
    pub int_mask: u32,
    pub int_clear: u32,
    pub int_status: u32,
    pub regcfg_amount: u32,
    pub regcfg_offset: u32,
    pub regcmd_addr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuSubcoreTask {
    pub task_start: u32,
    pub task_number: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuSubmit {
    pub flags: u32,
    pub timeout: u32,
    pub task_start: u32,
    pub task_number: u32,
    pub task_counter: u32,
    pub priority: i32,
    pub task_obj_addr: u64,
    pub iommu_domain_id: u32,
    pub reserved: u32,
    pub task_base_addr: u64,
    pub hw_elapse_time: i64,
    pub core_mask: u32,
    pub fence_fd: i32,
    pub subcore_task: [RknpuSubcoreTask; 5],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RknpuSubmitBatch {
    pub flags: u32,
    pub phase_count: u32,
    pub submits_addr: u64,
    pub timeout: u32,
    pub reserved: u32,
    pub hw_elapse_time: i64,
}

pub const DRM_IOCTL_RKNPU_ACTION: u64 = iowr(b'd', DRM_COMMAND_BASE + 0x00, size_of::<RknpuAction>());
pub const DRM_IOCTL_RKNPU_SUBMIT: u64 = iowr(b'd', DRM_COMMAND_BASE + 0x01, size_of::<RknpuSubmit>());
pub const DRM_IOCTL_RKNPU_SUBMIT_BATCH: u64 = iowr(b'd', DRM_COMMAND_BASE + 0x06, size_of::<RknpuSubmitBatch>());
pub const DRM_IOCTL_RKNPU_MEM_CREATE: u64 =
    iowr(b'd', DRM_COMMAND_BASE + 0x02, size_of::<RknpuMemCreate>());
pub const DRM_IOCTL_RKNPU_MEM_MAP: u64 =
    iowr(b'd', DRM_COMMAND_BASE + 0x03, size_of::<RknpuMemMap>());
pub const DRM_IOCTL_RKNPU_MEM_DESTROY: u64 =
    iowr(b'd', DRM_COMMAND_BASE + 0x04, size_of::<RknpuMemDestroy>());
pub const DRM_IOCTL_RKNPU_MEM_SYNC: u64 =
    iowr(b'd', DRM_COMMAND_BASE + 0x05, size_of::<RknpuMemSync>());

unsafe extern "C" {
    pub fn ioctl(fd: i32, request: u64, ...) -> i32;
    pub fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    pub fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
}

pub const PROT_READ: i32 = 0x1;
pub const PROT_WRITE: i32 = 0x2;
pub const MAP_SHARED: i32 = 0x01;

pub fn map_failed() -> *mut core::ffi::c_void {
    usize::MAX as *mut core::ffi::c_void
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn struct_sizes_match_kernel_abi() {
        assert_eq!(size_of::<RknpuMemCreate>(), 48);
        assert_eq!(size_of::<RknpuMemMap>(), 16);
        assert_eq!(size_of::<RknpuMemDestroy>(), 16);
        assert_eq!(size_of::<RknpuMemSync>(), 32);
        assert_eq!(size_of::<RknpuAction>(), 8);
        assert_eq!(size_of::<RknpuTask>(), 40);
        assert_eq!(size_of::<RknpuSubcoreTask>(), 8);
        assert_eq!(size_of::<RknpuSubmit>(), 104);
        assert_eq!(size_of::<RknpuSubmitBatch>(), 32);
        assert_eq!(size_of::<DrmVersion>(), 64);
        assert_eq!(DRM_IOCTL_RKNPU_MEM_CREATE, (3u64 << 30) | (48 << 16) | (b'd' as u64) << 8 | 0x42);
        assert_eq!(DRM_IOCTL_RKNPU_SUBMIT, (3u64 << 30) | (104 << 16) | (b'd' as u64) << 8 | 0x41);
        assert_eq!(DRM_IOCTL_RKNPU_SUBMIT_BATCH, (3u64 << 30) | (32 << 16) | (b'd' as u64) << 8 | 0x46);
    }
}
