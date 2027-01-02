use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Rockchip SoC / NPU generation the device belongs to.
///
/// The RK3566 and RK3568 share the single-core RKNPU1 block; the RK3588 has
/// the three-core RKNPU2 block with a different register layout.  Detection is
/// driven by the device-tree `compatible` string and can be checked against the
/// hardware version register returned by the driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Soc {
    #[default]
    Unknown,
    Rk3566,
    Rk3568,
    Rk3588,
}

impl Soc {
    /// Detect the SoC from the device-tree compatible string.
    pub fn detect() -> Self {
        for path in [
            "/proc/device-tree/compatible",
            "/sys/firmware/devicetree/base/compatible",
        ] {
            let Ok(bytes) = std::fs::read(path) else {
                continue;
            };
            if bytes.windows(b"rockchip,rk3588".len()).any(|w| w == b"rockchip,rk3588") {
                return Soc::Rk3588;
            }
            if bytes.windows(b"rockchip,rk3568".len()).any(|w| w == b"rockchip,rk3568") {
                return Soc::Rk3568;
            }
            if bytes.windows(b"rockchip,rk3566".len()).any(|w| w == b"rockchip,rk3566") {
                return Soc::Rk3566;
            }
        }
        Soc::Unknown
    }

    pub fn name(self) -> &'static str {
        match self {
            Soc::Rk3566 => "rk3566",
            Soc::Rk3568 => "rk3568",
            Soc::Rk3588 => "rk3588",
            Soc::Unknown => "unknown",
        }
    }

    /// RK3566/RK3568 share the single-core, `pc_data_amount_scale = 1` NPU.
    pub fn is_rk356x(self) -> bool {
        matches!(self, Soc::Rk3566 | Soc::Rk3568)
    }

    pub fn is_rk3588(self) -> bool {
        self == Soc::Rk3588
    }

    /// Number of NPU cores exposed by the vendor driver.
    pub fn npu_cores(self) -> u32 {
        match self {
            Soc::Rk3566 | Soc::Rk3568 => 1,
            Soc::Rk3588 => 3,
            Soc::Unknown => 1,
        }
    }

    /// Unit of `PC_REGISTER_AMOUNTS`: RK356x counts single 64-bit entries,
    /// RK3588 counts pairs of entries.  Mirrors `pc_data_amount_scale` in the
    /// kernel's per-SoC `rknpu_config`.
    pub fn pc_data_amount_scale(self) -> u32 {
        match self {
            Soc::Rk3566 | Soc::Rk3568 => 1,
            Soc::Rk3588 => 2,
            Soc::Unknown => 2,
        }
    }

    /// Number of 32 KiB CBUF banks.
    pub fn cbuf_banks(self) -> u32 {
        match self {
            Soc::Rk3566 | Soc::Rk3568 => 8,
            Soc::Rk3588 => 12,
            Soc::Unknown => 12,
        }
    }

    /// Memory allocation flags used by the vendor runtime for data buffers.
    pub fn data_alloc_flags(self) -> u32 {
        match self {
            Soc::Rk3566 | Soc::Rk3568 => {
                RKNPU_MEM_NON_CONTIGUOUS
                    | RKNPU_MEM_CACHEABLE
                    | RKNPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT
            }
            _ => RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU,
        }
    }

    /// Memory allocation flags for task descriptor buffers.
    pub fn task_alloc_flags(self) -> u32 {
        self.data_alloc_flags() | RKNPU_MEM_KERNEL_MAPPING
    }
}

use crate::buffer::Buffer;
use crate::ioctl::*;

/// Information reported by the DRM device node.
#[derive(Debug, Clone, Default)]
pub struct DeviceInfo {
    pub path: PathBuf,
    /// DRM driver name (`rknpu` for the vendor driver).
    pub name: String,
    pub date: String,
    pub desc: String,
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
    /// `RKNPU_GET_DRV_VERSION`: `major * 10000 + minor * 100 + patch`.
    pub driver_version: u32,
    pub hw_version: u32,
    pub iommu_enabled: bool,
    /// SoC/NPU generation detected from the device tree.
    pub soc: Soc,
    pub npu_cores: u32,
    pub pc_data_amount_scale: u32,
    pub cbuf_banks: u32,
}

impl DeviceInfo {
    /// Driver version as `(major, minor, patch)`.
    pub fn driver_version_tuple(&self) -> (u32, u32, u32) {
        let v = self.driver_version;
        (v / 10000, (v % 10000) / 100, v % 100)
    }
}

struct Inner {
    file: File,
    path: PathBuf,
    soc: Soc,
}

/// Handle to a DRM device node of the `rknpu` driver.
#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
}

impl Device {
    /// Open a specific DRM node, e.g. `/dev/dri/renderD129`.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        Ok(Self {
            inner: Arc::new(Inner {
                file,
                path,
                soc: Soc::detect(),
            }),
        })
    }

    /// Open the first DRM node whose driver reports itself as `rknpu`.
    ///
    /// On RK356x the vendor runtime uses the primary DRM card node; render
    /// nodes can get stuck after a failed job.  Keep the historical render
    /// node preference on RK3588.
    pub fn open_default() -> io::Result<Self> {
        let prefer_card = Soc::detect().is_rk356x();
        let mut candidates: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir("/dev/dri")? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("renderD") || name.starts_with("card") {
                candidates.push(entry.path());
            }
        }
        candidates.sort_by_key(|p| {
            let n = p
                .file_name()
                .map(|x| x.to_string_lossy().into_owned())
                .unwrap_or_default();
            let is_card = n.starts_with("card");
            let card_rank = if prefer_card {
                if is_card { 0 } else { 1 }
            } else if n.starts_with("render") {
                0
            } else {
                1
            };
            (card_rank, n)
        });
        let mut last_err = None;
        for path in candidates {
            match Self::open(&path) {
                Ok(dev) => match dev.drm_version() {
                    Ok(v) if v.name.to_lowercase().contains("rknpu") => return Ok(dev),
                    _ => continue,
                },
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "no rknpu DRM device found")
        }))
    }

    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    /// SoC / NPU generation detected when the node was opened.
    pub fn soc(&self) -> Soc {
        self.inner.soc
    }

    pub fn is_rk356x(&self) -> bool {
        self.inner.soc.is_rk356x()
    }

    pub fn is_rk3588(&self) -> bool {
        self.inner.soc.is_rk3588()
    }

    /// Profile-specific flags for NPU data buffers.
    pub fn data_alloc_flags(&self) -> u32 {
        self.inner.soc.data_alloc_flags()
    }

    /// Profile-specific flags for task descriptor buffers.
    pub fn task_alloc_flags(&self) -> u32 {
        self.inner.soc.task_alloc_flags()
    }

    /// Unit of `PC_REGISTER_AMOUNTS` for this SoC (1 on RK356x, 2 on RK3588).
    pub fn pc_data_amount_scale(&self) -> u32 {
        self.inner.soc.pc_data_amount_scale()
    }

    /// Number of NPU cores configured for this SoC.
    pub fn npu_cores(&self) -> u32 {
        self.inner.soc.npu_cores()
    }

    pub(crate) fn fd(&self) -> i32 {
        self.inner.file.as_raw_fd()
    }

    /// `DRM_IOCTL_VERSION`: driver name and DRM version of this node.
    pub fn drm_version(&self) -> io::Result<DrmVersionInfo> {
        let mut name = [0u8; 64];
        let mut date = [0u8; 64];
        let mut desc = [0u8; 256];
        let mut v = DrmVersion {
            version_major: 0,
            version_minor: 0,
            version_patchlevel: 0,
            name_len: name.len(),
            name: name.as_mut_ptr(),
            date_len: date.len(),
            date: date.as_mut_ptr(),
            desc_len: desc.len(),
            desc: desc.as_mut_ptr(),
        };
        let ret = unsafe { ioctl(self.fd(), DRM_IOCTL_VERSION, &mut v) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        fn cstr(buf: &[u8]) -> String {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..end]).into_owned()
        }
        Ok(DrmVersionInfo {
            version_major: v.version_major,
            version_minor: v.version_minor,
            version_patchlevel: v.version_patchlevel,
            name: cstr(&name),
            date: cstr(&date),
            desc: cstr(&desc),
        })
    }

    fn action(&self, flags: u32, value: u32) -> io::Result<u32> {
        let mut a = RknpuAction { flags, value };
        let ret = unsafe { ioctl(self.fd(), DRM_IOCTL_RKNPU_ACTION, &mut a) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(a.value)
    }

    pub fn driver_version(&self) -> io::Result<u32> {
        self.action(RKNPU_GET_DRV_VERSION, 0)
    }

    pub fn hw_version(&self) -> io::Result<u32> {
        self.action(RKNPU_GET_HW_VERSION, 0)
    }

    pub fn iommu_enabled(&self) -> io::Result<bool> {
        Ok(self.action(RKNPU_GET_IOMMU_EN, 0)? != 0)
    }

    /// `RKNPU_ACT_RESET`
    pub fn reset(&self) -> io::Result<()> {
        self.action(RKNPU_ACT_RESET, 0).map(|_| ())
    }

    /// Query frequency in Hz? (driver-defined encoding; informational)
    pub fn freq(&self) -> io::Result<u32> {
        self.action(RKNPU_GET_FREQ, 0)
    }

    /// Query SRAM sizes (bytes)
    pub fn total_sram_size(&self) -> io::Result<u32> {
        self.action(RKNPU_GET_TOTAL_SRAM_SIZE, 0)
    }

    pub fn free_sram_size(&self) -> io::Result<u32> {
        self.action(RKNPU_GET_FREE_SRAM_SIZE, 0)
    }

    pub fn info(&self) -> io::Result<DeviceInfo> {
        let v = self.drm_version()?;
        Ok(DeviceInfo {
            path: self.inner.path.clone(),
            name: v.name,
            date: v.date,
            desc: v.desc,
            version_major: v.version_major,
            version_minor: v.version_minor,
            version_patchlevel: v.version_patchlevel,
            driver_version: self.driver_version().unwrap_or(0),
            hw_version: self.hw_version().unwrap_or(0),
            iommu_enabled: self.iommu_enabled().unwrap_or(false),
            soc: self.inner.soc,
            npu_cores: self.inner.soc.npu_cores(),
            pc_data_amount_scale: self.inner.soc.pc_data_amount_scale(),
            cbuf_banks: self.inner.soc.cbuf_banks(),
        })
    }

    /// Allocate an NPU-visible buffer of `size` bytes (rounded up to 4 KiB).
    pub fn alloc(&self, size: usize, flags: u32) -> io::Result<Buffer> {
        let size = (size + 4095) & !4095;
        let mut req = RknpuMemCreate {
            flags,
            size: size as u64,
            iommu_domain_id: 0,
            ..Default::default()
        };
        let ret = unsafe { ioctl(self.fd(), DRM_IOCTL_RKNPU_MEM_CREATE, &mut req) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut map = RknpuMemMap {
            handle: req.handle,
            reserved: 0,
            offset: 0,
        };
        let ret = unsafe { ioctl(self.fd(), DRM_IOCTL_RKNPU_MEM_MAP, &mut map) };
        if ret < 0 {
            let err = io::Error::last_os_error();
            let mut d = RknpuMemDestroy {
                handle: req.handle,
                reserved: 0,
                obj_addr: req.obj_addr,
            };
            unsafe { ioctl(self.fd(), DRM_IOCTL_RKNPU_MEM_DESTROY, &mut d) };
            return Err(err);
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                self.fd(),
                map.offset as i64,
            )
        };
        if ptr == map_failed() {
            let err = io::Error::last_os_error();
            let mut d = RknpuMemDestroy {
                handle: req.handle,
                reserved: 0,
                obj_addr: req.obj_addr,
            };
            unsafe { ioctl(self.fd(), DRM_IOCTL_RKNPU_MEM_DESTROY, &mut d) };
            return Err(err);
        }
        Ok(Buffer::from_raw(self.clone(), req, size, ptr as *mut u8))
    }

    /// Submit a job described by `RknpuSubmit` (task array lives in an NPU buffer).
    pub fn submit(&self, submit: &mut RknpuSubmit) -> io::Result<()> {
        let ret = unsafe { ioctl(self.fd(), DRM_IOCTL_RKNPU_SUBMIT, submit) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Execute an ordered batch of phases synchronously in the driver.
    /// Returns the driver-measured hardware elapsed time in nanoseconds.
    pub fn submit_batch(
        &self,
        phases: &mut [RknpuSubmit],
        timeout_ms: u32,
    ) -> io::Result<i64> {
        if phases.is_empty() {
            return Ok(0);
        }
        let mut b = RknpuSubmitBatch {
            flags: 0,
            phase_count: phases.len() as u32,
            submits_addr: phases.as_mut_ptr() as u64,
            timeout: timeout_ms,
            reserved: 0,
            hw_elapse_time: 0,
        };
        let ret = unsafe { ioctl(self.fd(), DRM_IOCTL_RKNPU_SUBMIT_BATCH, &mut b) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(b.hw_elapse_time)
    }
}

/// Result of `DRM_IOCTL_VERSION`.
#[derive(Debug, Clone, Default)]
pub struct DrmVersionInfo {
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
    pub name: String,
    pub date: String,
    pub desc: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soc_profiles() {
        assert_eq!(Soc::Rk3566.name(), "rk3566");
        assert_eq!(Soc::Rk3588.name(), "rk3588");
        assert!(Soc::Rk3566.is_rk356x());
        assert!(!Soc::Rk3566.is_rk3588());
        assert_eq!(Soc::Rk3566.npu_cores(), 1);
        assert_eq!(Soc::Rk3588.npu_cores(), 3);
        assert_eq!(Soc::Rk3566.pc_data_amount_scale(), 1);
        assert_eq!(Soc::Rk3588.pc_data_amount_scale(), 2);
        assert_eq!(Soc::Rk3566.cbuf_banks(), 8);
        assert_eq!(Soc::Rk3588.cbuf_banks(), 12);
        assert_eq!(Soc::Rk3566.data_alloc_flags(), 0x403);
        assert_eq!(Soc::Rk3566.task_alloc_flags(), 0x40b);
    }
}
