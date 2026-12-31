use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
            inner: Arc::new(Inner { file, path }),
        })
    }

    /// Open the first DRM node whose driver reports itself as `rknpu`.
    pub fn open_default() -> io::Result<Self> {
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
            (if n.starts_with("render") { 0 } else { 1 }, n)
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
