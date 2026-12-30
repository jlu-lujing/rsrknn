//! Rust access to the Rockchip RK3588 NPU through the vendor `rknpu` DRM driver.
//!
//! This crate speaks the driver's DRM ioctls directly and has no dependency on
//! Rockchip's closed-source `librknnrt`. It is the bottom layer of the
//! `rknn-open` stack: device/memory/job submission now, NPU kernels and an
//! ONNX-to-NPU compiler on top of it.

pub mod ioctl;

mod buffer;
mod device;

pub use buffer::Buffer;
pub use device::{Device, DeviceInfo};
