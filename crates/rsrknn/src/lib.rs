//! `rsrknn` — an open Rust stack for the Rockchip RK3588 NPU.
//!
//! This crate speaks the vendor `rknpu` DRM driver's ioctls directly and has no
//! dependency on Rockchip's closed-source `librknnrt`. It is the bottom layer of
//! the stack: device/memory/job submission now, NPU kernels and an ONNX-to-NPU
//! compiler on top of it.

pub mod half;
pub mod fast;
pub mod int8_plan;
pub mod ioctl;
pub mod onnx;
pub mod ops;
pub mod program;

mod buffer;
mod cpu_kernels;
mod device;

pub use buffer::Buffer;
pub use device::{Device, DeviceInfo, Soc};
