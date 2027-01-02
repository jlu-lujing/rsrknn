//! NPU operator kernels.
//!
//! The driver keeps per-unit state between submits. A completed blocking job
//! leaves the units consistent for the *same* family of units, but switching
//! families (CNA conv vs DPU elementwise vs PPU pooling) needs one reset;
//! `RKNPU_ACT_RESET` costs ~107 ms, so we only reset on family changes.

use std::io;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::device::Device;

pub mod conv;
pub mod conv_i8;
pub mod eltwise;
pub mod gemm;
pub mod pool;
pub(crate) mod rk356x_conv;
pub(crate) mod rk356x_eltwise;
pub(crate) mod rk356x_gemm;

const FAMILY_NONE: u8 = 0;
pub(crate) const FAMILY_CNA: u8 = 1;
const FAMILY_EW: u8 = 2;
const FAMILY_PPU: u8 = 3;

static LAST_FAMILY: AtomicU8 = AtomicU8::new(FAMILY_NONE);

/// Reset the NPU when the op family changes (first submit always resets).
pub(crate) fn ensure_family(dev: &Device, family: u8) -> io::Result<()> {
    if LAST_FAMILY.swap(family, Ordering::AcqRel) != family {
        if std::env::var("RSRCNN_NO_RESET").as_deref() == Ok("1") {
            return Ok(());
        }
        dev.reset()?;
    }
    Ok(())
}
