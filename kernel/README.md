# rknpu kernel driver patch (batch submit / cross-core phase barrier)

`0001-rknpu-batch-submit-sync.patch` applies to the Rockchip `drivers/rknpu`
driver in the T6 BSP kernel tree (`6.1.141`, driver 0.9.8).

What it changes:
- Commit-time register writes use `writel_relaxed` with an explicit `dma_wmb()`
  before `PC_OP_EN`, instead of a full device write barrier before every MMIO
  write.
- IRQ handler status/clear accesses are relaxed; async jobs no longer wake the
  blocking wait queue.
- Adds `DRM_IOCTL_RKNPU_SUBMIT_BATCH` (nr 0x46, driver version bumped to
  0.9.9): execute an array of `struct rknpu_submit` phases synchronously in one
  ioctl.  All cores complete each phase before the next phase is programmed;
  completion is polled in the calling context with the NPU IRQ lines
  temporarily disabled, avoiding per-phase job allocation/IRQ handling and
  providing a cheap driver-side cross-core barrier (~2.5 us per phase).

Build / install (on the T6 BSP kernel tree):

```sh
cd ~/kernel-rockchip
git apply /path/to/0001-rknpu-batch-submit-sync.patch
make ARCH=arm64 M=drivers/rknpu modules -j8
sudo cp drivers/rknpu/rknpu.ko /lib/modules/6.1.141/kernel/drivers/rknpu/rknpu.ko
sudo reboot
```

`rsrknn` detects the driver version (>= 0.9.9) and enables batched execution
plus the batch-aware int8 plan defaults automatically.  `RSRCNN_I8_BATCH=0`
forces the legacy per-step path; `RSRCNN_I8_BATCH=1` forces batch planning when
the ioctl is available.

Note: the batch executor currently requires the NPU queue to be idle (`-EBUSY`
otherwise); rsrknn falls back to the legacy path on that error.  It also
disables the registered NPU IRQ lines for the duration of the batch, so it is
intended for exclusive inference use.
