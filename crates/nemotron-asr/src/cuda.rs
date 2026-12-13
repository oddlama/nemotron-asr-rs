//! Keeps GPU memory once it was allocated.
//!
//! candle allocates every tensor from the device's default stream-ordered memory pool
//! (`cuMemAllocAsync`). Its release threshold is zero, so at every synchronization (the
//! decoder synchronizes per token) memory no tensor uses goes back to the driver: each request
//! allocates anew, and VRAM that another process takes in between makes a request fail.
//! [`retain_memory`] raises the threshold so the pool keeps what it reserved; after
//! [`Model::warm_up`](crate::Model::warm_up) ran the largest computation, requests are
//! served from memory the process already holds.
#![allow(unsafe_code)]

use candle_core::Device;
use candle_core::cuda_backend::cudarc::driver::{DriverError, result, sys};

use crate::error::Result;

/// The memory of a device's default pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolUsage {
    /// Bytes the pool holds from the driver.
    pub reserved: u64,
    /// Bytes live tensors use.
    pub used: u64,
    /// The most bytes live tensors ever used.
    pub used_high: u64,
}

fn driver_error(e: DriverError) -> crate::Error {
    candle_core::Error::wrap(e).into()
}

/// The default memory pool of a CUDA device with stream-ordered allocation, bound to this
/// thread.
fn default_pool(device: &Device) -> Result<Option<sys::CUmemoryPool>> {
    let Device::Cuda(cuda) = device else {
        return Ok(None);
    };
    let stream = cuda.cuda_stream();
    let context = stream.context();
    if !context.has_async_alloc() {
        return Ok(None);
    }
    context.bind_to_thread().map_err(driver_error)?;
    // SAFETY: the device handle comes from the live context candle opened.
    let pool = unsafe { result::device::get_default_mem_pool(context.cu_device()) }
        .map_err(driver_error)?;
    Ok(Some(pool))
}

/// Makes the device's default pool keep all memory it reserves. Returns whether `device`
/// has such a pool (a CUDA device with stream-ordered allocation).
///
/// # Errors
/// On a driver error.
pub fn retain_memory(device: &Device) -> Result<bool> {
    let Some(pool) = default_pool(device)? else {
        return Ok(false);
    };
    let mut threshold: sys::cuuint64_t = u64::MAX;
    // SAFETY: `pool` is the device's default pool, valid as long as the context; the
    // release threshold attribute is a `cuuint64_t`, which `threshold` is.
    unsafe {
        result::mem_pool::set_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&raw mut threshold).cast(),
        )
    }
    .map_err(driver_error)?;
    Ok(true)
}

/// The memory of the device's default pool, if it has one.
///
/// # Errors
/// On a driver error.
pub fn pool_usage(device: &Device) -> Result<Option<PoolUsage>> {
    let Some(pool) = default_pool(device)? else {
        return Ok(None);
    };
    let attribute = |attribute: sys::CUmemPool_attribute| -> Result<u64> {
        let mut value: sys::cuuint64_t = 0;
        // SAFETY: as in `retain_memory`; these attributes are `cuuint64_t`s too.
        unsafe { result::mem_pool::get_attribute(pool, attribute, (&raw mut value).cast()) }
            .map_err(driver_error)?;
        Ok(value)
    };
    Ok(Some(PoolUsage {
        reserved: attribute(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
        used: attribute(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
        used_high: attribute(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
    }))
}
