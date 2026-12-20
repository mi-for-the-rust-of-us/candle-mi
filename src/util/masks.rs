// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared attention mask utilities for candle-mi.
//!
//! Provides cached causal, sliding-window and bidirectional masks, and
//! generation masks, used across all model backends. Every mask is built on
//! its device by tensor kernels, not as a host buffer uploaded to it.
//!
//! ## Caching Strategy
//!
//! A mask is `[1, 1, seq_len, seq_len]`, so `4 * seq_len * seq_len` bytes in
//! `F32` (16 MB at `seq_len` = 2048, 27 MB at 2600). Rebuilding it on every
//! forward pass is wasteful, so causal and bidirectional masks are cached by
//! `(seq_len, device_location, dtype)` and sliding-window masks by
//! `(seq_len, window, device_location, dtype)`, one cache per kind. A hit is a
//! shallow clone (an `Arc` bump, no data copy).
//!
//! Each cache is **bounded**: it keeps at most [`mask_cache_capacity`] masks
//! (default [`DEFAULT_MASK_CACHE_CAPACITY`]) and evicts the least recently used
//! one past that bound. A fixed-width caller (a trainer) builds one mask and
//! reuses it; a caller whose lengths vary (a reader over rows of different
//! lengths) keeps at most that many masks, not one per distinct length.
//!
//! Three controls:
//! - [`set_mask_cache_capacity`] changes the bound; `0` disables caching.
//! - [`clear_mask_caches`] empties the three caches.
//! - [`HookSpec::without_mask_cache`](crate::HookSpec::without_mask_cache)
//!   opts one forward pass out of the caches (neither read nor filled).
//!
//! Within one forward pass, every layer shares one mask of each kind, held by
//! the pass ([`ForwardMasks`]) for its duration, whether or not the caches are
//! used. The built-in backbones use it, and so can a custom backend.
//!
//! None of them changes a mask value, so none of them changes a forward's
//! output.

use std::collections::VecDeque;
use std::sync::Mutex;

use candle_core::{DType, Device, DeviceLocation, Tensor};

use crate::error::{MIError, Result};

/// Default capacity of each mask cache, in masks.
///
/// Covers a fixed-width trainer (one length) with room to spare, and bounds a
/// variable-length reader to at most this many masks per cache.
pub const DEFAULT_MASK_CACHE_CAPACITY: usize = 8;

/// Key of the causal and bidirectional caches:
/// `(seq_len, device_location, dtype)`.
///
/// `DeviceLocation` rather than `Device`, so that masks on different GPUs are
/// cached independently.
type MaskKey = (usize, DeviceLocation, DType);

/// Key of the sliding-window cache:
/// `(seq_len, window, device_location, dtype)`.
type WindowMaskKey = (usize, usize, DeviceLocation, DType);

/// A small least-recently-used cache of masks, keyed by `K`.
///
/// A linear scan over a `VecDeque` (most recently used at the back): at the
/// default capacity of 8 entries this is cheaper than hashing, and it needs no
/// dependency.
#[derive(Debug)]
struct MaskLru<K> {
    /// Maximum number of masks kept; `0` keeps none.
    capacity: usize,
    /// Cached masks, least recently used at the front.
    entries: VecDeque<(K, Tensor)>,
}

impl<K: PartialEq> MaskLru<K> {
    /// An empty cache holding at most `capacity` masks.
    const fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
        }
    }

    /// The cached mask for `key`, marked as the most recently used.
    fn get(&mut self, key: &K) -> Option<Tensor> {
        let position = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(position)?;
        let mask = entry.1.clone(); // Shallow clone (Arc bump, no data copy)
        self.entries.push_back(entry);
        Some(mask)
    }

    /// Store `mask` under `key` as the most recently used, evicting the least
    /// recently used masks past the capacity. Stores nothing at capacity `0`.
    fn insert(&mut self, key: K, mask: Tensor) {
        if self.capacity == 0 {
            return;
        }
        if let Some(position) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(position);
        }
        self.entries.push_back((key, mask));
        self.evict_to_capacity();
    }

    /// Change the capacity, evicting the least recently used masks at once if
    /// the cache now holds more than `capacity`.
    fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
        self.evict_to_capacity();
    }

    /// Drop the least recently used masks until at most `capacity` remain.
    fn evict_to_capacity(&mut self) {
        let excess = self.entries.len().saturating_sub(self.capacity);
        self.entries.drain(..excess);
    }

    /// Drop every cached mask; the capacity is unchanged.
    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Cache of causal masks (see the module's "Caching Strategy").
static CAUSAL_MASK_CACHE: Mutex<MaskLru<MaskKey>> =
    Mutex::new(MaskLru::new(DEFAULT_MASK_CACHE_CAPACITY));

/// Cache of bidirectional (all-zeros) masks, keyed identically to the causal
/// cache. Bidirectional masks share the causal masks' key shape but never the
/// same values, so they live in a separate cache.
static BIDIRECTIONAL_MASK_CACHE: Mutex<MaskLru<MaskKey>> =
    Mutex::new(MaskLru::new(DEFAULT_MASK_CACHE_CAPACITY));

/// Cache of sliding-window causal masks, keyed by the window as well. A
/// sliding-window model has one window, so a fixed-width caller still holds
/// one mask here.
static SLIDING_WINDOW_MASK_CACHE: Mutex<MaskLru<WindowMaskKey>> =
    Mutex::new(MaskLru::new(DEFAULT_MASK_CACHE_CAPACITY));

/// Acquire a mask cache lock, mapping poison errors to [`MIError`].
fn lock_cache<K>(
    cache: &'static Mutex<MaskLru<K>>,
) -> Result<std::sync::MutexGuard<'static, MaskLru<K>>> {
    cache
        .lock()
        .map_err(|e| MIError::Hook(format!("mask cache lock poisoned: {e}")))
}

/// Return the mask for `key` from `cache`, building and storing it on a miss.
///
/// The lock is not held while `build` runs, so two threads missing on the same
/// key may both build it; both results are identical and the second insert
/// replaces the first.
fn cached_mask<K: PartialEq>(
    cache: &'static Mutex<MaskLru<K>>,
    key: K,
    build: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    // The guard is a temporary of this statement, so the lock is released
    // before `build` runs.
    let cached = lock_cache(cache)?.get(&key);
    if let Some(cached) = cached {
        return Ok(cached);
    }
    let mask = build()?;
    lock_cache(cache)?.insert(key, mask.clone());
    Ok(mask)
}

/// Build an additive attention mask on `device`, without consulting or
/// filling any cache.
///
/// Query row `i` sits at absolute position `row_offset + i` and key column `j`
/// at position `j`. The mask is `0.0` where row `i` may attend to column `j`,
/// that is `j <= row_offset + i` and, when `window` is `Some(w)`,
/// `row_offset + i <= j + w`; it is `-inf` everywhere else.
///
/// The `rows x cols` matrix is built by device kernels (`arange` position
/// vectors, compared and selected with `where_cond`), not as a host buffer
/// uploaded to the device: only the position vectors are built on the host,
/// `rows + cols` `u32` values (`rows + 2 * cols` with a window). The values are computed in `F32` and then
/// converted to `dtype`, as the host builders this replaces did; `0.0` and
/// `-inf` are exact in every floating dtype.
///
/// # Shapes
///
/// - returns: `[1, 1, rows, cols]`
///
/// # Errors
///
/// Returns [`MIError::Config`] if a position does not fit in `u32`.
/// Returns [`MIError::Model`] if tensor creation fails.
fn build_band_mask(
    rows: usize,
    cols: usize,
    row_offset: usize,
    window: Option<usize>,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    // An empty mask has no values to compute, and a zero-element kernel
    // launch is an invalid argument on CUDA (MEASURED: `CUDA_ERROR_INVALID_VALUE`).
    if rows == 0 || cols == 0 {
        return Ok(Tensor::zeros((1, 1, rows, cols), dtype, device)?);
    }
    let queries = arange_u32(row_offset, rows, device)?
        .reshape((rows, 1))?
        .broadcast_as((rows, cols))?;
    let keys = arange_u32(0, cols, device)?
        .reshape((1, cols))?
        .broadcast_as((rows, cols))?;
    let zeros = Tensor::new(0.0_f32, device)?.broadcast_as((rows, cols))?;
    let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?.broadcast_as((rows, cols))?;

    // Causal bound: key `j` at or before the query's position.
    let mut mask = keys.le(&queries)?.where_cond(&zeros, &neg_inf)?;
    if let Some(window) = window {
        // Window bound, as `query <= key + window` so no `u32` subtraction
        // can underflow.
        let shifted_keys = arange_u32(window, cols, device)?
            .reshape((1, cols))?
            .broadcast_as((rows, cols))?;
        mask = queries.le(&shifted_keys)?.where_cond(&mask, &neg_inf)?;
    }
    Ok(mask.to_dtype(dtype)?.reshape((1, 1, rows, cols))?)
}

/// The `len` positions `start..start + len` as a `u32` vector on `device`.
///
/// # Shapes
///
/// - returns: `[len]`
///
/// # Errors
///
/// Returns [`MIError::Config`] if `start + len` does not fit in `u32`.
/// Returns [`MIError::Model`] if tensor creation fails.
fn arange_u32(start: usize, len: usize, device: &Device) -> Result<Tensor> {
    let end = start
        .checked_add(len)
        .and_then(|end| u32::try_from(end).ok())
        .ok_or_else(|| {
            MIError::Config(format!(
                "mask position {start} + {len} out of range (max {})",
                u32::MAX
            ))
        })?;
    // `start <= end`, so it fits too.
    let start = u32::try_from(start)
        .map_err(|e| MIError::Config(format!("mask position {start} out of range: {e}")))?;
    Ok(Tensor::arange(start, end, device)?)
}

/// Build a causal mask on the device, without consulting or filling the cache.
///
/// # Shapes
///
/// - returns: `[1, 1, seq_len, seq_len]`
///
/// # Errors
///
/// Returns [`MIError::Config`] if `seq_len` does not fit in `u32`.
/// Returns [`MIError::Model`] if tensor creation fails.
pub fn build_causal_mask(seq_len: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    build_band_mask(seq_len, seq_len, 0, None, device, dtype)
}

/// Build a bidirectional (all-zeros) mask without consulting or filling the
/// cache.
///
/// # Shapes
///
/// - returns: `[1, 1, seq_len, seq_len]` (all `0.0`)
///
/// # Errors
///
/// Returns [`MIError::Model`] if tensor creation fails.
pub fn build_bidirectional_mask(seq_len: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    // All-zeros mask: adding it to the attention scores is a no-op, i.e. full
    // bidirectional attention.
    Ok(Tensor::zeros((1, 1, seq_len, seq_len), dtype, device)?)
}

/// Build a sliding-window causal mask on the device, without consulting or
/// filling the cache (see [`create_sliding_window_mask`]).
///
/// Position `i` attends to `j` when `j <= i` and `i - j <= window`; every
/// other entry is `-inf`. Any `window` of `seq_len - 1` or more gives the
/// causal mask, so the window is clamped to `seq_len` first: a configured
/// window far larger than the sequence (up to `usize::MAX`) is not an error.
///
/// # Shapes
///
/// - returns: `[1, 1, seq_len, seq_len]`
///
/// # Errors
///
/// Returns [`MIError::Config`] if `2 * seq_len` does not fit in `u32`.
/// Returns [`MIError::Model`] if tensor creation fails.
pub fn build_sliding_window_mask(
    seq_len: usize,
    window: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let window = window.min(seq_len);
    build_band_mask(seq_len, seq_len, 0, Some(window), device, dtype)
}

/// The attention masks of one forward pass, built on first use and shared by
/// all its layers.
///
/// A backbone creates one per forward pass and asks it for a mask at each
/// layer. The first request builds the mask, through the process-wide cache
/// unless the forward's [`HookSpec`](crate::HookSpec) opted out
/// ([`HookSpec::without_mask_cache`](crate::HookSpec::without_mask_cache));
/// every later request returns the same tensor (an `Arc` bump). A pass that
/// never asks (a fused attention path) builds nothing.
///
/// A request that differs from the held mask (another device or dtype, or for
/// the sliding-window mask another window) builds a fresh mask for that
/// request rather than return a mismatched one.
///
/// The built-in backbones all use it. A custom
/// [`MIBackend`](crate::MIBackend) uses it the same way to honor
/// [`HookSpec::without_mask_cache`](crate::HookSpec::without_mask_cache)
/// without building its own masks.
///
/// It lives for one forward pass: create it from that pass's
/// [`HookSpec`](crate::HookSpec) and drop it with the pass. It is `Send` but
/// not `Sync` (its cells are filled through `&self`), so one pass's layers
/// share it on one thread.
///
/// # Example
///
/// ```
/// use candle_core::{DType, Device};
/// use candle_mi::{ForwardMasks, HookSpec};
///
/// let hooks = HookSpec::new();
/// let masks = ForwardMasks::new(4, &hooks);
/// let device = Device::Cpu;
///
/// let layer_0 = masks.causal(&device, DType::F32)?;
/// let layer_1 = masks.causal(&device, DType::F32)?;
/// assert_eq!(layer_0.dims(), &[1, 1, 4, 4]);
/// // Every layer gets the same tensor, built once.
/// assert_eq!(layer_0.id(), layer_1.id());
/// # Ok::<(), candle_mi::MIError>(())
/// ```
#[derive(Debug)]
pub struct ForwardMasks {
    /// Sequence length of the forward pass (both mask dimensions).
    seq_len: usize,
    /// Whether the process-wide mask caches may be read and filled.
    use_cache: bool,
    /// The causal mask, once built.
    causal: std::cell::OnceCell<Tensor>,
    /// The bidirectional (all-zeros) mask, once built.
    bidirectional: std::cell::OnceCell<Tensor>,
    /// The sliding-window mask, once built.
    sliding_window: std::cell::OnceCell<Tensor>,
    /// The window the held sliding-window mask was built for.
    window: std::cell::OnceCell<usize>,
}

impl ForwardMasks {
    /// Masks for a forward pass over `seq_len` positions, honoring the
    /// mask-cache setting of `hooks`
    /// ([`HookSpec::uses_mask_cache`](crate::HookSpec::uses_mask_cache)).
    /// Builds nothing until a mask is requested.
    #[must_use]
    pub const fn new(seq_len: usize, hooks: &crate::HookSpec) -> Self {
        Self {
            seq_len,
            use_cache: hooks.uses_mask_cache(),
            causal: std::cell::OnceCell::new(),
            bidirectional: std::cell::OnceCell::new(),
            sliding_window: std::cell::OnceCell::new(),
            window: std::cell::OnceCell::new(),
        }
    }

    /// The causal mask of this pass (see [`create_causal_mask`]).
    ///
    /// # Shapes
    ///
    /// - returns: `[1, 1, seq_len, seq_len]`
    ///
    /// # Errors
    ///
    /// Returns [`MIError::Config`] if `seq_len` does not fit in `u32`.
    /// Returns [`MIError::Model`] if tensor creation fails.
    /// Returns [`MIError::Hook`] if the cache lock is poisoned.
    pub fn causal(&self, device: &Device, dtype: DType) -> Result<Tensor> {
        let seq_len = self.seq_len;
        held(&self.causal, device, dtype, || {
            if self.use_cache {
                create_causal_mask(seq_len, device, dtype)
            } else {
                build_causal_mask(seq_len, device, dtype)
            }
        })
    }

    /// The bidirectional (all-zeros) mask of this pass (see
    /// [`create_bidirectional_mask`]).
    ///
    /// # Shapes
    ///
    /// - returns: `[1, 1, seq_len, seq_len]` (all `0.0`)
    ///
    /// # Errors
    ///
    /// Returns [`MIError::Model`] if tensor creation fails.
    /// Returns [`MIError::Hook`] if the cache lock is poisoned.
    pub fn bidirectional(&self, device: &Device, dtype: DType) -> Result<Tensor> {
        let seq_len = self.seq_len;
        held(&self.bidirectional, device, dtype, || {
            if self.use_cache {
                create_bidirectional_mask(seq_len, device, dtype)
            } else {
                build_bidirectional_mask(seq_len, device, dtype)
            }
        })
    }

    /// The sliding-window causal mask of this pass (see
    /// [`create_sliding_window_mask`]). A model has one window, so one held
    /// mask serves every sliding layer; a request for another window builds a
    /// fresh mask instead (through the cache unless the pass opted out).
    ///
    /// # Shapes
    ///
    /// - returns: `[1, 1, seq_len, seq_len]`
    ///
    /// # Errors
    ///
    /// Returns [`MIError::Config`] if `2 * seq_len` does not fit in `u32`.
    /// Returns [`MIError::Model`] if tensor creation fails.
    /// Returns [`MIError::Hook`] if the cache lock is poisoned.
    pub fn sliding_window(&self, window: usize, device: &Device, dtype: DType) -> Result<Tensor> {
        let seq_len = self.seq_len;
        let build = || {
            if self.use_cache {
                create_sliding_window_mask(seq_len, window, device, dtype)
            } else {
                build_sliding_window_mask(seq_len, window, device, dtype)
            }
        };
        if *self.window.get_or_init(|| window) != window {
            return build();
        }
        held(&self.sliding_window, device, dtype, build)
    }
}

/// Return the mask held in `cell`, building and holding it on first use.
///
/// If the held mask is on another device or in another dtype, build a fresh
/// one for this request without replacing the held one.
fn held(
    cell: &std::cell::OnceCell<Tensor>,
    device: &Device,
    dtype: DType,
    build: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    if let Some(mask) = cell.get() {
        if mask.dtype() == dtype && mask.device().location() == device.location() {
            return Ok(mask.clone()); // Shallow clone (Arc bump, no data copy)
        }
        return build();
    }
    let mask = build()?;
    Ok(cell.get_or_init(|| mask).clone())
}

/// Create or retrieve a cached causal mask for the given sequence length.
///
/// Returns a tensor of shape `[1, 1, seq_len, seq_len]` where:
/// - `0.0` for positions that can attend (`j <= i`)
/// - `-inf` for positions that cannot attend (`j > i`)
///
/// The mask is cached by `(seq_len, device_location, dtype)` in a bounded
/// least-recently-used cache (see the module's "Caching Strategy",
/// [`set_mask_cache_capacity`] and [`clear_mask_caches`]). It costs
/// `4 * seq_len * seq_len` bytes in `F32`.
///
/// # Shapes
///
/// - returns: `[1, 1, seq_len, seq_len]`
///
/// # Example
///
/// For `seq_len`=4, the mask looks like:
/// ```text
/// [[[[0, -inf, -inf, -inf],
///    [0,    0, -inf, -inf],
///    [0,    0,    0, -inf],
///    [0,    0,    0,    0]]]]
/// ```
///
/// # Errors
///
/// Returns [`MIError::Config`] if `seq_len` does not fit in `u32`.
/// Returns [`MIError::Model`] if tensor creation fails.
/// Returns [`MIError::Hook`] if the cache lock is poisoned.
pub fn create_causal_mask(seq_len: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    cached_mask(
        &CAUSAL_MASK_CACHE,
        (seq_len, device.location(), dtype),
        || build_causal_mask(seq_len, device, dtype),
    )
}

/// Create or retrieve a cached **bidirectional** attention mask.
///
/// Returns an all-zeros additive mask, so every query position may attend to
/// every key position (no causal or sliding restriction). Used by
/// masked-diffusion language models, which run their decoder non-causally.
///
/// Cached like [`create_causal_mask`], in a separate bounded cache.
///
/// # Shapes
///
/// - returns: `[1, 1, seq_len, seq_len]` (all `0.0`)
///
/// # Errors
///
/// Returns [`MIError::Model`] if tensor creation fails.
/// Returns [`MIError::Hook`] if the cache lock is poisoned.
pub fn create_bidirectional_mask(seq_len: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    cached_mask(
        &BIDIRECTIONAL_MASK_CACHE,
        (seq_len, device.location(), dtype),
        || build_bidirectional_mask(seq_len, device, dtype),
    )
}

/// Create or retrieve a cached **sliding-window** causal mask.
///
/// Returns a tensor of shape `[1, 1, seq_len, seq_len]` where position `i`
/// may attend to position `j` when `j <= i` and `i - j <= window`:
/// - `0.0` for positions that can attend
/// - `-inf` for every other position
///
/// A `window` of `seq_len - 1` or more gives the causal mask. Used by the
/// sliding-window attention layers of Mistral, Gemma 2 and similar models.
///
/// The mask is cached by `(seq_len, window, device_location, dtype)` in a
/// third bounded least-recently-used cache, under the same controls as the
/// causal cache ([`set_mask_cache_capacity`], [`clear_mask_caches`]).
///
/// # Shapes
///
/// - returns: `[1, 1, seq_len, seq_len]`
///
/// # Example
///
/// For `seq_len` = 4 and `window` = 1, the mask looks like:
/// ```text
/// [[[[   0, -inf, -inf, -inf],
///    [   0,    0, -inf, -inf],
///    [-inf,    0,    0, -inf],
///    [-inf, -inf,    0,    0]]]]
/// ```
///
/// # Errors
///
/// Returns [`MIError::Config`] if `2 * seq_len` does not fit in `u32`.
/// Returns [`MIError::Model`] if tensor creation fails.
/// Returns [`MIError::Hook`] if the cache lock is poisoned.
pub fn create_sliding_window_mask(
    seq_len: usize,
    window: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    // Windows of `seq_len` or more give the same mask: one cache entry.
    let window = window.min(seq_len);
    cached_mask(
        &SLIDING_WINDOW_MASK_CACHE,
        (seq_len, window, device.location(), dtype),
        || build_sliding_window_mask(seq_len, window, device, dtype),
    )
}

/// Create a causal mask for generation with KV-cache.
///
/// During generation with cache:
/// - `new_seq_len`: Number of new tokens being processed (usually 1)
/// - `total_seq_len`: Total sequence length (cached + new)
/// - `start_pos`: Starting position (equals cached sequence length)
///
/// The mask allows each new position to attend to:
/// - All cached positions (`0..start_pos`)
/// - All positions up to and including itself among new tokens
///
/// # Shapes
///
/// - returns: `[1, 1, new_seq_len, total_seq_len]`
///
/// # Special Case
///
/// For single token generation (`new_seq_len == 1`), returns an all-zeros
/// mask since the new token can see the entire cached context.
///
/// # Errors
///
/// Returns [`MIError::Config`] if `start_pos + new_seq_len` or
/// `total_seq_len` does not fit in `u32`.
/// Returns [`MIError::Model`] if tensor creation fails.
pub fn create_generation_mask(
    new_seq_len: usize,
    total_seq_len: usize,
    start_pos: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    // Single token generation (most common case): all positions visible.
    if new_seq_len == 1 {
        let mask = Tensor::zeros((1, 1, 1, total_seq_len), dtype, device)?;
        return Ok(mask);
    }

    // Multi-token generation (e.g., prompt processing without cache): new
    // token `i` sits at position `start_pos + i` and sees `0..=start_pos + i`.
    // Built on the device, like the causal mask.
    build_band_mask(new_seq_len, total_seq_len, start_pos, None, device, dtype)
}

/// Clear all cached masks (causal, sliding-window and bidirectional).
///
/// The capacity is unchanged. Masks are rebuilt on demand with the same
/// values, so clearing never changes a forward's output. With the caches
/// bounded (see [`set_mask_cache_capacity`]) this is rarely needed; it frees
/// the cached masks at once, e.g. before a memory measurement.
///
/// # Errors
///
/// Returns [`MIError::Hook`] if a cache lock is poisoned.
pub fn clear_mask_caches() -> Result<()> {
    lock_cache(&CAUSAL_MASK_CACHE)?.clear();
    lock_cache(&SLIDING_WINDOW_MASK_CACHE)?.clear();
    lock_cache(&BIDIRECTIONAL_MASK_CACHE)?.clear();
    Ok(())
}

/// Set the capacity of each mask cache (causal, sliding-window and
/// bidirectional), in masks.
///
/// Past the capacity, the least recently used mask is evicted. Lowering the
/// capacity evicts at once; `0` disables caching (every mask is rebuilt on
/// demand, and a forward pass still builds each mask only once for all its
/// layers). The default is [`DEFAULT_MASK_CACHE_CAPACITY`]. The setting is
/// process-wide.
///
/// # Errors
///
/// Returns [`MIError::Hook`] if a cache lock is poisoned.
pub fn set_mask_cache_capacity(entries: usize) -> Result<()> {
    lock_cache(&CAUSAL_MASK_CACHE)?.set_capacity(entries);
    lock_cache(&SLIDING_WINDOW_MASK_CACHE)?.set_capacity(entries);
    lock_cache(&BIDIRECTIONAL_MASK_CACHE)?.set_capacity(entries);
    Ok(())
}

/// The capacity of each mask cache, in masks (see [`set_mask_cache_capacity`]).
///
/// # Errors
///
/// Returns [`MIError::Hook`] if the cache lock is poisoned.
pub fn mask_cache_capacity() -> Result<usize> {
    Ok(lock_cache(&CAUSAL_MASK_CACHE)?.capacity)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::hooks::HookSpec;

    #[test]
    fn causal_mask_shape() {
        let device = Device::Cpu;
        let dtype = DType::F32;
        let mask = create_causal_mask(4, &device, dtype).unwrap();
        assert_eq!(mask.dims(), &[1, 1, 4, 4]);
    }

    #[test]
    fn causal_mask_values() {
        clear_mask_caches().unwrap();
        let device = Device::Cpu;
        let dtype = DType::F32;
        let mask = create_causal_mask(3, &device, dtype).unwrap();
        let data: Vec<f32> = mask.flatten_all().unwrap().to_vec1().unwrap();

        // Row 0: [0, -inf, -inf]
        assert_eq!(data[0], 0.0);
        assert!(data[1].is_infinite() && data[1] < 0.0);
        assert!(data[2].is_infinite() && data[2] < 0.0);

        // Row 1: [0, 0, -inf]
        assert_eq!(data[3], 0.0);
        assert_eq!(data[4], 0.0);
        assert!(data[5].is_infinite() && data[5] < 0.0);

        // Row 2: [0, 0, 0]
        assert_eq!(data[6], 0.0);
        assert_eq!(data[7], 0.0);
        assert_eq!(data[8], 0.0);
    }

    #[test]
    fn bidirectional_mask_is_all_zeros() {
        clear_mask_caches().unwrap();
        let device = Device::Cpu;
        let mask = create_bidirectional_mask(4, &device, DType::F32).unwrap();
        assert_eq!(mask.dims(), &[1, 1, 4, 4]);
        let data: Vec<f32> = mask.flatten_all().unwrap().to_vec1().unwrap();
        // Every cell is 0.0 — no position is masked (full bidirectional attention).
        assert!(data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn generation_mask_single_token() {
        let device = Device::Cpu;
        let dtype = DType::F32;

        let mask = create_generation_mask(1, 5, 4, &device, dtype).unwrap();
        assert_eq!(mask.dims(), &[1, 1, 1, 5]);

        let data: Vec<f32> = mask.flatten_all().unwrap().to_vec1().unwrap();
        assert!(data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn generation_mask_multi_token() {
        let device = Device::Cpu;
        let dtype = DType::F32;

        // 2 new tokens, 3 cached + 2 new = 5 total
        let mask = create_generation_mask(2, 5, 3, &device, dtype).unwrap();
        assert_eq!(mask.dims(), &[1, 1, 2, 5]);

        let data: Vec<f32> = mask.flatten_all().unwrap().to_vec1().unwrap();

        // Row 0 (new token at pos 3): can see 0,1,2,3, not 4
        assert_eq!(data[0], 0.0);
        assert_eq!(data[1], 0.0);
        assert_eq!(data[2], 0.0);
        assert_eq!(data[3], 0.0);
        assert!(data[4].is_infinite() && data[4] < 0.0);

        // Row 1 (new token at pos 4): can see 0,1,2,3,4
        assert_eq!(data[5], 0.0);
        assert_eq!(data[6], 0.0);
        assert_eq!(data[7], 0.0);
        assert_eq!(data[8], 0.0);
        assert_eq!(data[9], 0.0);
    }

    // -- Device builders against the host builders they replaced ----------
    //
    // The host builders below are the pre-device implementations, verbatim
    // (`Vec<f32>` built on the host, converted to the target dtype), always
    // on the CPU: their values do not depend on the device, and on CUDA a
    // zero-element `to_dtype` is an invalid kernel launch, so they could not
    // build the empty reference there. Every device builder must equal its
    // reference bit for bit.

    /// Host reference: the causal mask as built before the device builders.
    fn host_causal(seq_len: usize, dtype: DType) -> Tensor {
        let mask: Vec<f32> = (0..seq_len)
            .flat_map(|i| (0..seq_len).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        Tensor::from_vec(mask, (1, 1, seq_len, seq_len), &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    }

    /// Host reference: the sliding-window mask as built before.
    fn host_sliding(seq_len: usize, window: usize, dtype: DType) -> Tensor {
        let mask: Vec<f32> = (0..seq_len)
            .flat_map(|i| {
                (0..seq_len).map(move |j| {
                    if j > i || i.saturating_sub(j) > window {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        Tensor::from_vec(mask, (1, 1, seq_len, seq_len), &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    }

    /// Host reference: the multi-token generation mask as built before.
    fn host_generation(
        new_seq_len: usize,
        total_seq_len: usize,
        start_pos: usize,
        dtype: DType,
    ) -> Tensor {
        let mask: Vec<f32> = (0..new_seq_len)
            .flat_map(|i| {
                let visible_up_to = start_pos + i;
                (0..total_seq_len).map(move |j| {
                    if j <= visible_up_to {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        Tensor::from_vec(mask, (1, 1, new_seq_len, total_seq_len), &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    }

    /// The floating dtypes a mask is built in.
    const DTYPES: [DType; 4] = [DType::F32, DType::F64, DType::BF16, DType::F16];

    /// Panic unless `a` and `b` have the same dtype, shape and value bits.
    ///
    /// Masks hold only `0.0` and `-inf`, which convert to `F64` exactly from
    /// every floating dtype, so comparing the `F64` bits compares the values.
    fn assert_same_mask(a: &Tensor, b: &Tensor, what: &str) {
        assert_eq!(a.dtype(), b.dtype(), "{what}: dtype");
        assert_eq!(a.dims(), b.dims(), "{what}: shape");
        // Compared on the host: on CUDA a zero-element `to_dtype` is itself
        // an invalid kernel launch.
        let bits = |t: &Tensor| -> Vec<u64> {
            t.to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F64)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect()
        };
        assert_eq!(bits(a), bits(b), "{what}: values");
    }

    /// Every device builder against its host reference on `device`.
    fn check_device_builders_match_host(device: &Device) {
        for dtype in DTYPES {
            for seq_len in [0, 1, 2, 3, 7, 64, 977] {
                let what = format!("causal L={seq_len} {dtype:?}");
                let device_built = build_causal_mask(seq_len, device, dtype).unwrap();
                assert_same_mask(&device_built, &host_causal(seq_len, dtype), &what);
                for window in [0, 1, 2, 5, seq_len, seq_len + 3, usize::MAX] {
                    let what = format!("sliding L={seq_len} w={window} {dtype:?}");
                    let device_built =
                        build_sliding_window_mask(seq_len, window, device, dtype).unwrap();
                    let reference = host_sliding(seq_len, window, dtype);
                    assert_same_mask(&device_built, &reference, &what);
                }
            }
            for (new_len, total, start) in
                [(2, 5, 3), (3, 3, 0), (4, 10, 2), (5, 9, 6), (64, 200, 136)]
            {
                let what = format!("generation {new_len}/{total}@{start} {dtype:?}");
                let device_built =
                    create_generation_mask(new_len, total, start, device, dtype).unwrap();
                let reference = host_generation(new_len, total, start, dtype);
                assert_same_mask(&device_built, &reference, &what);
            }
        }
    }

    #[test]
    fn device_builders_match_host_builders_on_cpu() {
        check_device_builders_match_host(&Device::Cpu);
    }

    /// The same check with the masks built by CUDA kernels. Needs a CUDA
    /// device; run locally (the oracle runner's GPU session).
    #[test]
    #[cfg(feature = "cuda")]
    #[ignore = "requires a CUDA device; run with --features cuda -- --ignored"]
    fn device_builders_match_host_builders_on_cuda() {
        let device = Device::new_cuda(0).unwrap();
        check_device_builders_match_host(&device);
    }

    #[test]
    fn positions_past_u32_are_a_config_error() {
        let past = usize::try_from(u32::MAX).unwrap() + 1;
        assert!(matches!(
            arange_u32(past, 1, &Device::Cpu),
            Err(MIError::Config(_))
        ));
        assert!(matches!(
            arange_u32(1, usize::try_from(u32::MAX).unwrap(), &Device::Cpu),
            Err(MIError::Config(_))
        ));
    }

    // -- Bounded LRU cache --------------------------------------------------
    //
    // These tests drive a local `MaskLru`, not the process-wide caches, so the
    // tests running in parallel cannot disturb them.

    /// The cache key of a CPU `F32` mask of length `seq_len`.
    fn cpu_key(seq_len: usize) -> MaskKey {
        (seq_len, DeviceLocation::Cpu, DType::F32)
    }

    /// A CPU `F32` causal mask of length `seq_len`, built uncached.
    fn cpu_mask(seq_len: usize) -> Tensor {
        build_causal_mask(seq_len, &Device::Cpu, DType::F32).unwrap()
    }

    /// The lengths held by `lru`, least recently used first.
    fn lengths(lru: &MaskLru<MaskKey>) -> Vec<usize> {
        lru.entries.iter().map(|((len, _, _), _)| *len).collect()
    }

    #[test]
    fn lru_hit_returns_the_stored_tensor() {
        let mut lru = MaskLru::new(2);
        let mask = cpu_mask(3);
        lru.insert(cpu_key(3), mask.clone());
        let hit = lru.get(&cpu_key(3)).unwrap();
        // Same storage: a hit is an `Arc` bump, not a rebuild.
        assert_eq!(hit.id(), mask.id());
        assert!(lru.get(&cpu_key(4)).is_none());
    }

    #[test]
    fn lru_evicts_the_least_recently_used() {
        let mut lru = MaskLru::new(2);
        lru.insert(cpu_key(1), cpu_mask(1));
        lru.insert(cpu_key(2), cpu_mask(2));
        // Touch 1, so 2 becomes the least recently used.
        assert!(lru.get(&cpu_key(1)).is_some());
        lru.insert(cpu_key(3), cpu_mask(3));
        assert_eq!(lengths(&lru), vec![1, 3]);
        assert!(lru.get(&cpu_key(2)).is_none());
    }

    #[test]
    fn lru_reinsert_does_not_duplicate() {
        let mut lru = MaskLru::new(4);
        lru.insert(cpu_key(1), cpu_mask(1));
        lru.insert(cpu_key(2), cpu_mask(2));
        lru.insert(cpu_key(1), cpu_mask(1));
        assert_eq!(lengths(&lru), vec![2, 1]);
    }

    #[test]
    fn lru_capacity_zero_stores_nothing() {
        let mut lru = MaskLru::new(0);
        lru.insert(cpu_key(3), cpu_mask(3));
        assert!(lru.entries.is_empty());
        assert!(lru.get(&cpu_key(3)).is_none());
    }

    #[test]
    fn lru_lowering_capacity_evicts_at_once() {
        let mut lru = MaskLru::new(4);
        for len in 1..=4 {
            lru.insert(cpu_key(len), cpu_mask(len));
        }
        lru.set_capacity(2);
        assert_eq!(lengths(&lru), vec![3, 4]);
        lru.set_capacity(0);
        assert!(lru.entries.is_empty());
    }

    #[test]
    fn lru_keys_distinguish_dtype() {
        let mut lru = MaskLru::new(4);
        lru.insert(cpu_key(3), cpu_mask(3));
        assert!(lru.get(&(3, DeviceLocation::Cpu, DType::F64)).is_none());
    }

    // -- Per-forward masks --------------------------------------------------

    /// Whether the process-wide causal cache holds a CPU `F32` mask of
    /// length `seq_len`.
    fn causal_cache_holds(seq_len: usize) -> bool {
        lock_cache(&CAUSAL_MASK_CACHE)
            .unwrap()
            .entries
            .iter()
            .any(|(key, _)| *key == cpu_key(seq_len))
    }

    #[test]
    fn forward_masks_are_send() {
        // The public docs promise `Send` (a pass may move to another thread).
        const fn assert_send<T: Send>() {}
        assert_send::<ForwardMasks>();
    }

    #[test]
    fn forward_masks_share_one_mask_across_layers() {
        for use_cache in [true, false] {
            let mut hooks = HookSpec::new();
            if !use_cache {
                hooks.without_mask_cache();
            }
            let masks = ForwardMasks::new(5, &hooks);
            let first = masks.causal(&Device::Cpu, DType::F32).unwrap();
            let second = masks.causal(&Device::Cpu, DType::F32).unwrap();
            // Same storage: later layers reuse the held mask.
            assert_eq!(first.id(), second.id(), "use_cache = {use_cache}");
            let expected = build_causal_mask(5, &Device::Cpu, DType::F32).unwrap();
            let held: Vec<f32> = first.flatten_all().unwrap().to_vec1().unwrap();
            let fresh: Vec<f32> = expected.flatten_all().unwrap().to_vec1().unwrap();
            assert_eq!(held, fresh, "use_cache = {use_cache}");
        }
    }

    #[test]
    fn forward_masks_without_cache_leave_the_cache_untouched() {
        // A length no other test uses, so no parallel test can insert it.
        let seq_len = 977;
        let mut hooks = HookSpec::new();
        hooks.without_mask_cache();
        let masks = ForwardMasks::new(seq_len, &hooks);
        let mask = masks.causal(&Device::Cpu, DType::F32).unwrap();
        assert_eq!(mask.dims(), &[1, 1, seq_len, seq_len]);
        assert!(!causal_cache_holds(seq_len));
    }

    #[test]
    fn forward_masks_sliding_window_honor_the_opt_out() {
        // Lengths no other test uses, so no parallel test can insert them.
        // The sliding cache holds at most 3 entries across the suite, so
        // `capacity_setter_round_trips` (capacity 3) cannot evict 983.
        let holds = |seq_len: usize| {
            lock_cache(&SLIDING_WINDOW_MASK_CACHE)
                .unwrap()
                .entries
                .iter()
                .any(|(key, _)| *key == (seq_len, 2, DeviceLocation::Cpu, DType::F32))
        };
        let mut hooks = HookSpec::new();
        hooks.without_mask_cache();
        let opted_out = ForwardMasks::new(979, &hooks);
        opted_out
            .sliding_window(2, &Device::Cpu, DType::F32)
            .unwrap();
        assert!(!holds(979));

        let cached = ForwardMasks::new(983, &HookSpec::new());
        cached.sliding_window(2, &Device::Cpu, DType::F32).unwrap();
        assert!(holds(983));
    }

    #[test]
    fn a_window_far_past_the_sequence_is_the_causal_mask() {
        // A config may give a huge window as "no window"; it must not error.
        let sliding = build_sliding_window_mask(6, usize::MAX, &Device::Cpu, DType::F32).unwrap();
        let causal = build_causal_mask(6, &Device::Cpu, DType::F32).unwrap();
        assert_same_mask(&sliding, &causal, "window usize::MAX");
    }

    #[test]
    fn forward_masks_rebuild_for_another_dtype() {
        let mut hooks = HookSpec::new();
        hooks.without_mask_cache();
        let masks = ForwardMasks::new(3, &hooks);
        let f32_mask = masks.causal(&Device::Cpu, DType::F32).unwrap();
        let f64_mask = masks.causal(&Device::Cpu, DType::F64).unwrap();
        assert_eq!(f32_mask.dtype(), DType::F32);
        assert_eq!(f64_mask.dtype(), DType::F64);
        // The held mask is still the first one.
        let again = masks.causal(&Device::Cpu, DType::F32).unwrap();
        assert_eq!(again.id(), f32_mask.id());
    }

    #[test]
    fn forward_masks_rebuild_for_another_window() {
        let masks = ForwardMasks::new(4, &HookSpec::new());
        let narrow = masks.sliding_window(1, &Device::Cpu, DType::F32).unwrap();
        let wide = masks.sliding_window(3, &Device::Cpu, DType::F32).unwrap();
        let expected = build_sliding_window_mask(4, 3, &Device::Cpu, DType::F32).unwrap();
        let wide_values: Vec<f32> = wide.flatten_all().unwrap().to_vec1().unwrap();
        let expected_values: Vec<f32> = expected.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(wide_values, expected_values);
        // The held mask is still the first window's.
        let again = masks.sliding_window(1, &Device::Cpu, DType::F32).unwrap();
        assert_eq!(again.id(), narrow.id());
    }

    #[test]
    fn lru_keys_distinguish_window() {
        let mut lru = MaskLru::new(4);
        let key = |window| (4, window, DeviceLocation::Cpu, DType::F32);
        let narrow = build_sliding_window_mask(4, 1, &Device::Cpu, DType::F32).unwrap();
        lru.insert(key(1), narrow.clone());
        assert!(lru.get(&key(2)).is_none());
        assert_eq!(lru.get(&key(1)).unwrap().id(), narrow.id());
    }

    #[test]
    fn sliding_window_mask_values() {
        let mask = create_sliding_window_mask(4, 1, &Device::Cpu, DType::F32).unwrap();
        let values: Vec<f32> = mask.flatten_all().unwrap().to_vec1().unwrap();
        let neg = f32::NEG_INFINITY;
        // Row i attends to j in [i - 1, i].
        #[rustfmt::skip]
        let expected = vec![
            0.0, neg, neg, neg,
            0.0, 0.0, neg, neg,
            neg, 0.0, 0.0, neg,
            neg, neg, 0.0, 0.0,
        ];
        assert_eq!(values, expected);
    }

    #[test]
    fn capacity_setter_round_trips() {
        // The only test that touches the process-wide capacity; it restores
        // the default. Other tests only see more or fewer cache hits, never a
        // different mask value.
        set_mask_cache_capacity(3).unwrap();
        assert_eq!(mask_cache_capacity().unwrap(), 3);
        set_mask_cache_capacity(DEFAULT_MASK_CACHE_CAPACITY).unwrap();
        assert_eq!(mask_cache_capacity().unwrap(), DEFAULT_MASK_CACHE_CAPACITY);
    }
}
