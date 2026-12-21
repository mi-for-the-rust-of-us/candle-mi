# Masks built on the device, a cached sliding-window mask, `ForwardMasks` exported

**Status:** Implemented and merged (2026-12-20): PR
[#8](https://github.com/mi-for-the-rust-of-us/candle-mi/pull/8), merge commit `816654e` on `main`;
released in v0.2.4 (2026-12-21). See section 7. Follows
[`design/mask-cache-bound.md`](mask-cache-bound.md) (PR #7), section 6, and Ask 4 of
[`docs/dogfooding-feedbacks/causal-mask-cache-grows-without-bound.md`](../docs/dogfooding-feedbacks/causal-mask-cache-grows-without-bound.md).
**Module:** `src/util/masks.rs`, re-exports in `src/lib.rs`.

## 1. Problem

PR #7 bounded the mask caches and added a per-forward opt-out. Two follow-ups remained:

1. **Masks are built on the host.** The causal, sliding-window and multi-token generation masks
   are built as an `L x L` `Vec<f32>` in host memory and uploaded: 27 MB of host allocation and
   copy per new mask at L = 2,600. The sliding-window mask is held per forward but never cached
   across forwards, so `GenericTransformer` rebuilds it on every forward of a sliding model.
2. **`ForwardMasks` is internal.** A custom backend outside the crate cannot honor
   `HookSpec::without_mask_cache()` without building its own mask.

## 2. Decisions (with Eric, 2026-12-20)

- **Sliding-window cache:** a third least-recently-used cache, keyed by `(seq_len, window,
  device, dtype)`, with the same per-kind capacity (8 by default); `set_mask_cache_capacity` and
  `clear_mask_caches` cover all three.
- **Public `create_sliding_window_mask`**, cached, beside `create_causal_mask` and
  `create_bidirectional_mask`.
- **`create_generation_mask`'s multi-token case** is built on the device too (still uncached).
- **Release:** under `[Unreleased]`, ships with v0.2.4.

**No mask value changes.** `0.0` and `-inf` are exact in every floating dtype. The old host
builders move to the test module and serve as bit-for-bit references.

## 3. Design

### 3.1 Device-side construction

The construction of candle's own `Tensor::tril2`: a `u32` `arange` on the target device for the
query positions `i` (shape `[L, 1]`) and the key positions `j` (shape `[1, L]`), broadcast and
compared into a `u8` condition, then `where_cond(zeros, -inf)` in the target dtype, reshaped to
`[1, 1, L, L]`.

| Mask | Attend iff |
|---|---|
| causal | `j <= i` |
| sliding window | `j <= i` and `i <= j + window` |
| generation, multi-token | `j <= start_pos + i` |

The bidirectional mask is already `Tensor::zeros` on the device, and single-token generation
stays `Tensor::zeros`. Positions are bounded to `u32` with `u32::try_from` (an `MIError::Config`
past 2^32 - 1), never an `as` cast.

### 3.2 Sliding-window cache

```rust
/// Create or retrieve a cached sliding-window causal mask.
pub fn create_sliding_window_mask(
    seq_len: usize,
    window: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor>;
```

`MaskLru` becomes generic over its key, so the third cache reuses it unchanged.
`ForwardMasks::sliding_window` goes through this function, or builds uncached when the forward
opted out, exactly like `ForwardMasks::causal`.

### 3.3 `ForwardMasks` exported

Re-exported at the crate root. Once public it is reachable from every lane, so the
`cfg(any(transformer, diffusion, plain))` gates PR #7 needed come off. Its docs say what it is
for (one forward pass, all layers, honors the opt-out), that it is built per forward and is not
`Sync`, and give a runnable example for a custom backend.

## 4. Commits

1. This design doc.
2. Device-side builders, with the host builders kept as test references.
3. The sliding-window cache and `create_sliding_window_mask`.
4. `ForwardMasks` exported, gates removed.
5. Documentation: `HOOKS.md`, `BACKENDS.md`, `CHANGELOG.md`, the dogfooding note (Ask 4 shipped),
   `design/mask-cache-bound.md` section 6.
6. A consistency pass over the whole branch.

## 5. Verification

- Bit identity of every device builder against its host reference, on CPU, for many
  `(seq_len, window, start_pos)` (including 1, 2, a window larger than `L`, and L = 977), in
  `F32`, `F64`, `BF16` and `F16`; the same check on CUDA, `#[ignore]`d, run locally.
- The LRU tests on the generic `MaskLru`; a sliding-window key that differs only in `window`
  misses.
- The three backbones' bit-identity tests from PR #7 still pass.
- Clippy on every preflight lane, rustdoc in four lanes, `./scripts/preflight.ps1`, and the
  targeted GPU oracles (`llama32`, `gemma2`, `mistral7b`, `bidirectional`, `mdlm`,
  `othello-fused`), since the mask values are now produced by device kernels.

## 6. Not in this change

- Any change to mask values, to the cache bound or to `HookSpec`.
- Caching `create_generation_mask` (its key would need `start_pos`, and its common single-token
  case is a cheap `zeros`).

## 7. As implemented

- **One builder.** `build_band_mask(rows, cols, row_offset, window, device, dtype)` builds all
  three masks: causal is `(L, L, 0, None)`, sliding window `(L, L, 0, Some(w))`, multi-token
  generation `(new, total, start_pos, None)`. The window bound is written `i <= j + w`, with a
  third position vector `arange(w, w + L)`, so no `u32` subtraction can underflow.
- **Selected in `F32`, then converted.** Section 3.1 said `where_cond` in the target dtype; the
  code selects in `F32` and calls `to_dtype`, as the old host builders did, so the conversion step
  is the same one as before. Only the position vectors are built on the host: `rows + cols` `u32`
  values, `rows + 2 * cols` with a window.
- **Errors.** A position past `u32::MAX` is an `MIError::Config` (`checked_add`, `u32::try_from`;
  no `as`).
- **The window is clamped to `seq_len`** (found by the review below). `main` built any window,
  `usize::MAX` included, by `saturating_sub`; a window past `u32::MAX - seq_len` would have been
  an error here, so a config using a huge window as "no window" would have failed every forward.
  Any window of `seq_len - 1` or more gives the causal mask, so clamping changes no value, and
  `create_sliding_window_mask` clamps before forming its key, so such windows share one entry.
- **Empty masks** (found by the CUDA bit-identity test, run after the PR was opened). On CUDA a
  zero-element kernel launch is `CUDA_ERROR_INVALID_VALUE`, so `build_band_mask` failed at
  `seq_len` 0, as the review had suspected. It now returns `Tensor::zeros` with no kernel launch
  when `rows` or `cols` is 0. The old host builders failed there too, in every dtype but `F32`
  (their `to_dtype`), so this is a fix, not only a non-regression. The test references are now
  always built on the CPU, since their values do not depend on the device.
- **Gates.** With `create_sliding_window_mask` and `ForwardMasks` public, nothing in the module
  is dead code in any lane: every `cfg(feature = ...)` gate PR #7 added there is gone, and the
  bit-identity sweep (sliding windows included) runs in every lane.
- **Extra tests** beyond section 5: `ForwardMasks` is `Send` (a compile-time check, as its docs
  promise); `seq_len` 0 and a window of `usize::MAX` in the bit-identity sweep; a huge window
  equals the causal mask; the opt-out leaves the sliding-window cache untouched, and without it
  the cache is filled.
- **Consistency review** (a fresh subagent given the diff, `CONVENTIONS.md` and the intent): one
  must-fix, the window clamp above; four nits, all applied: the host-side vector count stated
  for the windowed case, the sliding-window opt-out test, this Status line, and `seq_len` 0
  added to the sweep (on CUDA a zero-element kernel launch was unverified; the `#[ignore]`d CUDA
  test now covers it). Its stale-text sweep found only historical mentions (the PR #7 plan, the
  note's annotated Deferred bullet, this doc's Problem section).
