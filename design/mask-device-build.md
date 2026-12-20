# Masks built on the device, a cached sliding-window mask, `ForwardMasks` exported

**Status:** Planned (2026-12-20), on branch `mask-device-build`. Follows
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
