# Bound the attention-mask caches

**Status:** Implemented and merged (2026-12-20): PR
[#7](https://github.com/mi-for-the-rust-of-us/candle-mi/pull/7), commits `7302140` to `04ddd67`,
merge commit `2d9d4da` on `main`; released in v0.2.4 (2026-12-21). Confirmed on the askesis reader the same day: with the masks
kept, VRAM levels off at 1,005 MiB where it used to reach 11.0 GiB (the note's Closure). Answers
[`docs/dogfooding-feedbacks/causal-mask-cache-grows-without-bound.md`](../docs/dogfooding-feedbacks/causal-mask-cache-grows-without-bound.md),
Asks 1, 2 and 3.
**Module:** `src/util/masks.rs`, `src/hooks.rs`, and the three backbones that build masks
(`OthelloGpt`, `PlainTransformer`, `GenericTransformer`).

## 1. Problem

`src/util/masks.rs` keeps every causal and bidirectional mask it builds in two global `HashMap`s
keyed by `(seq_len, DeviceLocation, DType)`, never trimmed. A mask is `[1, 1, L, L]`, so
`4 * L * L` bytes in `F32` (27 MB at L = 2,600). A trainer at fixed width builds one mask; a
reader whose lengths vary keeps one per distinct length, forever. askesis's Me50 reader
(`OthelloGpt`, composed path) grew VRAM from 0.7 to 11.0 GiB over 3,000 rows and paged on WDDM.
`clear_mask_caches()` after each forward is the workaround, and the note measures it.

## 2. Decisions (with Eric, 2026-12-20)

- **Scope:** Asks 1 (bound the cache), 2 (opt out without a global) and 3 (document). Ask 4
  (masks built on the device, caching the sliding-window mask) is a follow-up, not this change.
- **Bound:** an LRU counted in entries, default 8, adjustable by `set_mask_cache_capacity`;
  capacity 0 disables caching. At L = 2,600 in `F32`, 8 entries hold at most ~216 MB.
- **Opt-out:** a per-call `HookSpec` flag, so it reaches every backbone through `forward`,
  `MIModel` included. A per-model setter would not reach a `Box<dyn MIBackend>`.
- **Release:** under `[Unreleased]`, ships with v0.2.4.

**No mask value changes**: every forward stays bit-identical.

## 3. Design

### 3.1 Bounded LRU caches

A private `MaskLru { capacity, entries: VecDeque<(MaskKey, Tensor)> }` replaces each `HashMap`
(no new dependency; a linear scan is fine at 8 entries). A hit moves to the back; an insert
evicts from the front past `capacity`; capacity 0 stores nothing. New public functions,
re-exported at the crate root beside `clear_mask_caches`:

```rust
/// Keep at most `entries` masks in each mask cache (causal, bidirectional),
/// evicting the least recently used. `0` disables caching.
pub fn set_mask_cache_capacity(entries: usize) -> Result<()>;

/// The current capacity of each mask cache, in entries.
pub fn mask_cache_capacity() -> Result<usize>;
```

Compatibility: with the default capacity, a fixed-width caller builds and reuses exactly the
masks it does today.

### 3.2 One mask per forward, held by the forward

Today the global cache is also what lets the layers of one forward share one mask: each layer
asks for it. That sharing becomes explicit, so it no longer depends on the cache:
`pub(crate) struct ForwardMasks`, created once per forward, builds each kind of mask lazily on
first use (through the global LRU, or uncached when the caller opted out) and hands the same
tensor to every later layer. Lazy on purpose: `OthelloGpt`'s fused path builds no mask, and must
still build none. `GenericTransformer`'s sliding-window mask is held the same way (built once per
forward instead of once per sliding layer, same values, still never globally cached).

### 3.3 The `HookSpec` opt-out

```rust
impl HookSpec {
    /// Build this forward's attention masks without the global mask cache.
    pub fn without_mask_cache(&mut self) -> &mut Self;
    /// Whether this forward may read and fill the global mask cache.
    pub const fn uses_mask_cache(&self) -> bool;
}
```

Memory only, never values. Not counted by `is_empty()` (it captures and changes nothing);
carried by `extend()`.

## 4. Commits

1. This design doc and the dogfooding note.
2. Bounded LRU caches and `set_mask_cache_capacity` / `mask_cache_capacity`, with tests.
3. `HookSpec::without_mask_cache` and `ForwardMasks` in the three backbones, with tests.
4. Documentation: `HOOKS.md`, `BACKENDS.md`, `CHANGELOG.md`, the note's Status and Closure.
5. A consistency pass over the whole branch: conventions, every doc mention of the mask cache,
   this doc's Status.

## 5. Verification

- `MaskLru` unit tests (hit, LRU order, capacity 0, shrinking evicts at once).
- Opt-out: a forward with `without_mask_cache()` leaves no global entry for its length, and its
  logits equal the cached forward's bit for bit (`OthelloGpt`, `PlainTransformer` on CPU).
- `HookSpec`: `is_empty()` unchanged by the flag; `extend()` carries it.
- Per-lane clippy and tests, then `./scripts/preflight.ps1`.

## 6. Not in this change

- Ask 4: masks built on the device, and caching the sliding-window mask. Done later the same
  day, with `ForwardMasks` exported: [`design/mask-device-build.md`](mask-device-build.md).
- The note's unexplained ~40 % of the growth (a hypothesis about CUDA's memory pool). Bounding the
  masks removes the trigger; `candle_mi::sync_and_trim_gpu` (`memory` + `cuda`) already exists
  for pool trimming and is a way to test that hypothesis.

## 7. As implemented

The design held. Three points the plan did not spell out:

- **Feature gates.** `ForwardMasks` is compiled only with a backbone that uses it
  (`transformer`, `diffusion` or `plain`), and its bidirectional and sliding-window parts only
  with `transformer`; otherwise every other lane reports it as dead code.
- **Every forward entry point holds one `ForwardMasks`**, including
  `GenericTransformer::forward_recurrent`, whose loop passes all share it.
- **A held mask is reused only for the same request.** Another device, dtype or sliding window
  builds a fresh mask for that request (no forward does this today; it rules out a mismatched
  mask by construction).

The consistency pass was an independent review of the code diff against `CONVENTIONS.md` and the
intent above. It found nothing to fix and five nits. Four were applied: a doc line rewrapped,
the sliding-window mask keyed on its window, and two test-doc corrections plus a shared test
config. One was declined: the reviewer asked for `pub(crate)` on items in the private `util`
module, which `clippy::redundant_pub_crate` rejects.
