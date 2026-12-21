> **Status: IMPLEMENTED** (2026-12-20), merged to `main` in PR #7 (merge commit `2d9d4da`);
> released in v0.2.4 (2026-12-21). **Confirmed on the reader** the same day (Closure, "The probe on
> the fix"). Asks 1-3 shipped: each mask cache is a least-recently-used cache of 8 masks
> (`set_mask_cache_capacity`, `mask_cache_capacity`), `HookSpec::without_mask_cache()` keeps a
> forward out of the cache, and the docs say so. **Ask 4 shipped the same day**, merged in PR #8
> (merge commit `816654e`, `design/mask-device-build.md`), also for v0.2.4: masks are built on the
> device, the sliding-window mask has its own bounded cache, and `ForwardMasks` is exported for
> custom backends. See the Closure below and `design/mask-cache-bound.md`.

# The causal-mask cache grows without bound: a variable-length reader adds 10 GiB of VRAM in 3,000 rows

**Date:** December 20, 2026
**Source:** askesis, canvas leg, causal-links line: Me50's readout (`askesis-tunnel`
`reference/canvas/examples/me50_read.rs`), a teacher-forced decode plus attention extraction on
`OthelloGpt` checkpoints (6 layers, 384 wide, causal, the `tunnel` build of canvas)
**Affected area:** `src/util/masks.rs` (`CAUSAL_MASK_CACHE`, `BIDIRECTIONAL_MASK_CACHE`,
`create_causal_mask`, `create_bidirectional_mask`), and every caller: `src/diffusion/othello.rs`
(`OthelloGpt` attention, composed path), `src/plain/mod.rs`, `src/transformer/mod.rs`
(`mask_for_layer`)
**Platform:** Windows 11, WDDM, RTX 5060 Ti 16 GB. WDDM is load-bearing only for the paging and
the slowdown in "What happened"; the growth itself is platform-independent.
**Measured against:** candle-mi 0.2.3 at git rev `ee2998e` (askesis-tunnel's pin;
`src/util/masks.rs` is identical at `main` `c91c2cd`), candle-core 0.11.1 (the `PCfVW/candle`
fork, rev `53af69e`), rustc 1.100.1, CUDA 13.1 (nvcc 13.1.115), NVIDIA driver 610.88, Windows 11
Pro 10.0.26300.10253. The reader was built with `--features tunnel,cuda`, **without** `fused-attn`
(candle-fused-attn 0.5.0 is in the lock file but not compiled in), so every attention is the
composed path.
**Severity:** Defect with a workaround: **no wrong value, but a silent memory leak** in any
long-running process whose forwards vary in length. The workaround (`clear_mask_caches()`) is
already public.

## What happened

The readout runs one forward per test row (`B_canon`, the canonical rows of set B: 10,000 rows of
598 to 2,591 tokens, 1,349 distinct lengths) and, for entries whose greedy decode leaves the
written list, one forward per decoded token (each one position longer). `B_topo` holds the same
plans in topological order, so its rows have the same lengths, but no measurement here used it.

**MEASURED.** On the RTX 5060 Ti, with the pre-fix binary, the process's VRAM grew from 0.7 GiB to
11.0 GiB over the first 3,000 rows of `B_canon` in a forward-only probe: one clean forward per row
(`forward_no_carry_within`, an askesis helper, not a candle-mi API), **no hook, no entry read,
nothing written, nothing kept by the caller**. That is about 3.5 MiB per row on average. The full
reader reached 14.4 GiB, after which WDDM paged GPU memory to the host and the run slowed
several-fold (the full reader's progress fell from ~13 s to 81 s per 500 rows). Two launches were
lost before the cause was found. `hmn ps` on the full reader (`me50_tunnel_s0`, epoch 80,
`B_canon`, at 11:17), verbatim:

```text
PID    NAME                         VRAM      SHARED   GPU  DEVICE                      SPILL
29596  me50_read.exe                14.4 GiB  1.7 GiB  0    NVIDIA GeForce RTX 5060 Ti  PAGED
```

and on the forward-only probe (`me50_tunnel_s0`, epoch 10, started 11:34:40), `hmn ps` sampled
every 3 s in parallel, keeping `me50_read`'s VRAM, SHARED and SPILL columns (every other sample
shown):

```text
nohooks 11:34:42 685 MiB 78 MiB no
nohooks 11:34:50 3.6 GiB 78 MiB no
nohooks 11:34:58 6.0 GiB 78 MiB no
nohooks 11:35:06 7.9 GiB 78 MiB no
nohooks 11:35:14 9.4 GiB 78 MiB no
nohooks 11:35:22 11.0 GiB 78 MiB no
```

**MEASURED, the same probe with hooks.** Run right after, with the reader's hooks on and
otherwise identical: VRAM grew from 1.1 GiB to 7.6 GiB over the same 3,000 rows.

**MEASURED, the masks' share.** The first 3,000 rows of `B_canon` have 876 distinct lengths; one
`f32` mask `[1, 1, L, L]` per distinct length sums to **6.2 GiB** (computed from the rows'
lengths, see "How to reproduce"), about 60 % of the 10.3 GiB growth. The growth slows as the
lengths fill in (5.0 GiB of masks by row 2,000, 6.2 GiB by row 3,000), as the curve above does.

**HYPOTHESIS, the other ~40 %.** Clearing the mask cache removed it too (VRAM flat at <= 845 MiB,
see the workaround), so it is tied to the masks. One mechanism that fits, read from source (not
measured): cudarc 0.19.10 allocates through CUDA's stream-ordered pool (`cuMemAllocAsync` /
`cuMemFreeAsync`) when the device supports it, and neither cudarc nor candle sets the pool's
release threshold, so it stays at its default of 0 and the pool hands freed memory back at every
synchronization. It can hand back only whole blocks with nothing live in them, though. A mask that
is never freed sits in a pool block beside the transient buffers of each forward (scores, softmax,
a different size every row), so that block is never handed back, and the reserved total grows by
more than the masks themselves. To settle it: run the same probe with the cache cleared every N
rows for several N, or read the pool's `CU_MEMPOOL_ATTR_USED_MEM_CURRENT` against
`CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT`. The hypothesis predicts "used" close to the masks plus the
model, and "reserved" close to the measured total. Whatever the mechanism, it also has to explain
the probe with hooks: its 6.5 GiB of growth is within 0.3 GiB of the masks' 6.2 GiB, so the
excess nearly vanishes when the hooks are on.

## Why

**Read from source** (`src/util/masks.rs` at `ee2998e`). `create_causal_mask(seq_len, device,
dtype)` keeps every mask it builds, keyed by `(seq_len, DeviceLocation, DType)`, in a global
`HashMap` that is never trimmed. A mask is `[1, 1, L, L]`: 27 MB in `f32` at L = 2,600. A reader
whose lengths vary keeps one mask per distinct length, forever.

**MEASURED, that this is the cause.** Clearing the cache after every forward flattens VRAM (see
the workaround), and the cache's predicted size accounts for about 60 % of the growth (above).

**Why training never showed it, read from source (not measured).** Two reasons, both holding for
these checkpoints, the first decisive:
- **The fused path built no mask at all.** The checkpoints have 6 heads at width 384 (their
  `config.json`), so head dimension 64 (`candle_fused_attn::CUDA_HEAD_DIM`); they trained on CUDA
  in `f32`, from a binary built with `--features cuda,fused-attn,tunnel` (askesis-tunnel
  `reference/canvas/tunnel_run.sh`), with no hook inside the attention. By `OthelloGpt`'s
  per-layer routing (`fused_attention_applies`), every layer of every training forward was fused,
  and `create_causal_mask` was never called.
- **The width was fixed.** Training trims every batch to the split's longest row (2,644
  positions), so even a composed trainer would have built one mask per split and reused it, which
  is the cache's purpose ("saves 16MB+ per forward pass").

The reader is the opposite on both counts: composed everywhere (built without `fused-attn`, and it
captures attention patterns, which forces the composed path anyway), and one length per row and
per decoding step.

**Read from source (not measured here).** `create_bidirectional_mask` has the same unbounded cache
(`BIDIRECTIONAL_MASK_CACHE`), so a variable-length reader on a bidirectional model (`MDLM`, Dream)
would grow the same way. The only difference is that it builds its all-zeros mask on the device
with `Tensor::zeros`, without the host copy.

**Read from source.** The cache is also what lets the layers of one forward share one mask: the
mask is fetched once per layer, not once per forward (`mask_for_layer` in
`src/transformer/mod.rs`, and once per block in `OthelloGpt` and `plain`). Any bound has to keep
that sharing.

## The workaround, applied

**MEASURED.** `candle_mi::clear_mask_caches()` after every forward (`me50_read.rs`,
`forget_masks()`): VRAM flat at <= 845 MiB over the same 3,000 forward-only rows (the identical
`nohooks` probe command, on the fixed binary), the full reader at 1.5-2.9 GiB. Records are
byte-identical to the pre-fix binary's over rows 0 to 1,999 of `B_canon` (66,606 decode lines,
8,840 attention cells), as expected, since the mask is rebuilt with the same values. The cache is
process-global, so this also clears the masks of every other model and thread in the process:
harmless, since they are rebuilt on demand, but it is one more reason for Ask 2.

## Asks

Ask 1 matters most: it is the only one that fixes the leak without the caller doing anything.

1. **Bound the cache.** A small LRU is the natural shape: a handful of lengths covers a trainer, a
   reader loses only the rebuild, and even one entry keeps the per-layer sharing within a forward.
   A total-bytes cap would also do. One possible surface:

   ```rust
   /// Keep at most `entries` masks in each mask cache, evicting the least recently used.
   /// `0` disables caching.
   pub fn set_mask_cache_capacity(entries: usize) -> Result<()>;
   ```

   Compatibility contract: with any default capacity of at least 1, a fixed-width caller builds
   and reuses exactly the masks it does today, and every mask value is unchanged. The default
   capacity, and whether the bound is in entries or bytes, is the crate's call. A third option,
   no cache above a length threshold, rebuilds the mask once per layer (a 27 MB host allocation
   each time at L = 2,600) unless the mask is also hoisted to one build per forward and passed
   down to the layers.
2. **Or make the cache opt-out per call or per model**, so a variable-length caller does not have
   to know about a global. Whether that is a builder flag on the backbone, a field on `HookSpec`,
   or a `create_causal_mask` variant that does not cache is the crate's call.
3. **Document it either way.** `clear_mask_caches`'s own doc already says it is "useful for memory
   management in long-running applications or when switching between different sequence
   lengths", but nothing points a caller there: `create_causal_mask`'s doc mentions the cache
   without saying it is unbounded, and `HOOKS.md` / the forward docs could say "long-running
   variable-length loops: call `clear_mask_caches()`, or ...".
4. **Possibly also:** build the mask on the device (a `tril`-style kernel or an `arange`
   comparison) rather than as an `L x L` host `Vec<f32>` uploaded per new length; at L = 2,600
   that is a 27 MB host allocation and copy each time. `create_sliding_window_mask`
   (`src/transformer/mod.rs`) is the opposite case and would gain the most: it is never cached, so
   it builds a fresh host `L x L` mask for every sliding layer of every forward.

## Not asked for

- Removing the cache. A fixed-width composed trainer, and the layers within one forward, depend on
  it.
- Any change to mask values or to the `create_*_mask` signatures.
- A fix to the CUDA pool behaviour in the hypothesis above. If the pool measurement confirms it,
  bounding the masks removes the trigger; the pool itself belongs to cudarc and candle.

## What worked, and is worth keeping

- The workaround already existed, was public, and is re-exported at the crate root
  (`candle_mi::clear_mask_caches`). It needed one line in the reader and changed no value.
- The fused path never builds a mask, so training at scale was unaffected throughout.
- Keying the cache by `DeviceLocation` and `DType` meant that no stale mask was ever served on the
  wrong device or in the wrong precision: the defect is memory only, never a wrong number.

## How to reproduce

- **Build:** from `askesis-tunnel/reference/canvas` (candle-mi pinned at `ee2998e`), on the
  machine in "Measured against", without `fused-attn`:

  ```text
  CARGO_TARGET_DIR=target-tunnel cargo build --release --features tunnel,cuda --example me50_read
  ```

  Two builds of this command appear in the note:

  | Binary | askesis-tunnel | binary md5 | source md5 |
  |---|---|---|---|
  | pre-fix | `c898dde` | `98e366fc` | `46ad6063` |
  | fixed (`forget_masks()`) | `772955b` | `01b231f9` | `97e1f0e5` |

- **Forward-only probe:** `--forward-only` is a flag on `me50_read` itself (it implies
  `--blind`): one clean forward per row, no hooks, no entry read, nothing written. Run from the
  same directory, on the checkpoint `s0` at epoch 10, which no reading uses:

  ```text
  ./target-tunnel/release/examples/me50_read.exe me50_tunnel_s0 10 B_canon --limit 3000 --forward-only nohooks
  ```

  On the pre-fix binary it gives the 0.7 to 11.0 GiB curve; `--forward-only hooks` in place of
  `--forward-only nohooks` gives the 1.1 to 7.6 GiB run; the same `nohooks` command on the fixed
  binary gives the flat <= 845 MiB.
- **Identity check:** on the fixed binary,
  `me50_read.exe me50_tunnel_s0 10 B_canon --limit 2000 --batch 1 --out <tmp>`, compared over rows
  below 2,000 against the pre-fix binary's diagnostic run with the same flags and `--limit 3500`.
- **Full reader:** run from the same directory, once per seed and set:

  ```text
  ./target-tunnel/release/examples/me50_read.exe <run> <epoch> <set> --gate 200
  #   <run>    me50_tunnel_s0 ... me50_tunnel_s9
  #   <epoch>  80 (the reading) or 40 (descriptive)
  #   <set>    B_canon, C_canon (the reading); B_topo, C_topo (descriptive)
  ```

  Every other setting is at its default: `--batch 8` (continuations), no `--explicit`,
  `--out data/analysis/me50`, `--test-dir data/me50_test`. The live process's command line, read
  with `Get-CimInstance Win32_Process`, confirms this form (`me50_tunnel_s2 80 C_canon --gate
  200`). In production the chain is the `Me50e80` scheduled task, then `~/me50-boxes/run_e80.sh`,
  then `me50_readout.sh` (which checks the archive against `SHA256SUMS`), then the command above.
  The 14.4 GiB sample is `me50_tunnel_s0 80 B_canon --gate 200` on the pre-fix binary.
- **Sampling:** `hmn ps` every 3 s in parallel with the run, keeping `me50_read`'s VRAM, SHARED
  and SPILL columns.
- **The masks' predicted size:** over the distinct lengths `L` among the first N rows of `B_canon`,
  sum `4 * L * L` bytes (one `f32` mask `[1, 1, L, L]` each): 876 lengths and 6.2 GiB at
  N = 3,000, 5.0 GiB at N = 2,000.

## Closure (December 20, 2026)

What shipped, in PR #7 (`design/mask-cache-bound.md`; merged to `main` as `2d9d4da`):

- **Ask 1, the bound.** Each mask cache (causal, bidirectional) is a least-recently-used cache of
  `DEFAULT_MASK_CACHE_CAPACITY` (8) masks. `set_mask_cache_capacity(entries)` changes it (`0`
  disables caching) and `mask_cache_capacity()` reads it. At L = 2,600 in `f32`, 8 masks are at
  most ~216 MB, against the 6.2 GiB of masks this report measured at row 3,000.
- **Ask 2, the opt-out.** `HookSpec::without_mask_cache()`, per call, so it reaches every backbone
  through `forward`, `MIModel` included. A per-model setter would not have reached a
  `Box<dyn MIBackend>`.
- **Ask 3, the docs.** `create_causal_mask`, `create_bidirectional_mask`, `clear_mask_caches`, the
  module doc, `HOOKS.md` ("Attention Masks and the Mask Cache") and `BACKENDS.md` ("Attention
  Masks") now say the cache is bounded and how to control it.
- **Deferred: Ask 4.** Masks are still built on the host and uploaded, and the sliding-window mask
  is still never globally cached. (Shipped later the same day: "Ask 4, shipped" at the end.)

Found on the way: the cache was also what let the layers of one forward share one mask, so a bound
of 0 (or an opt-out) would have rebuilt the mask once per layer, as this report's Ask 1 warned.
Each forward pass of `GenericTransformer`, `OthelloGpt` and `PlainTransformer` now holds its own
masks and hands the same tensor to every layer, built only on first use, so `OthelloGpt`'s fused
path still builds none. As a side effect, `GenericTransformer` builds its sliding-window mask once
per pass instead of once per sliding layer.

On the unexplained ~40 %: candle-mi already has `candle_mi::sync_and_trim_gpu` (`memory` + `cuda`
features), which synchronizes the device and calls `cuMemPoolTrimTo(pool, 0)`; its doc describes
the same monotonic pool growth over forwards of varying sizes. Calling it every N rows of the
pre-fix probe is a third way to settle the hypothesis above, next to clearing the cache every N
rows and reading the pool's used and reserved attributes.

### The probe on the fix (December 20, 2026)

**MEASURED.** The forward-only probe of "How to reproduce", rebuilt against PR #7, in three runs
on the same build, each in a fresh process with the card idle: `me50_tunnel_s0 10 B_canon
--limit 3000`, with (a) `--forward-only nohooks` (control: `forget_masks()` on),
(b) `--forward-only nohooks --keep-masks` (`forget_masks()` skipped, so the bounded cache is all
that limits the masks), (c) `--forward-only hooks --keep-masks`. All three exited 0 (blind,
nothing written); SHARED stayed at 78 MiB and SPILL at `no` throughout.

| Run | VRAM, flat from about row 1,000 | Before the fix, same rows |
|---|---|---|
| (a) control, `forget_masks()` | 845 MiB | 845 MiB (the workaround's run) |
| (b) masks kept, bounded cache | **1,005 MiB**, no climb after | 0.7 to 11.0 GiB, still climbing |
| (c) hooks, masks kept | **1.6 GiB**, no climb after | 1.1 to 7.6 GiB, still climbing |

(b) sits 160 MiB over (a), under the bound predicted for 8 masks (8 x 26.9 MB, about 205 MiB).
The excess of (c) over (b) is the captured attention patterns (at most 6 layers x 6 heads x
2,591^2 x 4 B, about 0.97 GB per forward). The onset of "flat" is placed by time only (blind mode
prints no row counter): about 18-21 s into each run. `hmn ps` samples (one every ~4 s; the call
itself takes about a second), verbatim:

```text
(a) --forward-only nohooks, start 15:07:18, end 15:08:20
15:07:19  32540  me50_read.exe                589 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:23  32540  me50_read.exe                685 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:27  32540  me50_read.exe                685 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:31  32540  me50_read.exe                685 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:35  32540  me50_read.exe                685 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:39  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:44  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:49  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:53  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:07:58  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:03  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:08  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:12  32540  me50_read.exe                845 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no

(b) --forward-only nohooks --keep-masks, start 15:08:22, end 15:09:11
15:08:24  27468  me50_read.exe                749 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:28  27468  me50_read.exe                813 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:32  27468  me50_read.exe                813 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:36  27468  me50_read.exe                813 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:40  27468  me50_read.exe                1005 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:44  27468  me50_read.exe                1005 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:48  27468  me50_read.exe                1005 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:52  27468  me50_read.exe                1005 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:08:56  27468  me50_read.exe                1005 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:00  27468  me50_read.exe                1005 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:04  27468  me50_read.exe                1005 MiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no

(c) --forward-only hooks --keep-masks, start 15:09:12, end 15:10:00
15:09:15  11300  me50_read.exe                1.1 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:19  11300  me50_read.exe                1.2 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:25  11300  me50_read.exe                1.3 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:30  11300  me50_read.exe                1.6 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:34  11300  me50_read.exe                1.6 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:38  11300  me50_read.exe                1.6 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:42  11300  me50_read.exe                1.6 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:46  11300  me50_read.exe                1.6 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:50  11300  me50_read.exe                1.6 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
15:09:53  11300  me50_read.exe                1.6 GiB  78 MiB  0    NVIDIA GeForce RTX 5060 Ti  no
```

**MEASURED, the unexplained ~40 %.** It does not appear once the cache is bounded: nothing creeps
in (b) or (c). So it was tied to the unbounded cache, not to an independent leak. **HYPOTHESIS,
how it was tied** (not measured): allocator granularity, or masks held for the process's life
fragmenting CUDA's memory pool. Neither is worth measuring now that the trigger is gone.

**Build.** A worktree `askesis-tunnel-maskprobe` (branch `mask-probe`, at `772955b`, the reading's
source), with only the candle-mi pin moved to `04ddd67541321bb3522b3a3072f94e8447826579` and a
`--keep-masks` flag added (uncommitted). Source md5 `41ae4e77b949ceca79bacea88b02a2dd`, binary md5
`dfa87ff93dbf7eb26b06e689b4445ae1`, built in its own target directory; production's
`target-tunnel` was not touched. The reading's binary is kept as
`~/me50-boxes/me50_read_772955b_01b231f9.exe` (md5 `01b231f9`): the identity check after the
re-pin compares against it or against the reading's records, not against `target-tunnel`, which
was rebuilt the same day (md5 `264a921b`).

**For the re-pin, use `cargo update -p candle-mi`, not `--recursive`.** From production's lockfile,
the plain form changes exactly five packages: candle-mi; anamnesis 0.7.11 -> 0.7.13;
hf-fetch-model 0.13.0 -> 0.14.2; rustls 0.23.46 -> 0.23.49; serde_json 1.0.151 -> 1.0.157. The
compute stack stays as it was (candle-core `PCfVW` `53af69e`, cudarc 0.19.10, candle-fused-attn
0.5.0). `--recursive` moved about 150 crates and the link then failed with `LNK2038`, a C runtime
mismatch (`esaxx-rs` built with `/MT`, something else with `/MD`). Cause found 2026-12-21: the
update moved `cudaforge` to 0.1.8, which builds candle's CUDA kernels with `/MD`; candle-mi
v0.2.4 no longer enables `tokenizers`' `esaxx_fast`, so the `/MT` object is gone (CHANGELOG,
0.2.4, Fixed).

**Next, on the reader's side:** re-pin production to `2d9d4da` (or the v0.2.4 release), replace
`forget_masks()` with `hooks.without_mask_cache()` (with lengths that vary, the reader almost
never hits the cache, so keeping no masks is the right setting, per call rather than global), and
run the 2,000-row identity check against the saved `01b231f9` binary.

### Ask 4, shipped (December 20, 2026)

Merged in PR #8 (`816654e`; `design/mask-device-build.md`), released in v0.2.4 (2026-12-21):

- **Masks built on the device.** The causal, sliding-window and multi-token generation masks are
  built by tensor kernels on their device (`u32` position vectors, compared, then
  `where_cond`), the construction of candle's own `Tensor::tril2`. The host now builds only the
  position vectors, not the `L x L` matrix: at L = 2,600 a causal mask needs 5,200 `u32` values
  instead of a 27 MB `f32` buffer per new mask. No value changes: the old host builders are kept
  as test references, and the device builders match them bit for bit on CPU in `f32`, `f64`,
  `bf16` and `f16`.
- **The sliding-window mask is cached.** A third bounded cache, keyed by the window as well, under
  the same controls (`set_mask_cache_capacity`, `clear_mask_caches`, `without_mask_cache`), and a
  public `create_sliding_window_mask`.
- **`ForwardMasks` is exported**, so a custom `MIBackend` can honor `without_mask_cache()` without
  building its own masks.

For this report's reader, which runs `OthelloGpt` (causal masks only), the change is speed, not
memory: the same masks, built without a host buffer and an upload.
