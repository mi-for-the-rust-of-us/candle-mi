# Gemma 2: the soft-cap before the `AttnScores` hook, so a knockout is exact

**Status:** Implemented and merged (2026-12-20): PR
[#9](https://github.com/mi-for-the-rust-of-us/candle-mi/pull/9), merge commit `6f317fd` on `main`;
released in v0.2.4 (2026-12-21). See section 7.
**Module:** `src/transformer/attention.rs`.

## 1. Problem

Found by the askesis figure-13 newline-knockout work, whose spec has a gate written to catch
exactly this, and confirmed on `main` (`0e6b786`).

In `GenericTransformer`'s attention, the `AttnScores` hook fires before Gemma 2's attention-logit
soft-cap, `cap * tanh(x / cap)`:

```text
scores = q k^T * scale
hook_point(AttnScores)        <- Intervention::Knockout adds -inf here
scores = cap * tanh(scores / cap)   (Gemma 2 only)
scores = scores + causal mask
pattern = softmax(scores)
```

`tanh(-inf) = -1`, so a knocked-out score leaves the cap as `-cap` (`-50` on Gemma 2), not `-inf`,
and the edge keeps a weight of about `e^-50` (~1e-22) instead of exactly 0. Every other
intervention at `AttnScores` (`Scale`, `Add`, `Replace`) is squashed by the cap the same way.

The weight is far too small to show in any output, but a knockout is a claim that an edge carries
**nothing**, and a check that the knocked-out weight reads exactly 0 fails.

## 2. Decision (Eric, 2026-12-20)

Fix it in v0.2.4, in a PR of its own cut from `main`. The askesis worktree that found it
(`candle-mi-knockout`) is left untouched: it also holds experiment files, and will drop its own
copy of the edit when it rebases.

## 3. Design

Swap the two steps: soft-cap, then the `AttnScores` hook, then the causal mask and softmax.

- **Without hooks nothing changes.** `hook_point` is then a no-op, and the cap still runs before
  the mask and the softmax on the same values. No oracle and no published number moves.
- **With hooks, on Gemma 2 only** (the only model with `attn_logit_softcapping`): a capture at
  `AttnScores` is the capped scores, and an intervention acts on the capped scores, which are what
  enter the softmax. A `-inf` stays `-inf`, so a knockout is exact. As far as recalled,
  TransformerLens also places `hook_attn_scores` after the soft-cap.
- Every other model has no cap, so its `AttnScores` is unchanged.

## 4. Commits

1. This design doc.
2. The fix, with a test that fails on `main`: a tiny Gemma 2 config (soft-cap 50), one edge
   knocked out at `AttnScores(0)`, its weight in the captured `AttnPattern(0)` exactly `0.0` in
   every head.
3. Docs: `HOOKS.md` (`AttnScores` row and the knockout note), `CHANGELOG.md` `[Unreleased]` Fixed.
4. A consistency pass.

## 5. Verification

- The new test fails on `main` and passes on the branch.
- Clippy on every preflight lane; the transformer lib tests; `./scripts/preflight.ps1`.
- `./scripts/resurrect.ps1 -Only gemma2` (GPU): the no-hook forward is unchanged.
- No recorded Gemma 2 knockout number in the repository changes (`examples/attention_knockout.rs`
  runs over every cached model, Gemma 2 included, but its outputs are not recorded).

## 6. Not in this change

- Any other model's attention, or the final-logit soft-cap (`final_logit_softcapping`), which acts
  on the logits after every hook point.

## 7. As implemented

- **The fix** is the planned swap, with a comment at the cap saying why it must come first.
- **The test, red then green (MEASURED).** `knockout_is_exact_under_the_softcap` failed on the
  unfixed code with `head 0: 6.320171e-23`, about `e^-50` divided by the row's normaliser, and
  reads `0.0` in both heads after the fix. The tiny config asserts its soft-cap is `Some(50.0)`,
  so the test cannot silently stop exercising the cap.
- **What else the change reaches.** Nothing: `Attention::forward` is the only place in
  `GenericTransformer` that caps or fires `AttnScores` (both the forward and the recurrent path
  call it), and the other backends that fire `AttnScores` (`OthelloGpt`, `PlainTransformer`,
  MDLM, `StoicheiaTransformer`) have no soft-cap. `src/interp/intervention.rs` already documented
  a knockout as giving exactly 0; that was false on Gemma 2 and is now true.
- **Interventions affected.** `Knockout`, `Scale`, `Add` and `Replace` now act after the cap.
  `Zero` gives the same result in either order (`tanh(0) = 0`); `PatchAt` is refused at attention
  hook points.
- **Consistency review** (a fresh subagent given the diff, `CONVENTIONS.md` and this doc): no
  must-fix; three nits, all applied (this Status line, the `Zero` caveat in the CHANGELOG, "about
  `e^-50`" in the test's doc). Its sweep found no document describing the old order.
