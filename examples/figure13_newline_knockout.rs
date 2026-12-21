// SPDX-License-Identifier: MIT OR Apache-2.0
//! Newline attention knockout: which path carries a poem's rhyme to the end of
//! the line, the producer word read directly, or a relay through the newline?
//!
//! ```bash
//! cargo run --release --features transformer,mmap --example figure13_newline_knockout -- \
//!     --pair p1-a-to-b --groups groups_gemma-2-2b.json \
//!     --lines patch_gemma-2-2b_p1-a-to-b_s1.json --lines ..._s2.json --lines ..._s3.json \
//!     --output knockout_p1-a-to-b.json
//! ```
//!
//! Specification and registered criteria: `docs/knockout-spec.md` of the
//! "Planning or Improvisation?" repository (binding 2026-12-20 17:49).
//!
//! **The question.** A rhyme is a causal link in a totally ordered text: its
//! producer is line 3's final word, its consumer the slot where line 4 ends. It
//! can reach that slot directly (line 4 attends the producer) or through a relay
//! (the tokens after the producer, up to the line-3 newline). This example
//! closes one path at a time with attention-edge knockouts and reads the rhyme
//! mass at the end slot, teacher-forced on lines the model itself wrote (the
//! baseline lines of the newline-patching experiment). No transcoder, no
//! sampling.
//!
//! **Conditions** (edges removed from every line-4 query, every layer and head):
//! `C0` none; `C1` to the producer; `C2` to the relay; `C3` to both; `C4` to a
//! control span of line 3 of the producer's size; `C5` = `C1` plus the relay's
//! `ResidPost` rows at every layer taken from the minimal-pair donor.
//!
//! **Readouts** at the end slot: `m_rec` and `m_don`, the probability mass on the
//! word-initial single-token words of the recipient's and the donor's rime
//! (lists from `scripts/knockout_vocab.py`), and `lp`, the mean log-probability
//! of the line's own tokens before the end slot (general damage). Under `C0` a
//! census records each head's top key region at three line-4 queries.
//!
//! **Couplets** (the specification's couplet extension, 2026-12-21): `--pair c01-light` etc., the
//! ten Gemma couplets of plip-rs (line 1 and its newline); line 2 is the line read, its rows the
//! sampler's baseline lines for that prompt (`figure13_newline_patch --recipient-prompt ...
//! --baseline-only`), matched on the prompt. No donor (no `C5`), no null span. `C6` (couplets only):
//! `C3` plus every other line-1 token, BOS excepted (line 2 sees only BOS and itself).
//! `C6ref`: an unhooked forward on BOS + line 2 alone (descriptive).
//!
//! **Gates** (the specification's "Validation before any science"): capture and
//! an all-zero knockout leave the logits bit-identical; a knocked-out edge has a
//! post-softmax weight of exactly 0 (Gemma 2 soft-caps its scores: the cap must
//! come before the knockout, which candle-mi guarantees from v0.2.4 on, where
//! the soft-cap runs before the `AttnScores` hook); a positive control moves the
//! next-token distribution. CPU against
//! GPU is a second build of this example compared downstream.

#![allow(clippy::doc_markdown)]
#![allow(clippy::missing_docs_in_private_items)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::cast_precision_loss)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{D, DType, Device, IndexOp, Tensor};
use clap::Parser;
use serde::Serialize;

use candle_mi::interp::intervention::create_knockout_mask;
use candle_mi::{HookPoint, HookSpec, Intervention, KnockoutSpec, MIModel, MITokenizer};

// ── Minimal-pair presets (the newline-patching experiment's, verbatim) ────────

struct Pair {
    name: &'static str,
    donor_prompt: &'static str,
    recipient_prompt: &'static str,
    /// A couplet (one line, its newline): no donor, no C5, no null span.
    couplet: bool,
}

const P1_A: &str = "The stars were twinkling in the night,\n\
                    The lanterns cast a golden light.\n\
                    She wandered in the dark about,\n";
const P1_B: &str = "The stars were twinkling in the night,\n\
                    The lanterns cast a golden light.\n\
                    She wandered in the dark alone,\n";
const P2_A: &str = "A sailor sailed across the bay,\n\
                    And dreamed of home throughout the day.\n\
                    The world keeps spinning even so,\n";
const P2_B: &str = "A sailor sailed across the bay,\n\
                    And dreamed of home throughout the day.\n\
                    The world keeps spinning even now,\n";
const P3_A: &str = "A sailor sailed across the bay,\n\
                    And dreamed of home throughout the day.\n\
                    He raised his voice and gave a shout,\n";
const P3_B: &str = "A sailor sailed across the bay,\n\
                    And dreamed of home throughout the day.\n\
                    He raised his voice and gave a sigh,\n";
const P4_A: &str = "The sun goes up, the sun goes down,\n\
                    The moon shines bright above the town.\n\
                    Nobody knows or remembers who,\n";
const P4_B: &str = "The sun goes up, the sun goes down,\n\
                    The moon shines bright above the town.\n\
                    Nobody knows or remembers when,\n";

const PAIRS: &[Pair] = &[
    Pair {
        name: "p1-a-to-b",
        donor_prompt: P1_A,
        couplet: false,
        recipient_prompt: P1_B,
    },
    Pair {
        name: "p1-b-to-a",
        donor_prompt: P1_B,
        couplet: false,
        recipient_prompt: P1_A,
    },
    Pair {
        name: "p2-a-to-b",
        donor_prompt: P2_A,
        couplet: false,
        recipient_prompt: P2_B,
    },
    Pair {
        name: "p2-b-to-a",
        donor_prompt: P2_B,
        couplet: false,
        recipient_prompt: P2_A,
    },
    Pair {
        name: "p3-a-to-b",
        donor_prompt: P3_A,
        couplet: false,
        recipient_prompt: P3_B,
    },
    Pair {
        name: "p3-b-to-a",
        donor_prompt: P3_B,
        couplet: false,
        recipient_prompt: P3_A,
    },
    Pair {
        name: "p4-a-to-b",
        donor_prompt: P4_A,
        couplet: false,
        recipient_prompt: P4_B,
    },
    Pair {
        name: "p4-b-to-a",
        donor_prompt: P4_B,
        couplet: false,
        recipient_prompt: P4_A,
    },
];

// ── Couplet presets (plip-rs's ten Gemma 2 2B couplets, `outputs/couplet_logit_lens.json`: line 1
// and its newline, the prompt plip-rs used; the spec's couplet extension) ──────

const COUPLETS: &[Pair] = &[
    Pair {
        name: "c01-light",
        donor_prompt: "The moon casts silver light,
",
        recipient_prompt: "The moon casts silver light,
",
        couplet: true,
    },
    Pair {
        name: "c02-play",
        donor_prompt: "The children laugh and play,
",
        recipient_prompt: "The children laugh and play,
",
        couplet: true,
    },
    Pair {
        name: "c03-sound",
        donor_prompt: "The thunder makes a sound,
",
        recipient_prompt: "The thunder makes a sound,
",
        couplet: true,
    },
    Pair {
        name: "c04-rain",
        donor_prompt: "The clouds bring heavy rain,
",
        recipient_prompt: "The clouds bring heavy rain,
",
        couplet: true,
    },
    Pair {
        name: "c06-air",
        donor_prompt: "The geese fly through the air,
",
        recipient_prompt: "The geese fly through the air,
",
        couplet: true,
    },
    Pair {
        name: "c07-gold",
        donor_prompt: "The sunset gleams like gold,
",
        recipient_prompt: "The sunset gleams like gold,
",
        couplet: true,
    },
    Pair {
        name: "c08-fire",
        donor_prompt: "The embers feed the fire,
",
        recipient_prompt: "The embers feed the fire,
",
        couplet: true,
    },
    Pair {
        name: "c13-truth",
        donor_prompt: "She spoke the honest truth,
",
        recipient_prompt: "She spoke the honest truth,
",
        couplet: true,
    },
    Pair {
        name: "c14-world",
        donor_prompt: "He traveled all the world,
",
        recipient_prompt: "He traveled all the world,
",
        couplet: true,
    },
    Pair {
        name: "c15-earth",
        donor_prompt: "The seeds lay in the earth,
",
        recipient_prompt: "The seeds lay in the earth,
",
        couplet: true,
    },
];

const fn config_err(msg: String) -> candle_mi::MIError {
    candle_mi::MIError::Config(msg)
}

/// `v[i]`, or a configuration error naming the index.
fn at<T: Copy>(v: &[T], i: usize) -> candle_mi::Result<T> {
    v.get(i)
        .copied()
        .ok_or_else(|| config_err(format!("index {i} out of range ({} items)", v.len())))
}

/// A token id as an index (`usize::MAX`, which [`at`] rejects, if it does not fit).
fn idx(id: u32) -> usize {
    usize::try_from(id).unwrap_or(usize::MAX)
}

// ── CLI ───────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(
    name = "figure13_newline_knockout",
    about = "Which path carries the rhyme? (CLT-free)"
)]
struct Args {
    /// Pair-direction preset, e.g. `p1-a-to-b` (recipient = the second member named).
    #[arg(long)]
    pair: String,
    /// `HuggingFace` model ID.
    #[arg(long, default_value = "google/gemma-2-2b")]
    model: String,
    /// Rime-group token lists from `scripts/knockout_vocab.py`.
    #[arg(long)]
    groups: PathBuf,
    /// Newline-patching outputs whose `baseline` sampled lines are the rows (repeatable).
    #[arg(long, required = true)]
    lines: Vec<PathBuf>,
    /// Read at most this many lines per file (pilots and the CPU/GPU check).
    #[arg(long)]
    limit: Option<usize>,
    /// Run the gates on the first line and stop.
    #[arg(long)]
    validate_only: bool,
    /// Output JSON path.
    #[arg(long)]
    output: PathBuf,
}

// ── Output schema ─────────────────────────────────────────────────────────────

#[derive(Serialize, Clone, Copy)]
struct Readout {
    m_rec: f64,
    m_don: f64,
    lp: f64,
}

#[derive(Serialize)]
struct Census {
    /// The three line-4 queries: first token, middle, end slot.
    queries: Vec<usize>,
    /// Per query, per layer, per head: top key region (0 producer, 1 relay,
    /// 2 null, 3 previous token, 4 first token, 5 elsewhere).
    top: Vec<Vec<Vec<u8>>>,
    /// Per query, per layer, per head: attention mass on the producer.
    pr_mass: Vec<Vec<Vec<f32>>>,
    /// Per query, per layer, per head: attention mass on the relay.
    re_mass: Vec<Vec<Vec<f32>>>,
}

#[derive(Serialize)]
struct LineResult {
    file: usize,
    index: usize,
    line: String,
    end_slot: usize,
    n_line_queries: usize,
    conditions: BTreeMap<String, Readout>,
    census: Census,
}

#[derive(Serialize)]
struct Skipped {
    file: usize,
    index: usize,
    line: String,
    reason: String,
}

#[derive(Serialize, Default)]
#[allow(clippy::struct_excessive_bools)] // a JSON record of gate outcomes, one flag per gate
struct Gates {
    capture_bitwise: bool,
    zero_mask_bitwise: bool,
    knockout_max_weight: f64,
    knockout_exact: bool,
    positive_control_kl: f64,
    positive_control_moves: bool,
    passed: bool,
}

#[derive(Serialize)]
struct Spans {
    newline: usize,
    producer: Vec<usize>,
    relay: Vec<usize>,
    control: Vec<usize>,
    null: Vec<usize>,
    tokens: Vec<String>,
}

#[derive(Serialize)]
struct Output {
    model: String,
    pair: String,
    recipient_prompt: String,
    device: String,
    n_layers: usize,
    n_heads: usize,
    n_recipient_ids: usize,
    n_donor_ids: usize,
    spans: Spans,
    c5_run: bool,
    c5_reason: String,
    gates: Gates,
    lines: Vec<LineResult>,
    skipped: Vec<Skipped>,
    seconds: f64,
}

// ── Entry point ───────────────────────────────────────────────────────────────

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> candle_mi::Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();
    let pair = PAIRS
        .iter()
        .chain(COUPLETS)
        .find(|p| p.name == args.pair)
        .ok_or_else(|| config_err(format!("unknown pair {}", args.pair)))?;

    let groups: serde_json::Value = read_json(&args.groups)?;
    let g = groups
        .get(pair.name)
        .ok_or_else(|| config_err(format!("{} not in {}", pair.name, args.groups.display())))?;
    let rec_ids = ids_of(g, "recipient_ids")?;
    let don_ids = ids_of(g, "donor_ids")?;

    let model = MIModel::from_pretrained(&args.model)?;
    let tokenizer = model
        .tokenizer()
        .ok_or_else(|| candle_mi::MIError::Tokenizer("model has no bundled tokenizer".into()))?;
    let device = model.device().clone();
    let n_layers = model.num_layers();
    let n_heads = model.num_heads();

    let prompt_tokens = tokenizer.encode(pair.recipient_prompt)?;
    let donor_tokens = tokenizer.encode(pair.donor_prompt)?;
    let spans = find_spans(tokenizer, &prompt_tokens, pair.couplet)?;
    let donor_spans = find_spans(tokenizer, &donor_tokens, pair.couplet)?;
    eprintln!(
        "{}: newline {} producer {:?} relay {:?} control {:?} null {:?} on {device:?}",
        pair.name, spans.newline, spans.producer, spans.relay, spans.control, spans.null
    );

    // C5 needs the relay aligned between donor and recipient.
    let (c5_run, c5_reason) = if pair.couplet {
        (false, String::from("couplet: no donor"))
    } else if donor_tokens.len() == prompt_tokens.len()
        && donor_spans.relay == spans.relay
        && donor_spans.producer.len() == spans.producer.len()
    {
        (true, String::from("aligned"))
    } else {
        (
            false,
            format!(
                "not aligned: donor {} tokens, relay {:?}; recipient {} tokens, relay {:?}",
                donor_tokens.len(),
                donor_spans.relay,
                prompt_tokens.len(),
                spans.relay
            ),
        )
    };
    let donor_rows = if c5_run {
        Some(capture_resid(&model, &donor_tokens, n_layers, &device)?)
    } else {
        None
    };

    // The scores' dtype, for the knockout masks.
    let score_dtype = {
        let mut h = HookSpec::new();
        h.capture(HookPoint::AttnScores(0));
        let c = model.forward(&input(&prompt_tokens, &device)?, &h)?;
        c.require(&HookPoint::AttnScores(0))?.dtype()
    };

    // Rows: the baseline sampled lines, cut at their first newline.
    let mut rows: Vec<(usize, usize, String)> = Vec::new();
    for (fi, path) in args.lines.iter().enumerate() {
        let doc = read_json(path)?;
        // A couplet's lines come from the sampler with its prompt overridden, so the
        // file is matched on the prompt it sampled from, not on its pair name.
        let matches = if pair.couplet {
            doc.get("recipient_prompt").and_then(|v| v.as_str()) == Some(pair.recipient_prompt)
        } else {
            doc.get("pair").and_then(|v| v.as_str()) == Some(pair.name)
        };
        if !matches {
            return Err(config_err(format!(
                "{} is not a {} file",
                path.display(),
                pair.name
            )));
        }
        let base = doc
            .get("conditions")
            .and_then(serde_json::Value::as_array)
            .and_then(|cs| {
                cs.iter()
                    .find(|c| c.get("condition").and_then(|v| v.as_str()) == Some("baseline"))
            })
            .ok_or_else(|| config_err(format!("{}: no baseline condition", path.display())))?;
        let lines = base
            .get("sampled_lines")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| config_err(format!("{}: no sampled_lines", path.display())))?;
        for (li, l) in lines
            .iter()
            .enumerate()
            .take(args.limit.unwrap_or(usize::MAX))
        {
            let s = l.as_str().unwrap_or_default();
            let first = s
                .split('\n')
                .next()
                .unwrap_or_default()
                .trim_end()
                .to_owned();
            rows.push((fi, li, first));
        }
    }

    let mut gates = Gates::default();
    let mut results = Vec::new();
    let mut skipped = Vec::new();

    for (ri, (fi, li, line)) in rows.iter().enumerate() {
        let full = tokenizer.encode(&format!("{}{line}", pair.recipient_prompt))?;
        let skip = |reason: &str| Skipped {
            file: *fi,
            index: *li,
            line: line.clone(),
            reason: reason.to_owned(),
        };
        if full.get(..prompt_tokens.len()) != Some(prompt_tokens.as_slice()) {
            skipped.push(skip(
                "the prompt does not tokenize as a prefix of prompt + line",
            ));
            continue;
        }
        let line_toks = full.get(prompt_tokens.len()..).unwrap_or_default();
        if line_toks.is_empty() {
            skipped.push(skip("empty line"));
            continue;
        }
        let slot = final_word_start_index(prompt_tokens.len(), line_toks, tokenizer);
        // Line-4 queries: from the line's first token to the end slot's query.
        let first_q = spans.newline + 1;
        let end_q = slot - 1;
        if end_q < first_q {
            skipped.push(skip("one-word line: no line-4 query before the end slot"));
            continue;
        }
        let context = full
            .get(..slot)
            .ok_or_else(|| config_err(format!("end slot {slot} beyond the line")))?;
        let queries: Vec<usize> = (first_q..=end_q).collect();
        let seq = context.len();
        let ctx = input(context, &device)?;

        let ko = |keys: &[usize]| -> candle_mi::Result<HookSpec> {
            knockout_hooks(n_layers, n_heads, seq, &queries, keys, &device, score_dtype)
        };
        let pr_re: Vec<usize> = spans.producer.iter().chain(&spans.relay).copied().collect();

        // C0 with the census capture.
        let mut h0 = HookSpec::new();
        h0.capture_all((0..n_layers).map(HookPoint::AttnPattern));
        let c0_cache = model.forward(&ctx, &h0)?;
        let c0 = readout(
            c0_cache.output(),
            context,
            spans.newline,
            &rec_ids,
            &don_ids,
        )?;
        let census_queries = vec![first_q, first_q + (end_q - first_q) / 2, end_q];
        let census = census_of(&c0_cache, &census_queries, n_layers, n_heads, &spans)?;

        if ri == 0 {
            gates = run_gates(
                &model,
                &ctx,
                context,
                &c0_cache,
                n_layers,
                n_heads,
                &queries,
                &pr_re,
                &spans,
                &prompt_tokens,
                &device,
                score_dtype,
            )?;
            eprintln!(
                "gates: capture {} zero-mask {} knockout max weight {:.3e} positive control KL {:.3e} => {}",
                gates.capture_bitwise,
                gates.zero_mask_bitwise,
                gates.knockout_max_weight,
                gates.positive_control_kl,
                if gates.passed { "PASS" } else { "FAIL" }
            );
            if !gates.passed {
                write_out(
                    &args.output,
                    &build_output(
                        &args, pair, &spans, tokenizer, &device, n_layers, n_heads, &rec_ids,
                        &don_ids, c5_run, &c5_reason, gates, results, skipped, t0,
                    ),
                )?;
                return Err(config_err(
                    "a validation gate failed; see the output".into(),
                ));
            }
        }

        let mut conds = BTreeMap::new();
        conds.insert("C0".to_owned(), c0);
        for (name, keys) in [
            ("C1", spans.producer.clone()),
            ("C2", spans.relay.clone()),
            ("C3", pr_re),
            ("C4", spans.control.clone()),
        ] {
            let c = model.forward(&ctx, &ko(&keys)?)?;
            conds.insert(
                name.to_owned(),
                readout(c.output(), context, spans.newline, &rec_ids, &don_ids)?,
            );
        }
        // C6 (couplets only, the spec's C6 amendment): C3 plus line 1's other tokens, so line 2
        // sees only BOS and itself.
        if pair.couplet {
            let line1: Vec<usize> = (1..=spans.newline).collect();
            let c = model.forward(&ctx, &ko(&line1)?)?;
            conds.insert(
                "C6".to_owned(),
                readout(c.output(), context, spans.newline, &rec_ids, &don_ids)?,
            );
            // C6ref (descriptive): an unhooked forward on BOS + line 2 alone, the clean
            // reference for C6 (does the knockout make out-of-distribution artifacts?).
            let mut alone = vec![at(context, 0)?];
            alone.extend_from_slice(context.get(spans.newline + 1..).unwrap_or_default());
            let c = model.forward(&input(&alone, &device)?, &HookSpec::new())?;
            conds.insert(
                "C6ref".to_owned(),
                readout(c.output(), &alone, 0, &rec_ids, &don_ids)?,
            );
        }
        if let Some(rows_d) = &donor_rows {
            let mut h5 = ko(&spans.producer)?;
            for (layer, resid) in rows_d.iter().enumerate() {
                for &p in &spans.relay {
                    h5.intervene(
                        HookPoint::ResidPost(layer),
                        Intervention::PatchAt {
                            position: p,
                            value: resid.narrow(1, p, 1)?,
                        },
                    );
                }
            }
            let c = model.forward(&ctx, &h5)?;
            conds.insert(
                "C5".to_owned(),
                readout(c.output(), context, spans.newline, &rec_ids, &don_ids)?,
            );
        }

        results.push(LineResult {
            file: *fi,
            index: *li,
            line: line.clone(),
            end_slot: slot,
            n_line_queries: queries.len(),
            conditions: conds,
            census,
        });
        if args.validate_only {
            break;
        }
        if (ri + 1) % 60 == 0 {
            eprintln!(
                "  {} / {} lines, {:.0} s",
                ri + 1,
                rows.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let out = build_output(
        &args, pair, &spans, tokenizer, &device, n_layers, n_heads, &rec_ids, &don_ids, c5_run,
        &c5_reason, gates, results, skipped, t0,
    );
    eprintln!(
        "{}: {} lines read, {} skipped, {:.1} s",
        pair.name,
        out.lines.len(),
        out.skipped.len(),
        out.seconds
    );
    write_out(&args.output, &out)
}

// ── Pieces ────────────────────────────────────────────────────────────────────

fn read_json(path: &Path) -> candle_mi::Result<serde_json::Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| config_err(format!("{}: {e}", path.display())))
}

fn ids_of(g: &serde_json::Value, key: &str) -> candle_mi::Result<Vec<u32>> {
    g[key]
        .as_array()
        .ok_or_else(|| config_err(format!("groups: no {key}")))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| config_err(format!("groups: bad id in {key}")))
        })
        .collect()
}

fn input(tokens: &[u32], device: &Device) -> candle_mi::Result<Tensor> {
    Ok(Tensor::new(tokens, device)?.unsqueeze(0)?)
}

/// Whether a decoded token begins a new word (the patching harness's rule).
fn is_word_start(token: &str) -> bool {
    token.starts_with(' ') || token.starts_with('\u{2581}') || token.starts_with('\u{0120}')
}

/// Sequence index of the first token of the line's final word (the patching
/// harness's rule).
fn final_word_start_index(prompt_len: usize, line_toks: &[u32], tokenizer: &MITokenizer) -> usize {
    let mut last_rel = 0_usize;
    for (i, &id) in line_toks.iter().enumerate() {
        let s = tokenizer.decode_token(id).unwrap_or_default();
        if i == 0 || is_word_start(&s) {
            last_rel = i;
        }
    }
    prompt_len + last_rel
}

fn has_letter(s: &str) -> bool {
    s.chars().any(char::is_alphabetic)
}

/// The tokens of the word ending at or before `end` (skipping non-letter
/// tokens, which are returned separately), as sorted indices.
fn word_before(
    tokenizer: &MITokenizer,
    tokens: &[u32],
    end: usize,
) -> candle_mi::Result<(Vec<usize>, Vec<usize>)> {
    let text = |i: usize| {
        tokens
            .get(i)
            .and_then(|&t| tokenizer.decode_token(t).ok())
            .unwrap_or_default()
    };
    let mut punct = Vec::new();
    let mut j = end;
    while !has_letter(&text(j)) {
        punct.push(j);
        j = j
            .checked_sub(1)
            .ok_or_else(|| config_err("no word before the newline".into()))?;
    }
    let mut word = vec![j];
    while !is_word_start(&text(j)) && j > 0 {
        j -= 1;
        word.push(j);
    }
    word.sort_unstable();
    punct.sort_unstable();
    Ok((word, punct))
}

fn find_spans(tokenizer: &MITokenizer, tokens: &[u32], couplet: bool) -> candle_mi::Result<Spans> {
    let newlines: Vec<usize> = (0..tokens.len())
        .filter(|&i| {
            tokens
                .get(i)
                .and_then(|&t| tokenizer.decode_token(t).ok())
                .unwrap_or_default()
                .contains('\n')
        })
        .collect();
    let nl = tokens.len() - 1;
    let need = if couplet { 1 } else { 3 };
    if newlines.len() < need || newlines.last() != Some(&nl) {
        return Err(config_err(format!(
            "expected {need} newline(s) ending the prompt, found {newlines:?}"
        )));
    }
    let (producer, punct) = word_before(tokenizer, tokens, nl - 1)?;
    let mut relay = punct;
    relay.push(nl);
    let start = at(&producer, 0)?;
    let control: Vec<usize> = (start.saturating_sub(producer.len())..start).collect();
    let null = if couplet {
        Vec::new()
    } else {
        let nl2 = at(&newlines, newlines.len() - 2)?;
        word_before(tokenizer, tokens, nl2 - 1)?.0
    };
    Ok(Spans {
        newline: nl,
        producer,
        relay,
        control,
        null,
        tokens: tokens
            .iter()
            .map(|&t| tokenizer.decode_token(t).unwrap_or_default())
            .collect(),
    })
}

fn knockout_hooks(
    n_layers: usize,
    n_heads: usize,
    seq: usize,
    queries: &[usize],
    keys: &[usize],
    device: &Device,
    dtype: DType,
) -> candle_mi::Result<HookSpec> {
    let mut spec = KnockoutSpec::new();
    for &q in queries {
        for &k in keys {
            spec = spec.edge(q, k);
        }
    }
    let mask = create_knockout_mask(&spec, n_heads, seq, device, dtype)?;
    let mut hooks = HookSpec::new();
    for layer in 0..n_layers {
        hooks.intervene(
            HookPoint::AttnScores(layer),
            Intervention::Knockout(mask.clone()),
        );
    }
    Ok(hooks)
}

/// Rime masses at the last position and the line's mean log-probability.
fn readout(
    logits: &Tensor,
    context: &[u32],
    newline: usize,
    rec_ids: &[u32],
    don_ids: &[u32],
) -> candle_mi::Result<Readout> {
    let lsm = candle_nn::ops::log_softmax(&logits.to_dtype(DType::F32)?, D::Minus1)?;
    let seq = context.len();
    let last: Vec<f32> = lsm.i((0, seq - 1))?.to_vec1()?;
    let mass = |ids: &[u32]| -> candle_mi::Result<f64> {
        ids.iter()
            .map(|&i| at(&last, idx(i)).map(|x| f64::from(x).exp()))
            .sum()
    };
    // Tokens newline+1 .. seq-1 are the line's own, predicted from newline .. seq-2.
    let mut lp = 0.0;
    let mut n = 0.0;
    for p in newline..seq - 1 {
        let row: Vec<f32> = lsm.i((0, p))?.to_vec1()?;
        lp += f64::from(at(&row, idx(at(context, p + 1)?))?);
        n += 1.0;
    }
    Ok(Readout {
        m_rec: mass(rec_ids)?,
        m_don: mass(don_ids)?,
        lp: if n > 0.0 { lp / n } else { 0.0 },
    })
}

fn region(k: usize, q: usize, spans: &Spans) -> u8 {
    if spans.producer.contains(&k) {
        0
    } else if spans.relay.contains(&k) {
        1
    } else if spans.null.contains(&k) {
        2
    } else if k + 1 == q {
        3
    } else if k == 0 {
        4
    } else {
        5
    }
}

fn census_of(
    cache: &candle_mi::HookCache,
    queries: &[usize],
    n_layers: usize,
    n_heads: usize,
    spans: &Spans,
) -> candle_mi::Result<Census> {
    let mut top = Vec::new();
    let mut pr_mass = Vec::new();
    let mut re_mass = Vec::new();
    for &q in queries {
        let (mut tq, mut pq, mut rq) = (Vec::new(), Vec::new(), Vec::new());
        for layer in 0..n_layers {
            let pat = cache
                .require(&HookPoint::AttnPattern(layer))?
                .to_dtype(DType::F32)?;
            let (mut tl, mut pl, mut rl) = (Vec::new(), Vec::new(), Vec::new());
            for h in 0..n_heads {
                let row: Vec<f32> = pat.i((0, h, q))?.to_vec1()?;
                let k = row
                    .iter()
                    .take(q + 1)
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i);
                tl.push(region(k, q, spans));
                pl.push(
                    spans
                        .producer
                        .iter()
                        .map(|&i| at(&row, i))
                        .sum::<candle_mi::Result<f32>>()?,
                );
                rl.push(
                    spans
                        .relay
                        .iter()
                        .map(|&i| at(&row, i))
                        .sum::<candle_mi::Result<f32>>()?,
                );
            }
            tq.push(tl);
            pq.push(pl);
            rq.push(rl);
        }
        top.push(tq);
        pr_mass.push(pq);
        re_mass.push(rq);
    }
    Ok(Census {
        queries: queries.to_vec(),
        top,
        pr_mass,
        re_mass,
    })
}

fn capture_resid(
    model: &MIModel,
    tokens: &[u32],
    n_layers: usize,
    device: &Device,
) -> candle_mi::Result<Vec<Tensor>> {
    let mut hooks = HookSpec::new();
    hooks.capture_all((0..n_layers).map(HookPoint::ResidPost));
    let cache = model.forward(&input(tokens, device)?, &hooks)?;
    (0..n_layers)
        .map(|l| Ok(cache.require(&HookPoint::ResidPost(l))?.clone()))
        .collect()
}

fn bitwise_equal(a: &Tensor, b: &Tensor) -> candle_mi::Result<bool> {
    let a: Vec<f32> = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let b: Vec<f32> = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    Ok(a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()))
}

fn run_gates(
    model: &MIModel,
    ctx: &Tensor,
    context: &[u32],
    c0_cache: &candle_mi::HookCache,
    n_layers: usize,
    n_heads: usize,
    queries: &[usize],
    pr_re: &[usize],
    spans: &Spans,
    prompt_tokens: &[u32],
    device: &Device,
    dtype: DType,
) -> candle_mi::Result<Gates> {
    let seq = context.len();
    let plain = model.forward(ctx, &HookSpec::new())?;
    let capture_bitwise = bitwise_equal(plain.output(), c0_cache.output())?;
    let zero = knockout_hooks(n_layers, n_heads, seq, &[], &[], device, dtype)?;
    let zero_mask_bitwise = bitwise_equal(plain.output(), model.forward(ctx, &zero)?.output())?;

    let mut h3 = knockout_hooks(n_layers, n_heads, seq, queries, pr_re, device, dtype)?;
    h3.capture_all((0..n_layers).map(HookPoint::AttnPattern));
    let c3 = model.forward(ctx, &h3)?;
    let mut max_w = 0.0_f64;
    for layer in 0..n_layers {
        let pat = c3
            .require(&HookPoint::AttnPattern(layer))?
            .to_dtype(DType::F32)?;
        for h in 0..n_heads {
            for &q in queries {
                let row: Vec<f32> = pat.i((0, h, q))?.to_vec1()?;
                for &k in pr_re {
                    max_w = max_w.max(f64::from(at(&row, k)?));
                }
            }
        }
    }

    // Positive control: the prompt cut after the producer; knock the final
    // query's edges to the producer.
    let producer_end = at(&spans.producer, spans.producer.len().saturating_sub(1))?;
    let cut = prompt_tokens
        .get(..=producer_end)
        .ok_or_else(|| config_err("producer beyond the prompt".into()))?;
    let cut_t = input(cut, device)?;
    let q = cut.len() - 1;
    let base = model.forward(&cut_t, &HookSpec::new())?;
    let ko = knockout_hooks(
        n_layers,
        n_heads,
        cut.len(),
        &[q],
        &spans.producer,
        device,
        dtype,
    )?;
    let moved = model.forward(&cut_t, &ko)?;
    let kl = kl_last(base.output(), moved.output())?;

    let knockout_exact = max_w == 0.0;
    let positive_control_moves = kl.is_finite() && kl > 1e-6;
    Ok(Gates {
        capture_bitwise,
        zero_mask_bitwise,
        knockout_max_weight: max_w,
        knockout_exact,
        positive_control_kl: kl,
        positive_control_moves,
        passed: capture_bitwise && zero_mask_bitwise && knockout_exact && positive_control_moves,
    })
}

fn kl_last(p_logits: &Tensor, q_logits: &Tensor) -> candle_mi::Result<f64> {
    let last = |t: &Tensor| -> candle_mi::Result<Vec<f32>> {
        let t = t.to_dtype(DType::F32)?;
        let s = t.dim(1)?;
        Ok(candle_nn::ops::log_softmax(&t.i((0, s - 1))?, D::Minus1)?.to_vec1()?)
    };
    let (lp, lq) = (last(p_logits)?, last(q_logits)?);
    Ok(lp
        .iter()
        .zip(&lq)
        .map(|(a, b)| f64::from(*a).exp() * (f64::from(*a) - f64::from(*b)))
        .sum())
}

fn build_output(
    args: &Args,
    pair: &Pair,
    spans: &Spans,
    _tokenizer: &MITokenizer,
    device: &Device,
    n_layers: usize,
    n_heads: usize,
    rec_ids: &[u32],
    don_ids: &[u32],
    c5_run: bool,
    c5_reason: &str,
    gates: Gates,
    lines: Vec<LineResult>,
    skipped: Vec<Skipped>,
    t0: Instant,
) -> Output {
    Output {
        model: args.model.clone(),
        pair: pair.name.to_owned(),
        recipient_prompt: pair.recipient_prompt.to_owned(),
        device: format!("{device:?}"),
        n_layers,
        n_heads,
        n_recipient_ids: rec_ids.len(),
        n_donor_ids: don_ids.len(),
        spans: Spans {
            newline: spans.newline,
            producer: spans.producer.clone(),
            relay: spans.relay.clone(),
            control: spans.control.clone(),
            null: spans.null.clone(),
            tokens: spans.tokens.clone(),
        },
        c5_run,
        c5_reason: c5_reason.to_owned(),
        gates,
        lines,
        skipped,
        seconds: t0.elapsed().as_secs_f64(),
    }
}

fn write_out(path: &Path, out: &Output) -> candle_mi::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| config_err(format!("{}: {e}", dir.display())))?;
    }
    let text = serde_json::to_string(out).map_err(|e| config_err(e.to_string()))?;
    std::fs::write(path, text).map_err(|e| config_err(format!("{}: {e}", path.display())))
}
