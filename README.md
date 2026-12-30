<h1 align="center">LLMRig</h1>

<p align="center"><strong>Plan it. Run it. Verify it.</strong></p>

<p align="center">LLMRig helps you choose an evidence-backed local AI setup, understand what is blocked, approve supported actions, and verify what actually ran. Works across Ollama, oMLX, MLX-LM and llama.cpp where the exact path is supported.</p>

<p align="center">
  <a href="https://github.com/sunilteja93/llmrig/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sunilteja93/llmrig/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-blue.svg">
  <a href="https://pypi.org/project/llmrig/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/llmrig"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/sunilteja93/llmrig/main/assets/llmrig-terminal.svg" alt="LLMRig evidence-driven local AI Autopilot" width="100%" />
</p>

## Start here

**New in v0.13.0:** Compare two installed Ollama models with your own prompts.
Run `llmrig battle llama3.2:1b llama3.2:3b`, vote before seeing the labels,
and see how often you preferred each model. [Battle guide](https://github.com/sunilteja93/llmrig/blob/main/docs/RELEASE_NOTES_v0.13.0.md).

Inspect frontier model weight footprints before downloading: `llmrig preflight Amazon-FMR/Ergo`.

**Install LLMRig v0.13.0** using isolated [`pipx`](https://pipx.pypa.io/).
See the [installation guide](https://github.com/sunilteja93/llmrig/blob/main/docs/INSTALL.md) for platform-specific setup.

~~~bash
pipx install llmrig
llmrig --help
llmrig runtimes
llmrig doctor mlx-community/Qwen3-0.6B-4bit
llmrig plan mlx-community/Qwen3-0.6B-4bit
llmrig run mlx-community/Qwen3-0.6B-4bit
~~~

Only `run` is an execution request. Review its plan before approving
downloads, starts or other changes. oMLX must be installed and ready
for the tested small-model setup; a different machine may select a
different path or report a blocker.

The new **doctor** command is read-only and explains the next step when a runtime or model is blocked. **run** previews the planned actions and asks permission before downloading, installing, or starting anything. If evidence does not support an executable path, LLMRig stops and explains why. It never pretends a model ran.

After an **actual successful verification**, share only the approved public facts from the latest local receipt:

~~~bash
llmrig report --share
llmrig report --share --output rig-report.md
llmrig report --json --output rig-report.json
~~~

Reports do not upload or publish anything automatically. They omit local private paths, secrets, endpoints, and unrecorded hardware details. They are self-reported measurements, not independent attestations.

**Actual end-to-end examples:** We verified the complete Autopilot flow on an
Apple M4 Max (48 GiB) with **oMLX + Qwen3 0.6B** (two measured runs,
0.29 s reported latency, no recorded throughput) and
**Ollama + qwen3.8:27b-mlx** (two runs, 49.93 generation tokens/s,
2.5861 s reported latency). These are different models and workloads,
**not a speed comparison**. See
[the reproducible field-run notes](https://github.com/sunilteja93/llmrig/blob/main/docs/VERIFIED_DEMOS.md)
for exact tags, provenance, missing metrics and setup blockers.

Earlier independent LLMRig race-v2 measurements of
`mlx-community/Qwen3-0.6B-4bit` on MLX-LM also recorded
560.85 generation tokens/s. These observations describe their own
configuration only and are not predictions for your machine.

Learn more in the [installation guide](https://github.com/sunilteja93/llmrig/blob/main/docs/INSTALL.md),
[first-run guide](https://github.com/sunilteja93/llmrig/blob/main/docs/FIRST_RUN.md),
[verified Autopilot field runs](https://github.com/sunilteja93/llmrig/blob/main/docs/VERIFIED_DEMOS.md), and
[validation matrix](https://github.com/sunilteja93/llmrig/blob/main/docs/VALIDATION_MATRIX.md).

**Installation broken?** See [Troubleshooting](https://github.com/sunilteja93/llmrig/blob/main/docs/TROUBLESHOOTING.md) for recovery from stale virtual environments and missing installed package metadata.

**Want a visual card?** Open [the offline Rig Report viewer](https://github.com/sunilteja93/llmrig/blob/main/docs/rig-report-viewer.html) locally in your browser and load the JSON report. The viewer runs entirely on your machine with no upload or third-party scripts.

**Want to compare candidate evidence visually?** Save a plan with `llmrig plan OWNER/MODEL --json > plan.json`, then open the [offline Plan Explorer](https://github.com/sunilteja93/llmrig/blob/main/docs/plan-explorer.html) locally and load that JSON file. This is a viewer for actual planner evidence, not a live machine simulator.

## Verified local execution

[![Two actual completed LLMRig verification runs, illustrated from local receipts](https://raw.githubusercontent.com/sunilteja93/llmrig/main/assets/verified-dual-runtime.svg)](https://github.com/sunilteja93/llmrig/blob/main/docs/VERIFIED_DEMOS.md)

*Illustration reconstructed from measured local reports, not a raw screenshot
or independent attestation. Missing metrics are not estimated. The two models
cannot be compared as a controlled runtime speed test.*

The [offline Rig Report viewer](https://github.com/sunilteja93/llmrig/blob/main/docs/rig-report-viewer.html) renders real
user-generated JSON reports locally. After your own successful
`llmrig run`, generate `llmrig report --json --output rig-report.json`,
open the viewer in a local browser and click **View report** to produce
a shareable, inspectable card.

## New in v0.11.0: Rescue for local coding agents (experimental)

**LLMRig Rescue** diagnoses Ollama + OpenCode failures, including cases where
an agent *proposes the expected fix but continues running until timeout*.
It uses isolated, **read-only coding fixtures**, privacy-filtered event traces,
and explicit opt-in experiments. No existing user project is opened.

On one Apple M4 Max (48 GiB), using **OpenCode 1.19.3, Ollama 0.33.3 and
`qwen3.8:27b-mlx`**, a controlled comparison at **4K OpenCode-declared
context** recorded **3/3 timeouts** with default automatic compaction versus
**3/3 completed tasks** with compaction explicitly disabled. All six runs
produced the expected correction evidence. This is a small, locally
self-reported result, **not proof of a compaction bug or a broadly safe fix**.
Ollama's effective per-request context and OpenCode compaction events were
not independently verified.

~~~bash
# Read-only preflight (does not execute OpenCode)
llmrig rescue --agent opencode --model qwen3.8:27b-mlx

# Explicitly run one disposable read-only coding task
llmrig rescue --agent opencode --model qwen3.8:27b-mlx \
  --context 4096 --agent-test --agent-timeout 90

# Exploratory paired test: 3 tasks, both compaction settings (6 sessions)
llmrig rescue --agent opencode --model qwen3.8:27b-mlx \
  --context 4096 --compaction-ab --compaction-repeats 1 \
  --agent-timeout 90 --ab-budget 600 \
  --output rescue-compaction-paired.json
~~~

The A/B report separately tracks correct-fix evidence, successful exits,
timeouts and explanation-only rubric misses. It classifies a **suspected
compaction-associated post-answer continuation** only when all three
default-compaction trials time out after generating the correction and all
three compaction-disabled trials pass. This is a **diagnostic signature,
not an established root cause**.

Compaction is often important for long sessions. **LLMRig never changes your
OpenCode settings automatically or recommends disabling compaction globally.**
The temporary read-only permissions are not an OS sandbox; OpenCode remains a
third-party executable running with your user privileges.

See [the detailed Rescue guide](https://github.com/sunilteja93/llmrig/blob/main/docs/RESCUE.md)
for model prerequisites, offline receipt comparison, controlled task-suite
details and known limits.


## Why LLMRig

Running models locally still involves too much guesswork:

- Large weights can be downloaded before you discover the intended setup is not viable on your machine.
- Runtime, format, context, and quantization advice is fragmented across model cards, forums, and machine-specific anecdotes.
- oMLX, Ollama, MLX-LM, and llama.cpp expose different artifacts and capabilities, so a model name alone is not an execution plan.

**Ollama runs models. LLMRig sits above runtimes and determines what the current evidence supports for this model on this machine** — then, with approval, it can apply the supported setup and verify what actually happened.

And when the evidence is not there, LLMRig says `unknown` instead of converting absence into certainty:

```text
unknown != false
compatible != local
local != executable
executable != measurable
measurable != measured
measured != recommended
measured performance != model quality
discovery metadata != installation trust
```

## Quickstart

```bash
pipx install llmrig
llmrig runtimes              # inspect which local runtimes are ready
llmrig plan MODEL            # build a deterministic read-only plan
llmrig run MODEL             # approve supported actions, then verify
```

For a fully reproducible test, use the pinned Git commit or published
package version documented in
[INSTALL.md](https://github.com/sunilteja93/llmrig/blob/main/docs/INSTALL.md).

`solve` and `plan` are read-only. Downloads, runtime starts, model loads, and other mutations require explicit approval. For non-interactive automation, use `--yes` only when that intent is deliberate.

## Measured, not guessed

Planning evidence and measured performance are separate facts. Before verification, unavailable performance stays `unknown`.

These are real v0.9 Apple Silicon observations recorded by LLMRig's `race-v2` verification workload:

| Machine | Model | Runtime | Quant | Generation tok/s | Prompt tok/s | Latency |
|---|---|---|---|---:|---:|---:|
| Apple M4 Max · 48 GiB | `mlx-community/Qwen3-0.6B-4bit` | MLX-LM | 4-bit | 560.85 | 1629.77 | 0.2639 s |
| Apple M4 Max · 48 GiB | `mlx-community/Qwen3-0.6B-4bit` | MLX-LM | 4-bit | 560.23 | 1687.91 | 0.2630 s |

Both rows are genuine measured observations from the same model/runtime/hardware setup, with two measured runs per observation. The first observation predates context-token persistence, so LLMRig does not backfill the missing context value.

More privacy-safe measurements are available in the [Benchmark Passports dataset](https://huggingface.co/datasets/sunilvadlamani/llmrig-benchmark-passports). These numbers describe those exact measured executions; they are not a leaderboard or a claim about model quality.

## The Autopilot flow

Four commands, one principle: **explicit intent at every mutation boundary.**

### 1. Plan — read only

```bash
llmrig plan mlx-community/Qwen3-0.6B-4bit
```

Produces a deterministic plan ID covering machine identity, viable runtime/artifact candidates, required actions, blockers, and a verification step defined *before* anything changes. Downloads nothing, starts nothing.

If several setup paths stay valid, LLMRig stays inconclusive rather than inventing a winner.

### 2. Apply — explicit intent

```bash
llmrig apply mlx-community/Qwen3-0.6B-4bit --plan-id plan-... --yes
```

LLMRig recomputes the plan immediately before applying. If the evidence no longer reproduces the approved plan ID, apply fails closed with **plan drift detected**. Hugging Face downloads are pinned to the exact repository revision resolved by the Hub.

### 3. Verify — measure current reality

```bash
llmrig verify
llmrig verify receipt-...
```

Recomputes evidence from scratch, refuses any mutation, and runs the deterministic measurement workload. Old success records are never trusted; missing metrics stay `unknown` — never synthesized.

### 4. Run — the convenience workflow

```bash
llmrig run MODEL --yes
```

Plan → approval → apply → verify in one shortcut. It does **not** bypass the approval boundary.

## Action receipts

Every applied workflow emits a privacy-safe receipt: plan ID, receipt ID, model/artifact/runtime identity, actions attempted, status, verification measurements, and timestamps. Filesystem paths, API keys, cookies, and secrets are never serialized.

## RigGraph — evidence that learns from reality

Verified measurements persist locally as graph-shaped evidence across machine × model × artifact × quantization × runtime × context × measurement. Predictions and measurements are stored as separate facts; calibration deltas are computed only when the same metric exists on both sides. No community upload happens by default.

## New in v0.12.0: Frontier Model Preflight

Inspect an exact Hugging Face repository without downloading weights or starting runtimes:

```bash
llmrig preflight Amazon-FMR/Ergo
llmrig preflight Amazon-FMR/Ergo --json
```

Preflight reports the serialized footprint of a complete listed Safetensors set, repository revision, declared precision, and its ratio to total system RAM. Ambiguous or incomplete metadata stays unknown. This is not a peak inference memory estimate, runtime compatibility claim, or benchmark; offloading and alternative conversions are not assessed. Existing execution planning remains unchanged.

**Day-zero Ergo validation** on one Apple M4 Max (48 GiB), December 1, 2026: MXFP4 626.06 GB (12.15x RAM), MXFP8 1167.23 GB (22.65x), BF16 2215.74 GB (42.99x). All three matched a separate metadata audit; no inference was run. See the [reproducible field notes](https://github.com/sunilteja93/llmrig/blob/main/docs/RELEASE_NOTES_v0.12.0.md) for revisions and limitations.

## Runtime intelligence

```bash
llmrig runtimes
llmrig runtimes --json
```

| Runtime | Readiness detection | LLMRig execution / measurement | Primary artifact evidence |
|---|---|---|---|
| oMLX | Yes | Yes, for provenance-backed local models | MLX |
| Ollama | Yes | Yes | Ollama-managed artifacts |
| MLX-LM | Yes | Yes, for explicit/evidenced local artifacts | MLX |
| llama.cpp | Yes | Yes, for explicit/evidenced local artifacts | GGUF |

Runtime probing is read-only. Unsupported actions surface as explicit blockers, never silent emulation.

LLMRig resolves exact `owner/repository` identifiers through read-only Hugging Face Hub metadata (no weight downloads during resolution), with strict evidence rules — e.g. an `mlx` tag alone is not proof of MLX packaging, and conflicting context, quantization, or provenance evidence fails closed.

For split GGUF repositories, LLMRig collapses a complete shard set into one logical artifact, sums the verified shard sizes for machine-fit reasoning, and excludes auxiliary imatrix calibration files from runnable model candidates.

## Hugging Face

- [LLMRig Autopilot Space](https://huggingface.co/spaces/sunilvadlamani/llmrig-autopilot) — evidence-first walkthrough of the Autopilot flow
- [Benchmark Passports dataset](https://huggingface.co/datasets/sunilvadlamani/llmrig-benchmark-passports) — privacy-safe RigGraph measurement samples
- [LLMRig collection](https://huggingface.co/collections/sunilvadlamani/llmrig-autopilot-for-local-ai-6ab56f4bc732154111d04d9b) — Space, dataset, and referenced model grouped together
- [Launch discussion](https://huggingface.co/spaces/sunilvadlamani/llmrig-autopilot/discussions/1) — reproducible launch notes and evidence

The Space is intentionally a static explainer: it does **not** inspect a visitor's machine. Run LLMRig locally for real discovery, planning, execution, and verification.

## Measurement and comparison

| Command | Purpose |
|---|---|
| `solve --verify` | verify a comparable solve candidate set |
| `race` | compare local configurations |
| `choose` | explain one measured objective |
| `optimize` | expose an unranked noise-aware Pareto frontier |
| `bench` | full Ollama benchmark |

Measurement never establishes model quality, and results inside the configured 5% race threshold stay inconclusive.

## Minimal Python SDK

```python
import llmrig

result = llmrig.solve("mlx-community/Qwen3-0.6B-4bit")
print(result.plan.recommendation_status)
```

```python
llmrig.solve(
    model,
    *,
    context=None,
    local_artifacts=(),
    verify=False,
) -> llmrig.SolveResult
```

The SDK prints nothing and never exits the process. `SolveResult` and `SolveCandidate` are the public contracts; `_llmrig` stays private.

## Installation

For LLMRig v0.13.0, use the package via
[`pipx`](https://pipx.pypa.io/) or a clean virtual environment:

```bash
pipx install llmrig
llmrig --help
llmrig runtimes
```

After a new PyPI release is published, an existing `pipx` install can
upgrade with `pipx upgrade llmrig`. To select unreleased GitHub code
instead, pin an exact source commit as documented in
[the install guide](https://github.com/sunilteja93/llmrig/blob/main/docs/INSTALL.md).

For macOS, Linux, Windows PowerShell, PATH issues and safe local API-key setup,
see the [full installation guide](https://github.com/sunilteja93/llmrig/blob/main/docs/INSTALL.md).

## Architecture

```text
                     LLMRig
                  ┌───────────┐
                  │ RigGraph  │
                  └─────┬─────┘
                        │
             ┌──────────┴──────────┐
             │   Autopilot Engine  │
             └──────────┬──────────┘
                        │
     ┌──────────┬───────┼───────┬──────────┐
     ↓          ↓       ↓       ↓          ↓
   oMLX       Ollama  MLX-LM llama.cpp   future
```

The north star is **Detect → Decide → Configure → Run → Verify**, with explicit intent at every mutation boundary. See [`ROADMAP_V1.md`](https://github.com/sunilteja93/llmrig/blob/main/ROADMAP_V1.md).

## Project docs

- [`CHANGELOG.md`](https://github.com/sunilteja93/llmrig/blob/main/CHANGELOG.md) — canonical release history
- [`ROADMAP_V1.md`](https://github.com/sunilteja93/llmrig/blob/main/ROADMAP_V1.md) — product direction
- [`docs/INSTALL.md`](https://github.com/sunilteja93/llmrig/blob/main/docs/INSTALL.md) — clean install and source/release distinction
- [`docs/VERIFIED_DEMOS.md`](https://github.com/sunilteja93/llmrig/blob/main/docs/VERIFIED_DEMOS.md) — real oMLX and Ollama verification transcripts
- [`RELEASING.md`](https://github.com/sunilteja93/llmrig/blob/main/RELEASING.md) — GitHub Release and PyPI process
- [`SECURITY.md`](https://github.com/sunilteja93/llmrig/blob/main/SECURITY.md) — security policy and trust boundaries
- [`CONTRIBUTING.md`](https://github.com/sunilteja93/llmrig/blob/main/CONTRIBUTING.md) — contribution guide

## License

MIT
