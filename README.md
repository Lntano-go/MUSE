# MUSE

Multi-Trajectory Skill Evolution for Self-Evolving LLM Agents.

Repository: https://github.com/Lntano-go/MUSE

This method-code release contains multi-trajectory skill distillation,
task-aware retrieval and gating, skill lifecycle management, and experiment
utilities. Base LLM and ACE comparisons are included. Trace2Skill is an
external baseline and its implementation is not included in this package.
This release does not contain all comparator implementations or historical
artifacts underlying the manuscript.

## Contents

```text
ace_framework/
  agents/                 Prediction, reflection, curation, and skill prompts
  core/                   Online adaptation and frozen evaluation
  data/                   Dataset loaders
  models/                 Playbooks, skill cards, and skill libraries
  utils/                  API client, scoring, diagnostics, and paired analysis
  config.py               Configurable model and experiment settings
run_main_experiments.py   Command-line experiment runner
tests/                    Offline protocol and mechanism tests
.env.example              Credential-free configuration example
requirements.txt          Runtime dependencies
requirements-dev.txt      Test dependencies
```

Datasets, credentials, historical predictions, generated skill libraries,
experiment outputs, and manuscript or reviewer-response files are not bundled.
New runs save their own outputs and skill artifacts locally.

## Installation

Use Python 3.10 or later. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Activate the environment before running the remaining examples. On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Provide credentials through environment variables:

```powershell
$env:DASHSCOPE_API_KEY = "YOUR_API_KEY"
```

Alternatively, create a local `.env` from `.env.example` and supply your key
there. Never commit `.env` or credentials. The default service is Alibaba Cloud
Model Studio's DashScope OpenAI-compatible endpoint; `DASHSCOPE_BASE_URL`
can override it. Hosted model runs require an available model and incur API
charges.

## Datasets

Obtain the datasets from their original releases and place them at:

| Dataset | Local file | Fields used |
|---|---|---|
| GSM-Hard | `gsm-hard/train.json` | `input`, `target`; optional `idx` |
| MATH | `math/test.jsonl` | `problem`, `solution`; optional `level`, `type`, `idx` |
| HotpotQA | `hotpot_dev_distractor_v1/test.jsonl` | `question`, `context`, `answer`; optional `_id` |

GSM-Hard accepts a JSON array or JSONL; the other listed files use one JSON
object per line. HotpotQA contexts can use the original title-and-sentences
format. Use the PAL GSM-Hard release, the MATH release, and the HotpotQA
distractor development release, respectively:

- https://github.com/reasoning-machines/pal
- https://github.com/hendrycks/math
- https://github.com/hotpotqa/hotpot

Local filenames do not establish benchmark-split provenance. Record the
actual source split and preprocessing used in your experiment. The runner
records source-file hashes and sampled item IDs. Each dataset must contain
enough unique questions for the requested source and holdout sizes.

## Online Experiments

Run commands from the repository root. This example evaluates a shared
100-item online stream and reserves a disjoint 100-item holdout:

```powershell
python run_main_experiments.py --experiment main --model qwen3.5-35b-a3b --datasets math --seed 41 --stream-size 100 --holdout-size 100 --max-library-size 20 --skill-top-k 3 --output-root results/source_math_seed41
```

The default methods are `base_llm`, `ACE`, and `MUSE`. Use `--methods MUSE`
to run MUSE alone, or provide several method names. Use
`--datasets gsm-hard math hotpotqa` to run the datasets sequentially.
Predictions precede feedback, and each method completes its update before
the next item. Prediction concurrency does not parallelize successive items.

To use 200 experience-accumulation items followed by 100 frozen holdout
items instead, set `--stream-size 200 --holdout-size 100`. The source-stream
size is configurable and is distinct from the holdout size. The optional
holdout in a `main` run uses that run's model without memory updates.

Repeat with seeds `42` and `43` and separate output directories when
performing three-run comparisons.

### Reference Parameters

| Parameter | Default |
|---|---:|
| Seed | 41 |
| Online/source items | 100 |
| Reserved holdout items | 0 |
| Skill-update interval | 1 |
| Trajectory window | 10 |
| Retrieval pool | 10 |
| Skill injection limit | 3 |
| Library capacity | 20 |
| Gate threshold | 0.45 |
| Retention / retirement thresholds | 0.20 / 0.05 |
| Temperature | 0.3 |
| Output token budget | 8000 |
| Prediction concurrency | 10 |

These are adjustable controls, not fixed requirements of MUSE. Always pass
the intended `--model` explicitly. Use `--help` for all available arguments.
The optional `--unrestricted-reasoning` flag removes the prediction prompt's
short-reasoning instruction while retaining a structured final answer.

## Frozen Cross-Model Transfer

Complete a source run with a nonempty holdout first. Transfer loads its saved
MUSE skill artifact and evaluates the same benchmark's recorded holdout with a
different target model:

```powershell
python run_main_experiments.py --experiment transfer --model qwen-plus --source-run results/source_math_seed41 --source-dataset math --target-dataset math --seed 41 --skill-top-k 3 --output-root results/transfer_math_seed41
```

Source and target models are configurable. Source and target dataset names
must match; the seed must match the source run. Keep the original dataset
file and completed source-run directory available. Source-file hashes and
item IDs are checked before evaluation. Transferred skills remain frozen
and target answers are used only for scoring. This entry point evaluates
Base LLM and MUSE transfer.

## Ablations

```powershell
python run_main_experiments.py --experiment ablation --model qwen3.5-35b-a3b --datasets math --seed 41 --stream-size 100 --max-library-size 20 --output-root results/ablation_math_seed41
```

The runner includes single-trajectory, no-gate, and no-lifecycle MUSE
variants, together with Base LLM, ACE, and full MUSE. Adjust
`--skill-update-interval` or `--skill-top-k` for sensitivity runs.
Use a distinct output directory for each configuration.

## Outputs and Scoring

Runs generate manifests, item-level results, summary tables, checkpoints,
token records, and skill or playbook artifacts under `--output-root`.
These files are ignored by Git and are not part of this release.

EM is reported for all datasets and answer-token F1 for HotpotQA. GSM-Hard
uses numeric comparison where possible, MATH uses normalized answer matching,
and HotpotQA uses punctuation/article normalization and token overlap.
These are the implemented scoring rules, not a claim of equivalence to
every official evaluator.

Diagnostics include request/parse failures, truncated final outputs, and
activated skill counts. Rates use evaluated items as their denominator;
retries and auxiliary adaptation calls are not additional items. Exhausted
requests are included in parse failures and must not be added a second time.
Failure and truncation flags can overlap. A truncated but extractable final
answer is still scored.

`--skill-top-k` is an upper limit. Gating can activate fewer skills, including
none. New runs report actual mean and maximum activation counts. Token
accounting includes recorded prediction, reflection, curation, distillation,
and retry usage. Record the provider and model version separately if exact
API snapshot information is required.

## Offline Checks

```powershell
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider
```

Tests use local fixtures and simulated model responses, not paid API calls.
They check prediction-before-feedback ordering, data separation, frozen
transfer, scoring, JSON handling, and diagnostics. Passing them does not
re-run or reproduce the manuscript's hosted-model results.
