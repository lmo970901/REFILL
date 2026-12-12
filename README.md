# REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.14464-b31b1b.svg)](https://arxiv.org/abs/2612.14464)

**Paper:** [arXiv:2612.14464](https://arxiv.org/abs/2612.14464) | [PDF](https://arxiv.org/pdf/2612.14464)

REFILL answers the first question about an image from a pruned visual cache, completes the full-depth cache
after the answer (while the user reads), and selects the visual tokens again for every later question.

![REFILL overview](figures/overview.png)

- **Pixel pre-pruning.** Before the vision encoder, a training-free pixel rule removes flat regions: a
  28×28-pixel token is kept when its pixel variation, scaled by the tile upsampling factor `s`, reaches `τ`.
  Removed patches never enter the encoder.
- **First turn.** The layers below `L` read the whole pixel pool. From layer `L` on, only the `ρ = 25%` of the
  image's visual tokens that receive the most attention from the question are read.
- **Completion.** After the first answer, the upper layers are recomputed for the whole pool from the saved
  layer-`L` input, giving a full-depth cache.
- **Later turns.** Each later question selects its own 25% from the completed cache.

Evaluated on InternVL3-8B, InternVL3.5-8B and Qwen2.5-VL-7B (and LLaVA-NeXT-7B in the supplementary material)
with DocVQA, InfographicVQA, ChartQA, TextVQA, GQA, POPE, VisDial and SciGraphQA.

## Repository layout

| Folder | Contents |
|---|---|
| `refill/` | the method: pixel rule and pre-encoder pruning (`previt.py`, `blank_diag.py`), selection budgets (`krule.py`) |
| `baselines/` | FastV, PyramidDrop, VisionZip, SparseVILA, compute-all-first and dense inference (`fastv_inllm.py`); official scoring code of the baselines (`official_select.py`) |
| `eval/` | accuracy (`vark.py`), latency on the deployment path with actual completion (`onepass_timing.py`), dialogue evaluation (`dialog_eval.py`) and the shared harness code they import (data loading, prompts, metrics, caches, model adapters) |
| `scripts/run/` | `run.sh` and `commands.tsv`: the exact command of every paper run, grouped by table / figure |
| `scripts/tables/` | analysis scripts that turn the result files into the paper's tables and figures (`make_tables.py`) |
| `scripts/data/` | rebuilding the evaluation files from the public benchmarks |
| `scripts/demo.py` | REFILL on one image |
| `configs/` | per-model settings (`L`, `τ`, `ρ`, visual-token limit, precision of the accuracy path) and the task list |
| `data/splits/` | image / question lists of every evaluation split |

The harness modules import each other by name. Run `source env.sh` once per shell, which puts the code folders
on `PYTHONPATH`; `run.sh`, `make_tables.py` and `demo.py` set it themselves.

## Installation

Tested with Python 3.11, PyTorch 2.11 (CUDA 12.8) and Transformers 4.57.1 on NVIDIA RTX 5090 (32 GB) GPUs.

```bash
conda create -n refill python=3.11 openjdk -c conda-forge -y && conda activate refill
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
source env.sh
```

Alternatively, run `conda env create -f environment.yml`. Java (`openjdk`) is needed only by the pycocoevalcap tokenizer used for SciGraphQA.

## Model weights

The weights are downloaded from the Hugging Face hub at first use and are not part of this repository:

| Model | Hugging Face name | `L` | `τ` | Visual tokens at most |
|---|---|---|---|---|
| InternVL3-8B | `OpenGVLab/InternVL3-8B-hf` | 20 / 28 | 0.04 | 3,328 (12 tiles + thumbnail) |
| InternVL3.5-8B | `OpenGVLab/InternVL3_5-8B-HF` | 26 / 36 | 0.04 | 3,328 |
| Qwen2.5-VL-7B | `Qwen/Qwen2.5-VL-7B-Instruct` | 20 / 28 | 0.03 | 1,280 (`max_pixels` 1,003,520) |
| LLaVA-NeXT-7B (supplementary) | `llava-hf/llava-v1.6-vicuna-7b-hf` | 22 / 32 | 0.02 | anyres |

## Data

The harnesses read one parquet per benchmark (`docId / question / answers / image`).
`scripts/data/build_parquets.py` rebuilds them from the public Hugging Face copies. It writes the rows listed in
`data/splits/parquet_rows/<name>.csv`, in the same order, and checks every row against an MD5 of the decoded
image and of the answer list. The row order matters because the harnesses group the questions of an image in
file order.

```bash
python scripts/data/build_parquets.py --out data/parquet       # DocVQA, InfoVQA, ChartQA, TextVQA, GQA, POPE
```

| File | Source (Hugging Face) | Images | Questions |
|---|---|---|---|
| `docvqa_holdout` / `docvqa_sel` | `lmms-lab/DocVQA`, DocVQA validation | 150 / 200 | 630 / 800 |
| `infovqa_holdout` / `infovqa_sel` | `lmms-lab/DocVQA`, InfographicVQA validation | 150 / 200 | 978 / 867 |
| `chartqa_holdout` / `chartqa_sel` | `lmms-lab/ChartQA`, test | 150 / 80 | 333 / 186 |
| `textvqa_holdout` / `textvqa_sel` | `lmms-lab/textvqa`, validation | 150 / 80 | 300 / 160 |
| `gqa_eval` | `lmms-lab/GQA`, testdev balanced | 398 | 3,166 |
| `pope_eval` | `lmms-lab/POPE`, test | 500 | 4,000 |

The `*_sel` files are the selection splits, used only to choose the settings (`L` sweep, Table 1 and Figure 9).

**VisDial and SciGraphQA** are not on the hub in this form:
- **VisDial v1.0 val:** download `visdial_1.0_val.zip` and `visdial_1.0_val_dense_annotations.json` from
  visualdialog.org into `rawdata/visdial/`, plus the images (`HuggingFaceM4/VisDial`, validation split, saved as
  `rawdata/visdial/hf_validation.parquet`). Then run `python -I scripts/data/prep_visdial.py`.
- **SciGraphQA:** run `python -I scripts/data/prep_scigraphqa.py`. It reads `rawdata/scigraphqa/test.parquet`
  from `alexshengzhili/SciCapQA-test-with-deplot` and fetches only the needed images from the training repository.

Then check both files:

```bash
python scripts/data/build_parquets.py --out data/parquet --check-only --only visdial_eval,scigraph_eval
```

### Evaluation splits (`data/splits/`)

| File | Used for | Contents |
|---|---|---|
| `main_split.csv` | main comparison (Tables 2, 3, 5, 7, 8; S2) | images with at most eight questions (DocVQA 144, InfoVQA 99, others 150); turn 0 = first turn, turns ≥ 1 = later turns, no dialogue history |
| `main_split_refill_common.csv` | the same split, restricted to the questions REFILL's accuracy run also answers (GQA: 144 images, 1,007 later questions) | used wherever REFILL is paired with another method |
| `schedule_split.csv` | schedule comparison (Table 4) | 150 images per task, the first eight questions of each image |
| `doc_dialogue_split.csv` | document dialogues (Table 6) | 150 DocVQA / InfoVQA images, questions in dataset order (up to eight), turns ≥ 2 scored |
| `visdial_split.csv`, `scigraphqa_split.csv` | dialogue benchmarks (Table 6) | 300 VisDial dialogues × 10 rounds; 200 SciGraphQA graphs, first four turns |
| `latency_40_images.csv` | every latency measurement | 40 images per task |
| `selection_split_lsweep.csv` | `L` sweep (Table 1, Figure 9) | selection splits |
| `parquet_rows/*.csv` | rebuilding and checking the parquets | every row of every evaluation file |

## Quick start: one image

```bash
python scripts/demo.py --image my_document.png \
    --question "What is the title of this document?" \
    --question "Who signed it?" \
    --question "What is the date at the top?" \
    --model internvl3            # or internvl35, qwen25vl
```

This prints, for dense inference and for REFILL, the answer and the GPU time of every turn. For REFILL it also
prints the completion time after the first answer. It uses the latency path, which runs the actual completion.
It needs one GPU with about 20 GB free.

## Reproducing the paper

Every result file of the paper is listed in `scripts/run/commands.tsv`. Each row has the exact command, the
tables and figures that read the file, the model and the measured run time. `run.sh` runs the rows of one or more
items, with one worker per free GPU, and skips files that already exist. `make_tables.py` then writes the tables
(`.tex`) and figures from the result folder.

```bash
bash scripts/run/run.sh T4 --gpus 0,1,2,3          # experiments behind Table 4
python scripts/tables/make_tables.py --results results --only T4
bash scripts/run/run.sh T4 --dry-run               # list the commands and the expected GPU time
```

GPU-hours are the sums of the measured run times of the paper runs on one RTX 5090. With four GPUs the wall
time is about a quarter. Many runs are shared between items; all items together take 162 GPU-hours (788 runs).

| Item | Paper | Command | Runs | GPU-hours |
|---|---|---|---|---|
| T1 | Table 1: selection protocol (`L` sweep on the selection splits) | `bash scripts/run/run.sh T1` | 126 | 14.2 |
| T2 | Table 2: multi-turn comparison overview | `bash scripts/run/run.sh T2` | 397 | 87.7 |
| T3 | Table 3: paired comparison with published methods | `bash scripts/run/run.sh T3` | 397 | 87.7 |
| T4 | Table 4: REFILL vs Compute-All-First and Frozen Reuse | `bash scripts/run/run.sh T4` | 54 | 9.8 |
| T5 | Table 5: estimated eight-turn wait by schedule | `bash scripts/run/run.sh T5` | 108 | 26.3 |
| T6 | Table 6: dialogue evaluation with accumulated history | `bash scripts/run/run.sh T6` | 22 | 29.2 |
| T7 | Table 7: components (with / without `s`) | `bash scripts/run/run.sh T7` | 109 | 26.1 |
| T8 | Table 8: `s` vs `s = 1` per task | `bash scripts/run/run.sh T8` | 109 | 26.1 |
| T9 | Table 9: position preservation | `bash scripts/run/run.sh T9` | 16 | 3.7 |
| F1 | Figure 1: first-turn latency breakdown | `bash scripts/run/run.sh F1` | 19 | 0.7 |
| F8 | Figure 8: later-turn accuracy vs eight-turn wait | `bash scripts/run/run.sh F8` | 343 | 79.9 |
| F9 | Figure 9: `L` sweep | `bash scripts/run/run.sh F9` | 126 | 14.2 |
| S1 | Supplementary S1: SparseVILA with re-indexed positions | `bash scripts/run/run.sh S1` | 218 | 43.1 |
| S2 | Supplementary S2: per-task results | `bash scripts/run/run.sh S2` | 128 | 28.2 |
| S3 | Supplementary S3: question-agnostic baselines | `bash scripts/run/run.sh S3` | 36 | 22.3 |
| S4 | Supplementary S4: pruning before vs after encoding, pool share | `bash scripts/run/run.sh S4` | 73 | 20.0 |
| S5 | Supplementary S5: LLaVA-NeXT-7B | `bash scripts/run/run.sh S5` | 53 | 7.6 |

Notes:
- **Latency runs.** Their numbers depend on the GPU being otherwise idle. Run them on a GPU with no other process.
- **Run order.** `run.sh` runs the GPU runs first and the CPU-only steps after them (time-matching
  `qab_match.json`, `lnx_match.json`, prompt token counts). The CPU steps read the GPU results.
- **File names.**
  - `_f32` marks the float32 accuracy runs.
  - `_g01` marks latency runs re-measured on an otherwise idle GPU; the analysis scripts prefer them
    (`scripts/tables/latfile.py`).
  - Where an analysis reads the same run under two names, `scripts/run/aliases.tsv` links them.

## Measurement conditions

- **Accuracy path** (`eval/vark.py`, `baselines/fastv_inllm.py`, `eval/dialog_eval.py`):
  - Uses eager attention, because the token selection needs the attention rows.
  - Precision: float32 for InternVL3 and Qwen2.5-VL (`QWEN_EAGER_FP32=1`), bfloat16 for InternVL3.5 and
    LLaVA-NeXT.
  - Greedy decoding, batch size 1, at most 32 new tokens.
  - Later turns read a full-depth prefill cache of the same pool. In exact arithmetic it equals the completed cache.
  - With `PREVIT_SDPA=1`, the pre-encoder path of InternVL is checked bit for bit against the SDPA encoder on the
    first image of every run.
- **Latency path** (`eval/onepass_timing.py`):
  - SDPA in bfloat16, on the same 40 images per task.
  - Runs the actual schedule: the pruned first turn, the completion and the later turns.
  - Times the GPU stages with CUDA events, including token scoring, top-k and gathering. CPU preprocessing is
    excluded.
  - Each stage is timed once per image; medians are taken over images.
  - The eight-turn wait is the first-turn latency plus seven times the median later-turn latency, assuming the
    completion is hidden between turns.
- **Metrics** are set with `VLM_METRIC`: ANLS (DocVQA, InfoVQA), relaxed accuracy (ChartQA), VQA accuracy (TextVQA)
  and exact match (GQA, POPE). The harnesses fall back to ANLS when it is unset; `commands.tsv` always sets it.
- **Confidence intervals** use 2,000 image-level bootstrap resamples (seed 0).

## Licence

The code is released under the licence in `LICENSE`. `baselines/official_select.py` contains code from the
FastV, PyramidDrop (MIT) and VisionZip (Apache-2.0) repositories; see `THIRD_PARTY_NOTICES.md`.

This repository does not include the InternVL, Qwen or LLaVA weights, or the benchmark datasets. They are
obtained from their original sources and remain under their own licences and terms of use.

## Citation

```bibtex
@article{lee2026refill,
  title         = {{REFILL}: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn
                   Vision-Language Models},
  author        = {Lee, Minyoung and Chung, Ki-Seok},
  journal       = {Neurocomputing},
  year          = {2026},
  note          = {Under review. Preprint available at arXiv:2612.14464},
  eprint        = {2612.14464},
  archivePrefix = {arXiv},
  url           = {[https://arxiv.org/abs/2612.14464](https://arxiv.org/abs/2612.14464)}
}
```
