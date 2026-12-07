# Third-party code and data

## Code copied from other repositories

`baselines/official_select.py` contains scoring and selection code copied verbatim from the official
repositories of the baselines (each function body is the official code; only a `def` wrapper was added):

| Method | Repository and commit | Licence |
|---|---|---|
| FastV | github.com/pkunlp-icler/FastV @ d1659729b5bf1be225e99ee15783deeea80f63b1 | no licence file in the repository |
| PyramidDrop | github.com/Cooperx521/PyramidDrop @ 6444f304aee4b7edcb022839fb9e8cd07859704a | MIT |
| VisionZip | github.com/dvlab-research/VisionZip @ 8f86b55c6f000eb033e6912538af2dd7dcb30502 | Apache-2.0 |

File paths and line numbers of every copied block are listed in the header of `baselines/official_select.py`.
SparseVILA is our reimplementation from the paper (no official code was used).

## Models and benchmarks (not included)

Model weights are downloaded from the Hugging Face hub at run time and are not part of this repository:
OpenGVLab/InternVL3-8B-hf, OpenGVLab/InternVL3_5-8B-HF, Qwen/Qwen2.5-VL-7B-Instruct and
llava-hf/llava-v1.6-vicuna-7b-hf, each under its own licence.

The benchmark data (DocVQA, InfographicVQA, ChartQA, TextVQA, GQA, POPE, VisDial, SciGraphQA) are not included
either; `data/splits/` lists only image identifiers, question texts and hashes used to rebuild and check the
evaluation files. The benchmarks remain under their own licences and terms of use.
