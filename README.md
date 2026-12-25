<div align="center">

<img src="assets/chimera.png" alt="Chimera logo" width="160"/>

# CHIMERA
### Diagnosing Visual Language Understanding Shortcuts in Vision-Language Models

[Ziheng Chi](https://scholar.google.com/citations?user=ijmBJbYAAAAJ&hl=en)<sup>\*</sup>,
[Yifan Hou](https://yifan-h.github.io/)<sup>\*</sup>,
[Chenxi Pang](https://scholar.google.com/citations?user=lmn0R30AAAAJ&hl=en),
[Shaobo Cui](https://shaobo.info/),
[Mubashara Akhtar](https://www.mubasharaakhtar.com/),
[Mrinmaya Sachan](https://rycolab.io/authors/mrinmaya/)

<sup>\*</sup>Equal contribution

<i>Transactions on Machine Learning Research (TMLR), 2026</i>

[![arXiv](https://img.shields.io/badge/arXiv-2509.22437-b31b1b.svg)](https://arxiv.org/abs/2509.22437)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow.svg)](https://huggingface.co/datasets/CHIzhP/Chimera)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Data License](https://img.shields.io/badge/Data%20License-CC%20BY--SA%204.0-blue.svg)](https://creativecommons.org/licenses/by-sa/4.0/)

</div>

---

## 🔔 News

- [2026-12-18] 🎉 Accepted by TMLR.
- [2025-09-27] Open-source evaluation codes.
- [2025-09-26] Upload to [arXiv](https://arxiv.org/abs/2509.22437).

---

## 📖 Overview

Although Vision-Language Models (VLMs) achieve high accuracy on visual reasoning benchmarks, end-to-end scores alone do not establish whether their answers actually depend on the diagram. **CHIMERA** is a semiotics-based test suite for diagnosing *shortcut behaviors* in Visual Language Understanding (VLU).

- **1,500 Wikipedia diagrams** in a category-balanced test set (10 categories × 150), plus 6,000 diagrams as an optional training set.
- **Three aligned modalities** for each diagram, inspired by Peircean semiotics:
  - **Visual (V)**: the original diagram;
  - **Semantic (S)**: the annotated semantic triples rendered as a node–edge graph;
  - **Textual (T)**: the semantic triples written as natural-language sentences.
- **Four tasks** from perception to cognition, inspired by the theory of semiosis:
  - *Perception*: **Entity Recognition (ER)** and **Relation Understanding (RU)**;
  - *Cognition*: **Knowledge Grounding (KG)** and **Visual Reasoning (VR)**.
- **16 open-weight VLMs** from 5 families (Qwen2.5-VL, InternVL3, Gemma3, LLaMA3.2-Vision, LLaVA-1.6), from 2B to 90B parameters.

<p align="center">
  <img src="assets/demo.png" alt="CHIMERA example" width="95%"/>
</p>
<p align="center"><i>An example from CHIMERA with three modalities (visual, semantic, textual) and four evaluation tasks (ER, RU, KG, VR).</i></p>

---

## 🔍 Three Shortcut Diagnoses

<p align="center">
  <img src="assets/framework.png" alt="Semiosis-inspired VLU framework" width="75%"/>
</p>
<p align="center"><i>Semiosis-inspired VLU framework. Solid arrows show the perception–cognition path; dashed arrows show the three shortcut behaviors.</i></p>

Here, $P(A \mid Q_{\tau}, M)$ denotes the empirical accuracy on task $\tau \in \lbrace \text{ER}, \text{RU}, \text{KG}, \text{VR} \rbrace$ with representation $M \in \lbrace V, S, T \rbrace$, and $P(A) = 0.25$ is the random-guessing baseline.

**Clever-Hans Shortcut**: *Can VLMs answer without the diagram?* The diagram is replaced with a blank image, keeping the question and options.

```math
\mathrm{SH}_{\text{CH-ER}} = P(A \mid Q_{\text{ER}}) - P(A), \qquad
\mathrm{SH}_{\text{CH-RU}} = P(A \mid Q_{\text{RU}}) - P(A)
```

**Visual-Memorization Shortcut**: *Do VLMs use memorized visual patterns?* Accuracy on the less explicit representation minus that on its more explicit counterpart; a positive value is a *performance inversion*.

```math
\mathrm{SH}_{\text{Visual-ER}} = P(A \mid Q_{\text{ER}}, V) - P(A \mid Q_{\text{ER}}, S), \qquad
\mathrm{SH}_{\text{Visual-RU}} = P(A \mid Q_{\text{RU}}, S) - P(A \mid Q_{\text{RU}}, T)
```

**Knowledge-Recall Shortcut**: *Do VLMs use memorized knowledge?* Mean cognition accuracy minus mean perception accuracy on the original diagrams.

```math
\mathrm{SH}_{\text{Know}} = \frac{1}{2}\left[P(A \mid Q_{\text{KG}}, V) + P(A \mid Q_{\text{VR}}, V)\right] - \frac{1}{2}\left[P(A \mid Q_{\text{ER}}, V) + P(A \mid Q_{\text{RU}}, V)\right]
```

The Visual-Memorization and Knowledge-Recall scores are conditional diagnostics: they assume faithful annotations, readable representations, and comparable task demands (see the paper for details).

---

## 📊 Key Findings

- **Clever-Hans shortcuts are widespread.** All 16 models answer above chance without the diagram: +3.4 to +29.9 pp on ER and +15.0 to +59.3 pp on RU. For example, InternVL3-38B reaches **84.3%** RU accuracy with a blank image.
- **Entity-recognition inversions are common.** 15 of 16 models recognize entities better from the original diagram than from the explicitly labeled semantic graph (up to +9.9 pp for LLaVA1.6-34B).
- **Knowledge can mask weak perception.** LLaVA and LLaMA models answer cognition questions more accurately than perception questions (up to +10.6 pp for LLaVA1.6-13B).
- **Scaling is not a cure.** Shortcut scores show family-specific trends; larger models do not consistently have lower scores.

<p align="center">
  <img src="assets/results_clever_hans.png" alt="Clever-Hans scores" width="95%"/>
</p>
<p align="center"><i>Clever-Hans scores for ER (left) and RU (right): blind accuracy minus the 25% random-guessing baseline (pp).</i></p>

<details>
<summary><b>Full accuracy table (%) of 16 VLMs</b></summary>

| Model | V-ER | V-RU | V-KG | V-VR | S-ER | S-RU | S-KG | S-VR | T-ER | T-RU | T-KG | T-VR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 88.2 | 90.4 | 91.1 | 88.3 | 87.5 | 91.0 | 94.2 | 90.3 | 89.8 | 91.9 | 92.0 | 89.4 |
| Qwen2.5-VL-7B | 91.9 | 93.0 | 94.0 | 90.9 | 88.3 | 92.8 | 93.9 | 89.3 | 92.9 | 93.7 | 93.1 | 91.1 |
| Qwen2.5-VL-32B | 92.9 | 94.7 | 95.3 | 93.5 | 93.8 | 95.3 | 97.4 | 95.9 | 95.7 | 96.3 | 98.2 | 95.6 |
| Qwen2.5-VL-72B | 94.3 | 95.6 | 95.5 | 94.4 | 92.3 | 95.0 | 97.1 | 94.6 | 95.5 | 97.1 | 97.9 | 95.7 |
| InternVL3-2B | 85.9 | 86.3 | 86.3 | 85.2 | 82.8 | 84.7 | 88.9 | 83.9 | 87.9 | 88.7 | 90.7 | 86.9 |
| InternVL3-8B | 92.1 | 93.7 | 92.5 | 92.9 | 90.6 | 94.3 | 95.3 | 94.2 | 94.7 | 94.6 | 96.9 | 93.6 |
| InternVL3-38B | 94.7 | 96.7 | 95.9 | 94.7 | 94.4 | 96.7 | 97.7 | 96.4 | 96.9 | 98.0 | 97.5 | 96.4 |
| InternVL3-78B | 94.6 | 96.1 | 96.6 | 95.9 | 93.4 | 96.4 | 98.1 | 95.5 | 96.5 | 97.5 | 98.2 | 96.9 |
| Gemma3-4B | 83.7 | 85.7 | 88.1 | 84.9 | 77.9 | 82.3 | 87.5 | 84.1 | 88.0 | 87.1 | 89.3 | 86.9 |
| Gemma3-12B | 90.1 | 92.9 | 93.9 | 92.4 | 87.0 | 90.4 | 94.9 | 91.5 | 93.0 | 94.1 | 95.1 | 92.9 |
| Gemma3-27B | 91.9 | 95.0 | 95.1 | 93.5 | 90.3 | 93.3 | 96.4 | 94.0 | 96.2 | 96.5 | 96.1 | 95.8 |
| LLaMA3.2-11B | 71.6 | 74.6 | 78.1 | 75.9 | 67.1 | 74.2 | 78.8 | 72.9 | 84.5 | 89.5 | 90.7 | 88.6 |
| LLaMA3.2-90B | 89.9 | 91.8 | 94.5 | 92.5 | 81.3 | 90.1 | 93.2 | 88.6 | 95.7 | 96.3 | 96.9 | 94.6 |
| LLaVA1.6-7B | 50.6 | 60.3 | 65.1 | 62.0 | 44.8 | 57.1 | 62.8 | 57.8 | 71.7 | 78.1 | 82.4 | 77.8 |
| LLaVA1.6-13B | 63.3 | 75.5 | 81.1 | 78.9 | 56.4 | 71.3 | 79.7 | 75.0 | 82.8 | 86.9 | 89.8 | 85.6 |
| LLaVA1.6-34B | 81.0 | 84.9 | 88.7 | 86.2 | 71.1 | 83.2 | 89.3 | 86.5 | 91.2 | 92.7 | 94.5 | 91.6 |

V / S / T denote the visual, semantic, and textual modalities.

</details>

---

## 🗂️ Dataset

The dataset is available on 🤗 [Hugging Face](https://huggingface.co/datasets/CHIzhP/Chimera).

<p align="center">
  <img src="assets/pipeline.png" alt="Construction pipeline" width="95%"/>
</p>
<p align="center"><i>Construction pipeline: MetaCLIP-based diagram cleaning (~100k) → VLM-based tagging (~60k) → Gemini-based annotation with three consistency checks (7.5k).</i></p>

| Split | Bar | Line | Pie | Map | Bio. | Chem. | CS | Math. | Phys. | Others | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Test | 150 | 150 | 150 | 150 | 150 | 150 | 150 | 150 | 150 | 150 | 1,500 |
| Train (optional) | 900 | 350 | 0 | 2,000 | 900 | 1,600 | 0 | 150 | 100 | 0 | 6,000 |

Each example contains the following fields:

| Field | Description |
|---|---|
| `img_url` | Source URL of the Wikipedia diagram |
| `category` | Diagram category |
| `visual` | Original diagram (image bytes) |
| `semantic` | Rendered semantic graph (image bytes) |
| `textual` | Semantic triples as natural-language sentences |
| `QAs` | Four multiple-choice questions keyed by `Recognition`, `Understanding`, `Grounding`, `Reasoning`; each has `Question`, `Options` (A–D), and `Answer` |

```python
from datasets import load_dataset

dataset = load_dataset("CHIzhP/Chimera", split="test")
print(dataset[0]["QAs"]["Recognition"])
```

---

## 🚀 Evaluation

### Environment

```bash
# Clone repository
git clone git@github.com:CHIzhP/Chimera.git
cd Chimera

# Create environment
conda create -n chimera python=3.10 -y
conda activate chimera

# Install dependencies
pip install -r requirements.txt
```

### Run

```bash
cd evaluation

# Evaluate all four tasks on the full test set with original diagrams
python run.py --lvlm_path Qwen/Qwen2.5-VL-7B-Instruct --modality visual --task all --slice ":"

# Clever-Hans (blind) setting: replace the diagram with a blank image
python run.py --lvlm_path Qwen/Qwen2.5-VL-7B-Instruct --modality empty --slice ":"

# Split the test set into chunks (e.g., for parallel jobs)
python run.py --lvlm_path Qwen/Qwen2.5-VL-7B-Instruct --modality semantic --mode chunk --chunk_size 750 --chunk_idx 0
```

| Argument | Description |
|---|---|
| `--lvlm_path` | Hugging Face model ID to evaluate (see `evaluation/model_list.py` for supported models). |
| `--API_KEY` | API key for API-based models (Together AI). |
| `--modality` | Input modality: `visual` \| `semantic` \| `textual` \| `empty` (blank image, for the Clever-Hans setting). |
| `--task` | `Recognition` \| `Understanding` \| `Grounding` \| `Reasoning` \| `all` (default). |
| `--mode` | `debug` (default, use `--slice`) \| `chunk` (use `--chunk_size` and `--chunk_idx`). |
| `--slice` | Python-style slice of test indices in `debug` mode, e.g. `":"` (all) or `"0:100"`. |
| `--chunk_size` / `--chunk_idx` | Chunk size (default `750`) and chunk index in `chunk` mode. |
| `--max_new_tokens` | Maximum number of generated tokens (default `512`). |

Each question is answered in two generation stages (analysis → final choice), followed by rule-based option extraction. Outputs are saved to `output/benchmark/`.

---

## 📝 Citation

If you find CHIMERA useful, please cite our paper:

```bibtex
@article{chi2026chimera,
  title   = {{CHIMERA}: Diagnosing Visual Language Understanding Shortcuts in Vision-Language Models},
  author  = {Chi, Ziheng and Hou, Yifan and Pang, Chenxi and Cui, Shaobo and Akhtar, Mubashara and Sachan, Mrinmaya},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://arxiv.org/abs/2509.22437}
}
```

---

## 📄 License

The code is released under the [MIT License](https://opensource.org/licenses/MIT). The dataset is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); source diagrams are collected from Wikipedia and remain subject to their original licenses and attribution requirements.
