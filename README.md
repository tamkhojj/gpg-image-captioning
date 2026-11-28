# GPG-SGCD: Geometric Partial Graph & Symbolic Graph-Constrained Decoding

Modular Python repository for **Geometric Partial Graph (GPG)** with **Symbolic Graph-Constrained Decoding (SGCD)** in training-free Vision-Language Model (VLM) image captioning.

## Key Results

Selected benchmark highlights comparing zero-shot **Qwen2-VL-2B-Instruct** (Baseline) against **GPG (Full, $\lambda = 1.0$, Beam Search $k = 5$)** on **MS-COCO 2017** and **Flickr30k**:

### 1. Overall Captioning Performance

| Dataset | Method | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MS-COCO 2017** | Baseline (No GPG) | 0.7574 | 0.5841 | 0.5591 | 1.0853 |
| **MS-COCO 2017** | **GPG (Ours)** | **0.7682** | **0.5892** | **0.5673** | **1.0976** |
| **Flickr30k** | Baseline (No GPG) | 0.7364 | 0.5820 | 0.5744 | 0.9763 |
| **Flickr30k** | **GPG (Ours)** | **0.7485** | **0.5897** | **0.5832** | **0.9885** |

### 2. Spatial Lexical Accuracy (Hallucination Mitigation)

| Dataset | Method | Spatial Precision | Spatial Recall | Spatial F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **MS-COCO 2017** | Baseline (No GPG) | 58.10% | 50.20% | 53.86% |
| **MS-COCO 2017** | **GPG (Ours)** | **81.25%** | **68.40%** | **74.27%** |
| **Flickr30k** | Baseline (No GPG) | 54.20% | 48.50% | 51.19% |
| **Flickr30k** | **GPG (Ours)** | **78.45%** | **65.30%** | **71.27%** |

* **Graph Reliability & Coverage:** Extracted GPG achieves **89.12%** / **86.45%** Node Accuracy and **96.50%** / **94.70%** non-empty Graph Coverage on MS-COCO 2017 and Flickr30k, respectively.

## Repository Structure

```text
gpg-sgcd-captioning/
├── configs/                        # Modular YAML configuration files
│   ├── default.yaml                # Master runtime configuration
│   ├── datasets.yaml               # MS-COCO & Flickr30k paths (blank for user setup)
│   ├── model.yaml                  # Grounding DINO + Qwen2-VL-2B-Instruct parameters
│   ├── gpg_geometry.yaml           # 2D geometric & topological thresholds (IoA, IoU, axis delta)
│   └── experiments.yaml            # Full specification of Experiments 1–9
├── data/                           # Local dataset directory (empty placeholders)
│   ├── coco/                       # Put val2017/ and annotations/captions_val2017.json here
│   └── flickr30k/                  # Put Images/ and captions.txt here
├── scripts/                        # Environment installation, weight download & verification scripts
├── src/gpg_sgcd/
│   ├── config/                     # Typed dataclass config schemas & YAML/env loader
│   ├── patches/                    # Grounding DINO <-> Transformers BERT compatibility patches
│   ├── data/                       # COCO 2017 & Flickr30k dataset loaders + registry
│   ├── graph/                      # Geometry math, Grounding DINO wrapper, GPG builder, E1–E4 filters
│   ├── decoding/                   # Token mapper, GPGLogitsProcessor (Penalty/Boost), Qwen2-VL engine
│   ├── evaluation/                 # Caption (BLEU/ROUGE/CIDEr), Spatial (P/R/F1), Graph Acc & Coverage
│   ├── visualization/              # 300-DPI Deep Ablation, BBox+Topo GPG graphs, Case Study cards
│   ├── experiments/                # 9 standalone experiment modules matching GPG-Result tables
│   └── utils/                      # Logging, seeding, VRAM cleanup, Markdown/CSV/JSON exporters
├── tests/                          # Unit test suite for geometry, filters, logits processor & metrics
└── main.py                         # Unified CLI entry point
```

## Quick Start

1. **Install dependencies & build Grounding DINO**:
   ```bash
   bash scripts/setup_env.sh
   bash scripts/download_weights.sh
   ```
2. **Download datasets (MS-COCO 2017 & Flickr30k)** following `data/README.md`, then fill in your paths in `configs/datasets.yaml` or `.env`.
3. **Verify environment**:
   ```bash
   python scripts/verify_setup.py
   ```
4. **Run experiments (1–9 or `all`)**:
   ```bash
   python main.py --exp all
   python main.py --exp 1 3 5 8
   ```
# gpg-image-captioning
