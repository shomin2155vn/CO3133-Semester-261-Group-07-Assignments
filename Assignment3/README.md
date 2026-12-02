# Reproducing the Assignment 3 CrisisMMD Humanitarian Results

Use [Assignment3.ipynb](Assignment3.ipynb) to run EDA, rebuild the leakage-filtered CrisisMMD Humanitarian splits, evaluate the saved checkpoints for all four configurations (`image_only`, `text_only`, `concat_fusion`, and `cross_attn_fusion`), and regenerate all report tables, figures, modality support/conflict summaries, and the test-time modality-shuffle ablation. The same notebook can also retrain all four models across all three seeds in one Google Colab session. The [checkpoint archive](checkpoints/) is stored in this repository.

| Goal | Start here |
| --- | --- |
| Rebuild all report tables, figures, and ablation results using saved checkpoints | [1. Run the notebook with saved checkpoints](#1-run-the-notebook-with-saved-checkpoints) |
| Retrain all 4 configurations across seeds 42, 43, and 44 from scratch on Colab | [4. Retrain on Colab](#4-retrain-on-colab) |

---

## 1. Run the notebook with saved checkpoints

1. Open [Assignment3.ipynb](Assignment3.ipynb) in Google Colab. Its setup uses `/content` in GitHub mode and mounts Google Drive in Drive mode.
2. Select a **GPU runtime** (tested on NVIDIA Tesla T4) so frozen ResNet-18 and DistilBERT test-feature extraction and timing match the reported setup. The notebook can fall back to CPU, though feature extraction will be slower and timings will reflect that device.
3. Configure **Cell 1** before running the notebook:

```python
ARTIFACT_SOURCE = "github"
TRAIN_MODELS = False
RECOMPUTE_TEST = True
SAVE_REPORTS = True
SHOW_DUPLICATE_PAIRS = False
PIPELINE_VERSION = "crisismmd-humanitarian-5cfg-3seeds-50ep-fp32-lrp-ca128"
```

- `ARTIFACT_SOURCE = "github"` requires `TRAIN_MODELS = False` and sparse-clones `Assignment3/checkpoints/<PIPELINE_VERSION>/` from branch `main`.
- `RECOMPUTE_TEST = True` (recommended) loads each saved `best.pt`, verifies its `split_sha256`, runs test-set feature extraction and forward passes, and recomputes all test metrics, confusion matrices, and the modality-shuffle ablation. Set `RECOMPUTE_TEST = False` to reload saved `test_predictions.csv` directly without recomputing test predictions (note that Cell 23 still extracts test features if `RUN_MODALITY_SHUFFLE_ABLATION = True`).
- `SHOW_DUPLICATE_PAIRS = False` keeps Leakage Prevention concise; set it to `True` only if you want to visually inspect side-by-side duplicate candidate pairs.

4. Run **Cell 2** (dependency setup). By default (`INSTALL_FROM_REQUIREMENTS = False`), it installs the required packages (`datasets`, `ftfy`, `ImageHash`, `transformers`, `scikit-learn`, `numpy`, `pillow`, `scipy`, `PyWavelets`, `pandas`, `matplotlib`, `tokenizers`, `tqdm`, `ipython`) on top of Colab's PyTorch/TorchVision runtime. To install the exact pinned versions from the archived `requirements.txt`, set:

```python
INSTALL_FROM_REQUIREMENTS = True
REQUIREMENTS_PATH = ARTIFACT_DIR / "requirements.txt"  # or upload requirements.txt to /content
```

If pip upgrades or downgrades packages already loaded in the kernel, restart the runtime once before continuing.

---

## 2. Rebuild the data split

Run **Section 1 (Dataset Loading, Cleaning & EDA)** and **Section 2 (Leakage Prevention)** in order. The notebook downloads the pinned Hugging Face dataset `pranitchawla/crisismmd-mteb` (`humanitarian` configuration, revision `a935fda3cee8a5250746a8d1d6278214d615cc89`) containing `8,079` published `text_img_agreed_lab` pairs across 5 classes.

The leakage audit combines exact checks (tweet ID, image ID, Unicode NFKC case-folded cleaned text, MD5/SHA-256 file bytes, decoded RGB pixel SHA-256) with perceptual hashing (64-bit pHash at Hamming distance $\le 5$, verified against a fixed SHA-256 mapping and manual visual review of all 153 candidates: 106 confirmed, 47 distinct, 0 pending). Connected components are retained in their highest-priority split (**test**, then **validation**, then **train**), removing 139 rows (`1.72%`) and yielding the verified split hash `8424141921fc97669b9bc7654105f3fe4e64645967faffb6e60dd1fe7affdc08`:

| Split | Published pairs | Excluded | Retained pairs |
| --- | ---: | ---: | ---: |
| Train | 6,126 | 124 | 6,002 |
| Validation | 998 | 14 | 984 |
| Test | 955 | 1 | 954 |
| Total | 8,079 | 139 | 7,940 |

**Deterministic preprocessing (no data augmentation):**
- **Images:** EXIF-corrected RGB, aspect-ratio-preserving bilinear resize so the longer side equals `224` pixels, centered black padding to `224 × 224`, and ImageNet-1K channel normalization.
- **Text:** HTML entity unescaping and `ftfy` encoding repair, removal of `RT @user:` prefixes, URLs, and `@mentions`, stripping `#` while keeping hashtag words, and whitespace normalization; tokenized with `distilbert-base-uncased` using fixed-length padding/truncation to `64` tokens (`padding="max_length", max_length=64`).

---

## 3. Regenerate the report outputs

Run the remaining cells (**Sections 3–8**) from top to bottom. The notebook evaluates all `12` saved runs (`4` configurations × `3` seeds: `42, 43, 44`), verifies each checkpoint against `SPLIT_SHA`, and regenerates every table and figure reported in Sections 1–3.

In GitHub mode, outputs are written to `/content/crisismmd_reproduce/<PIPELINE_VERSION>/`. With `SAVE_REPORTS = True`, look for:

| Path | Contents |
| --- | --- |
| `run_config.json`, `results.csv`, `feature_timing.csv`, `requirements.txt` | Effective configuration, split hash, per-run test results, extraction timings, and pinned environment |
| `analysis/eda/1_3_*.csv`, `analysis/eda/1_3_*.png` | Section 1.3 EDA tables (pair audit, top-10 resolutions, raw tweet lengths, surface artifacts, class imbalance) and figures |
| `analysis/three_seeds_42_43_44_quantitative_summary.csv` | Overall test performance, parameter counts, and timing (`mean ± STD`) |
| `analysis/three_seeds_42_43_44_<config>_per_class_summary.csv` | Per-class OvR accuracy, precision, recall, and F1 (`mean ± STD`) |
| `analysis/three_seeds_42_43_44_<config>_learning_curves.png`, `*_confusion_matrices.png` | Three-seed training/validation curves and count + row-normalized confusion matrices |
| `analysis/three_seeds_42_43_44_unimodal_agreement_{runs,summary}.csv` | Mutually exclusive 5-group Support vs. Conflict agreement matrix (`Both Correct`, `Consistent Wrong`, `Image Only Correct`, `Text Only Correct`, `Divergent Wrong`) |
| `analysis/seed42_<config>_{correct,small_margin_correct,high_score_errors}.png` | Primary-seed (`42`) qualitative prediction galleries |
| `analysis/three_seeds_42_43_44_modality_shuffle_{runs,summary}.csv`, `*_ablation.png` | Test-time modality-shuffle ablation (`Original`, `Shuffled Image`, `Shuffled Text`) |

---

## 4. Retrain on Colab

1. Use a Colab GPU runtime (Tesla T4) and set `ARTIFACT_SOURCE = "drive"` and `TRAIN_MODELS = True` in **Cell 1**.
2. Drive mode writes all checkpoints, logs, CSVs, and figures to `/content/drive/MyDrive/Deep_Learning/Assignment3/<PIPELINE_VERSION>/`. Change `PIPELINE_VERSION` if you want to keep previous runs untouched.
3. Choose **Run all**. Because frozen ResNet-18 and DistilBERT features are extracted once in a single FP32 pass (~92 s for train + validation) and cached in CPU RAM (~1.97 GiB), training all `4` configurations × `3` seeds × `50` epochs completes in a single Colab session (~5 minutes total on a Tesla T4).

**Training protocol summary:**
- **Configurations:** `image_only` (132,613 trainable params), `text_only` (198,149), `concat_fusion` (330,757), and `cross_attn_fusion` (`d_c = 128`, 4 heads, 437,125 trainable params), all built on frozen FP32 ResNet-18 (`11,176,512` params) and DistilBERT (`66,362,880` params) in `eval()` mode.
- **Optimization:** FP32, `50` epochs (no early stopping), batch size `128` (`32` for feature extraction), unweighted cross-entropy loss, `AdamW` (`weight_decay = 1e-2`), initial learning rate `1e-3` for `image_only` / `text_only` / `concat_fusion` and `5e-4` with gradient norm clipping `1.0` for `cross_attn_fusion`, and `ReduceLROnPlateau(mode='min', factor=0.5, patience=3, min_lr=1e-6)` stepped on validation loss.
- **Checkpoint selection:** Highest validation Macro-F1 (earliest epoch selected on ties); restored before test evaluation and modality-shuffle ablation.
- **Seeds & reporting:** Seeds `42, 43, 44`, summarized as `mean ± STD`.
