# D34H_SurvGBM

Code for the study *Comparative evaluation of pathology foundation models and transcriptomic integration for glioblastoma survival prediction* (TCGA-GBM).

The pipeline trains overall-survival models on frozen whole-slide image (WSI) embeddings, on RNA-seq embeddings, and on their concatenation:

- **WSI branch:** patch embeddings aggregated with gated attention-based MIL (ABMIL, MIL-Lab), or slide embeddings used directly. In both cases the embedding passes through a linear projection with layer normalization.
- **Survival head:** a DeepHazard network trained with the Cox partial likelihood plus L1/L2 regularization.
- **Evaluation:** 4 × 5 repeated cross-validation on the development cohort, with every model tested on a fixed held-out cohort (TCGA tissue source sites 27 and 41).
- **Tracking:** experiments run as Weights & Biases sweeps.

Supported WSI encoders: ResNet-50 (ImageNet), UNI2-h, CONCH v1.5, Prov-GigaPath (patch and slide), TITAN (slide).

## Repository structure

```
SurvWR/
  main.py                        # command-line entry point (one config + one sweep config)
  best_cv_heldout.py             # best configurations, WSI-only (full budget) and WSI+RNA-seq, all encoders
  best_cv_heldout_uni.py         # best configurations, WSI-only, full budget
  best_cv_heldout_uni_small.py   # best configurations, WSI-only, matched budget (multimodal subset only)
  best_cv_heldout_multi.py       # best configurations, WSI+RNA-seq
  best_cv_heldout_LP.py          # linear-probe variant (not reported in the paper)
  test_best_by_folds.py          # reload saved per-fold checkpoints and test on the held-out cohort
  _src/
    sweep_runner.py              # data loading, splits, training/evaluation loop, W&B sweeps
    sweep_runner_uni_small.py    # as above, WSI training restricted to the multimodal subset
    trainer.py, datasets.py
    models/                      # ABMIL encoder, DeepHazard head, fusion wrapper, linear Cox probe
    utils/                       # data loading, metrics, early stopping, plotting, helpers
    config/
      config_<encoder>.yaml      # paths, held-out centres, encoder, RNA embedding size, seed
      exp02/CV_sweep/            # hyperparameter grids
      exp02/BestConfigs_sweep/   # selected configurations (sweep_config_* = WSI-only, multi_sweep_config_* = WSI+RNA-seq)
scripts/                         # SLURM job scripts used on the FBK cluster
requirements.txt
```

## Installation

Python 3.10. The experiments were run with PyTorch 2.6.0 (CUDA 12.4).

```bash
pip install -r requirements.txt
export WANDB_API_KEY="<your key>"    # read from the environment; required by the sweeps
```

`requirements.txt` installs MIL-Lab and smooth-topk from GitHub at pinned commits.

## Required inputs

The data are not included. Paths are set in `SurvWR/_src/config/config_<encoder>.yaml`:

| Key | Content |
|---|---|
| `OS_METADATA_PATH` | CSV with overall survival (time, event) and modality availability per patient |
| `CLIN_PATH` | TCGA-GBM clinical table (patient BCR XML export) |
| `MRNA_EMB_PATH` | Folder with `20_split_4x5CV_heldout/embeddings_500_4x5CV_all_multi_TRAINVAL.csv` and `..._TEST.csv`: 500-dimensional RNA-seq embeddings with their `fold` and `set` (Train/Validation/Test) assignments |
| `WSI_EMB_PATHS` | One folder per encoder and granularity, with one file per slide named after its TCGA slide barcode: `.h5` files, or `.pt` files for Prov-GigaPath slide embeddings |
| `TEST_CENTERS` | Held-out tissue source sites (`["27", "41"]`) |
| `OUTPATH` | Output folder |

- **RNA-seq embeddings** were precomputed with DeepHazard (Sabbatini & Manganaro, 2025). The code that produces them is not part of this repository.
- **WSI embeddings** (patch and slide) were extracted with the Trident framework.
- **Data source:** WSIs, RNA-seq and clinical data are publicly available from the NCI Genomic Data Commons (TCGA-GBM).

## Running

Run from `SurvWR/`. Modules in `_src/` import one another by name, so both `SurvWR/` and `SurvWR/_src/` must be on `PYTHONPATH`:

```bash
cd SurvWR
export PYTHONPATH="$PWD:$PWD/_src:$PYTHONPATH"
```

**Hyperparameter search** (cross-validation on the development cohort):

```bash
python main.py --config _src/config/config_conch_v15.yaml \
  --sweep_config _src/config/exp02/CV_sweep/sweep_config_conch_v15.yaml \
  --mode cv --modality wsi
```

- `--modality`: `wsi` (WSI-only) or `wsi_rna` (WSI+RNA-seq).
- `--mode`: `cv` (train/validation), `cv_heldout` (train/validation plus held-out test for every run), or `test_heldout` (load the checkpoints given with `--ckpts_dir` and test on the held-out cohort).

**Final models with held-out evaluation** (selected configurations, repeated CV):

```bash
python best_cv_heldout.py            # WSI-only (full budget) and WSI+RNA-seq
python best_cv_heldout_uni_small.py  # WSI-only, matched budget
```

The `best_cv_heldout*.py` scripts and `test_best_by_folds.py` set `CONFIGS_DIR` and `SWEEP_CONFIGS_DIR` as absolute cluster paths at the top of the file. Edit these before running.

Each sweep writes logs and the selected configuration to `OUTPATH/<mode>/<modality>/<encoder>/<granularity>_emb/sweeps/<sweep_name>/`. Per-run metrics, including fold-level held-out C-index, are logged to W&B.

## Notes

- **Cluster paths:** the configs and SLURM scripts use the cluster's paths (`/D34H_CNSt_aizoOn`, `/mnt_md0_data`). Adapt them to your system.
- **Scripts that won't run as they are:**
  - `scripts/run_CV/` and `scripts/run_BestConfigs/` call `main.py` with an earlier argument format; current usage is shown above.
  - `scripts/launch.sh` and `scripts/md0_copy/` are environment-setup helpers for the FBK cluster.
  - `_src/sweep_runner_old.py`, `_src/CVSweeperByFold_runner.py` and `config_giga_slide_copy.yaml` are earlier versions kept for reference. `CVSweeperByFold_runner.py` imports a `config/global_config.py` that is not included.
- **Not in this repository:** the RNA-seq-only models and the statistical analysis (repeated-measures ANOVA, Nadeau–Bengio corrected t-tests).
- **Paper data:** the per-run held-out C-index values and the data splits used in the paper are provided as supporting information (S2 File).

## Citation

If you use this code, please cite the accompanying article (reference to be added on publication).
