# Evaluating DNA-encoded library data for adapting pretrained compound–protein interaction models

This repository contains the core scripts for comparing seven compound–protein interaction models before and after fine-tuning on DNA-encoded library (DEL) selections. The **Model guide** below shows how to train a baseline or load one, adapt it to a target, and score compounds. If you already have the analysis tables, go directly to [Manuscript figures](#manuscript-figures).

**What you need to supply.** This is a source archive. The datasets, split definitions, feature databases, checkpoints, model configuration files, and prepared figure inputs are external. Some scripts also import modules from the original analysis workspace. A fresh clone supports source inspection. Training and rendering require the resources listed below.

## Set up the workspace

Run this once in Bash from the repository root. The paths preserve the original directory names.

```bash
export MANUSCRIPT="$PWD"
export MODELS="$MANUSCRIPT/model_training"
cd "$MODELS"
python ConPLex/scripts/run_archive_training.py list
```

The last command lists prepared ConPLex datasets and can return an empty list. To find paths that need editing before a run, use `grep -rnE '/share/home/|/share/apps/|#SBATCH' "$MODELS"`. Check Python path constants, shell `cd` commands, interpreter and CUDA paths, log directories, and scheduler options. Make a writable copy of each launcher before adapting it.

Use a separate environment for each model. Match the original model's Python, PyTorch, CUDA and graph-library versions to the checkpoint and hardware. In particular, MMF-DTI uses PyTorch Lightning, DTIAM uses AutoGluon Tabular and LightGBM, and GraphBAN uses DGL. No single pinned environment is included. For plotting, start with NumPy, pandas, SciPy and Matplotlib, then restore the project-specific imports listed below.

### Choose one target first

The six ZINC fine-tuning arrays use the following zero-based order. ColdstartCPI uses a dataset name instead of an array index.

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Target | BRD4 | CAIX | sEH | AuroraA | DDR1 | MAPK14 | CK1a | CK1d | PARP2 |

1. Prepare the baseline splits and features, or supply a compatible `cold_v4` checkpoint. Keep the baseline and each target-specific run in separate output directories.
2. Prepare the target training and validation splits. In the ZINC examples, `1to10` means one positive for every ten negatives. The negative source used to fine-tune a model and the library used to evaluate it are separate choices.
3. Select checkpoints using validation results. Score the same held-out compounds with the baseline and adapted models. Retain compound IDs, target, label, score, model, training condition and test library so the predictions can be paired.
4. For Slurm, test one target with `sbatch --array=0 <adapted-launcher.sh>` after replacing the placeholder. When the outputs look correct, submit the launcher with its original `0-8%3` range. The array cap allows up to three concurrent tasks.

## Model guide

Each block starts in the relevant model directory. Replace example paths under `/path/to` with local files. The commands illustrate the interfaces in this archive. The linked launchers record model-specific settings and input checks.

### 1. ColdstartCPI

[Training code](model_training/ColdstartCPI/Train/ColdstartCPI/train_hitscreen_singlefold.py) · [Ratio preparation](model_training/ColdstartCPI/prepare_all9_del_finetune_ratios.py)

Place datasets under `ColdstartCPI/Datasets/<dataset>/`. For fold 0, the loader reads `warm_start/{train,valid,test}_set0.csv`, `full_pair.csv` and precomputed compound and protein features under `feature/`. Run from the nested training directory because the loader uses relative paths.

```bash
cd "$MODELS/ColdstartCPI/Train/ColdstartCPI"
python train_hitscreen_singlefold.py --dataset HitScreen --fold 0 --output_dir runs/base
python train_hitscreen_singlefold.py --dataset HitScreen_DELFT_BRD4_ratio_1to10 \
  --init_checkpoint runs/base/valid_best_checkpoint.pth --freeze_mode head_only \
  --output_dir runs/BRD4
```

`head_only` is an example. The trainer also supports `none`, `freeze_feature_units` and `lora_head`. For screening, pass `--dataset-dir`, `--checkpoint`, `--output-dir` and `--model-name` to `predict_hitscreen_all9_single.py`. **The ratio preparation script copies validation pairs into a placeholder test split.** Use an independent screen for reported test metrics.

### 2. ConPLex

[Training wrapper](model_training/ConPLex/scripts/run_archive_training.py) · [ZINC launcher](model_training/ConPLex/run_all9_zincneg_1to10_coldv4_mlp_head_lr5e5_ep10_array.sh)

Create `datasets_hs_conplex/<dataset>/DAVIS/{train,val,test}.csv` with columns `SMILES`, `Target Sequence` and `Label`. For the MLP head, restore `config/hitscreen_cold_v4_pretrain_mlp_head.yaml` and `config/hitscreen_finetune_from_cold_v4_mlp_head.yaml`. Run each check, then remove `--dry-run` to train. Finish pretraining before checking the fine-tuning checkpoint.

```bash
cd "$MODELS/ConPLex"
python scripts/run_archive_training.py pretrain --dataset cold_v4 --architecture mlp_head --dry-run
python scripts/run_archive_training.py finetune \
  --dataset finetune_all9_ZINCneg_1to10/BRD4/ratio_1to10 \
  --checkpoint /path/to/best_model.pt --architecture mlp_head --epochs 10 --lr 5e-5 --dry-run
```

The wrapper records the command in `command.json` under the run directory. The default output root is `archive_runs/`. For Slurm, submit from `$MODELS/ConPLex` so the job can use `SLURM_SUBMIT_DIR`. To override the working directory and Python interpreter, set `CONPLEX_ARCHIVE_ROOT` and `CONPLEX_PYTHON` to the local paths.

### 3. DTIAM

[Baseline](model_training/DTIAM/code/run_hitscreen_dtiam_pretrain.py) · [Target adaptation](model_training/DTIAM/code/finetune_all9_zincneg_1to10_dtiam_frozen_head.py)

Supply `data/hitscreen/cold_v4/features/{compound,protein}_features.pkl` and `data_folds/warm_start/` under the same dataset. Check the feature extractor paths and target CSV root in the adaptation script.

```bash
cd "$MODELS/DTIAM"
python code/run_hitscreen_dtiam_pretrain.py --dataset cold_v4
ft=code/finetune_all9_zincneg_1to10_dtiam_frozen_head.py
python "$ft" --stage extract_missing --targets BRD4 --device cuda
python "$ft" --stage train_predict --targets BRD4 --device cuda
```

The first command trains an AutoGluon baseline. The adaptation step combines features with baseline scores and fits a LightGBM classifier. Inspect the target's validation predictions and metrics under `OUT_DIR` before screening.

### 4. GraphBAN

[Inductive trainer](model_training/GraphBAN/inductive_mode/run_model.py) · [Full target workflow](model_training/GraphBAN/run_all9_zincneg_1to10_cold_v4_finetune_lr5e6_ep10_array.sh)

Restore `inductive_mode/GraphBAN_DA.yaml` for the `--disable_da` workflow and supply the ESM and ChemBERTa resources. For baseline training, generate a teacher file from the training split, then run the inductive model without `--init_model`. The example follows the launcher defaults of 10 teacher epochs and seed 12.

```bash
cd "$MODELS/GraphBAN"
python inductive_mode/teacher_gae.py --train_path train.csv --seed 12 --epoch 10 --teacher_path teacher.parquet
python inductive_mode/run_model.py --train_path train.csv --val_path val.csv --test_path test.csv \
  --seed 12 --mode inductive --teacher_path teacher.parquet --disable_da --output_dir runs/base \
  --esm_model_path /path/to/esm --chemberta_path /path/to/chemberta
```

For adaptation, run `prepare_all9_zincneg_graphban.py --target BRD4` with Python. Regenerate the teacher from the target training split, change all split paths and the output directory, and add `--init_model /path/to/base.pth --freeze_strategy bcn_mlp --max_epoch 10 --lr 5e-6`. The launcher calls `inductive_mode/predict.py` and then `calculate_screening_metrics.py` with score column `pred` and label column `Y`.

### 5. HitScreen

[Trainer](model_training/HitScreen/main_2.py) · [Fine-tuning launcher](model_training/HitScreen/run_all9_zincneg_1to10_coldv4_ft_lr2e5_ep10_array.sh)

Supply a **pretrained HitScreen checkpoint**, a folder containing `train.csv` and `val.csv`, and matching molecular and protein embedding databases. The included training entry point restricts trainable parameters even when a checkpoint is missing. Verify that the checkpoint loaded before using a run as a fine-tuned model.

```bash
cd "$MODELS/HitScreen"
python main_2.py --data /path/to/BRD4_ZINC_1to10 --run_name BRD4_ft \
  --smiles_db_path /path/to/smiles.db --protein_db_path /path/to/protein.db \
  --checkpoint_path /path/to/base.pth --pos_neg_ratio 0.1 --finetune_strategy precise_qv \
  --max_epoch 10 --batch_size 32 --lr 2e-5 --dropout 0.5
```

`precise_qv` updates the classifier and query/value projections. `build_all9_zincneg_train_embedding_db.py` prepares the molecular database given its upstream features. The screening launchers require the external `screening_11betaHSD1.py`.

### 6. MMF-DTI

[Baseline](model_training/MMF_DTI/run.py) · [Checkpoint trainer](model_training/MMF_DTI/run_finetune_from_ckpt.py)

Supply a YAML configuration for each run, the corresponding CSV splits and features, and a Lightning checkpoint for adaptation. The archived array calls `prepare_all9_zincneg_mmf_finetune.py`, which is external. If you have already prepared the files, invoke the trainers directly.

```bash
cd "$MODELS/MMF_DTI"
python run.py -c /path/to/baseline.yaml -s 42
python run_finetune_from_ckpt.py -c /path/to/BRD4.yaml -s 42 --init-ckpt /path/to/base.ckpt
```

The ZINC launcher uses full fine-tuning. Its target configuration should specify 10 epochs and a learning rate of `5e-6`. Use `aggregate_all9_mmf_screen.py` after the prediction files are available.

### 7. PSICHIC

[Trainer](model_training/PSICHIC/main.py) · [Fine-tuning launcher](model_training/PSICHIC/run_all9_zincneg_1to10_cold_v4_finetune_array.sh)

Provide `train.csv`, `test.csv` and a separate `valid.csv` in the dataset folder. For a classification baseline, supply the model configuration and omit `--trained_model_path`.

```bash
cd "$MODELS/PSICHIC"
python main.py --datafolder /path/to/base_data --config_path /path/to/config.json \
  --result_path result/base --classification_task True --regression_task False \
  --mclassification_task 0 --device cuda:0
```

For adaptation, run `python prepare_all9_zincneg_psichic_finetune.py --targets BRD4`. Set `MODEL_DIR` in the launcher to the directory containing `config.json`, `degree.pt` and `model.pt`. The launcher trains selected output and attention layers for 10 epochs at `5e-5` for sEH, DDR1 and CK1a, and `5e-6` for other targets. Use `screening.py` to score compounds. The launcher's enrichment conversion requires the external `psichic_screening_to_ef.py`.

## Manuscript figures

The figure programs read **prepared analysis tables and structural files**. Running the model trainers alone will not produce all of these inputs. In each script, review `OUT`, `ROOT`, `SOURCE`, `sys.path` and any `public_data_control` references. Several paths are relative to the original project hierarchy. Restore that layout or redirect the paths to local copies before rendering. Use a separate working copy for new renders because the scripts reuse output names.

| Figure | What it shows | Inputs and preparation |
|---|---|---|
| [2](figure_2_negative_sources_and_public_controls/plot_figure_2.py) | DEL versus public-control gains, negative sources and top-ranked hit overlap | Supply the gain tables, target-union summary, molecule and scaffold details, and `plot_public_del_and_negative_source_combined.py`. `top1_overlap_sources.py` collects existing overlap files. |
| [3](figure_3_deepcoy_gains_and_kinase_coverage/plot_figure_3.py) | Fine-tuning gains, baseline performance and retained kinase chemical space in the DeepCoy setting | Restore the quadrant and Recall@1% tables, matched baseline data, reference coverage summaries and the five `plot_*` modules imported from `ANALYSIS_DIR`. `collect_delta_faceted_sources.py` collects existing analysis outputs. |
| [4](figure_4_selection_signals_and_building_blocks/plot_figure_4.py) | Positive selection signal, mean gain and building-block composition | Place the `<STEM>_signal_detail.csv`, `<STEM>_signal_summary.csv` and `<STEM>_association_source.csv` files beside the script. Use its `STEM` constant. Check the public analysis paths and `BB_SOURCE` or supply the local `<STEM>_BB_source_data.csv`. |
| [5](figure_5_scaffold_coverage_ranking_and_potency/plot_figure_5.py) | Scaffold coverage, rank changes and potency | Supply `panels_ABEF_source_data.csv`, `panels_CD_source_data.csv` and `panel_G_source_data.csv` beside the script. To rebuild them, run `python prepare_combined_source_data.py` with the original rankings, potency tables and its external `analyze_*` modules. Rendering imports `plot_activity_rank_reshaping.py`. |
| [6](figure_6_residue_contacts_and_ligand_overlays/plot_figure_6.py) | Changes in residue contacts and overlays with co-crystal ligands | Run `python calculate_residue_contacts.py` with `protein_atoms.csv` and `coordinates.npz`, then `python compare_cocrystal_poses.py` with receptor and pose files. Place the input poses under `outputs/glide_pose_overlays_2026-11-05/`. Restore `assemble_paired_contact_and_pose_20261111.py` and point its `POSE_ROOT` to `outputs/selected_cocrystal_poses_2026-11-11/` before assembly. Both paths are relative to the repository root. |

Run one figure at a time. This Bash example selects Figure 4. Change `n` to 2, 3, 5 or 6 for another figure.

```bash
n=4
figdir=( "$MANUSCRIPT"/figure_"${n}"_* )
( cd "${figdir[0]}" && MPLBACKEND=Agg python "plot_figure_${n}.py" )
```

Figures 2–5 write PDF, SVG, PNG and TIFF files in their figure directories. Figure 6 writes PDF and PNG files under `outputs/figure_6_contacts_and_overlays_2026-11-12/`. Check the preview for missing fonts and clipped labels, then compare the plotted target and model counts against the input tables.
