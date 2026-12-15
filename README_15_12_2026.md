# Jersey Number Recognition — Release 2

## Overview

A PyTorch multi-task jersey-number classifier delivered to Nikon.
player image (96x96 input), the model predicts:

- **Digit 1** — first digit of the jersey number
- **Digit 2** — second digit of the jersey number
- **State** — one of:
  - `state0` — empty / no jersey number visible
  - `state1` — 1–2 digit number
  - `state2` — 3+ digit number

### Hard constraints
- **FLOPs / MACs ≤ 27.1M** — KD-student model measures
  **FLOPs: 25.141M, Params: 231.512K, MACs: 0.026060672** (via
  `jerseyNumberRecognitior_Testing.py`'s built-in `flopth`/`thop` measurement).
- Every code change is marked `# HCL Change`.

## 2. Environment

```bash
conda activate jersey_env_cu128
```

## 3. Folder structure

```
/home/eng_bhavana/workspace_final/Release2_final/
|-- code
|   |-- State_Testing_script_121226.py
|   |-- inference_file.py
|   |-- jerseyNumberRecognitiorWithState_Testing.py
|   |-- jerseyNumberRecognitior_Testing.py
|   |-- jerseyNumberRecognitior_Training.py
|   |-- logs
|   |-- output
|   |-- results
|   |   |-- Fig
|   |   |-- Test
|   |   `-- Test_state
|   |-- subModules
|   |   |-- __pycache__
|   |   `-- backbone_ying.py
|   `-- utils
|       |-- __pycache__
|       |-- autoAugment.py
|       |-- body_crop.py
|       |-- jersey_dataset.py
|       |-- lossWithState.py
|       |-- real3_digits.py
|       `-- util.py
|-- requirements.txt
|-- results
|   |-- Fig
|   |-- Test
|   |   |-- angleAnaly_d1.png
|   |   |-- angleAnaly_d2.png
|   |   |-- digit_bar_graph.png
|   |   |-- heatmap.png
|   |   |-- per_class_d1.png
|   |   |-- per_class_d2.png
|   |   |-- scaleAnaly_d1_resized.png
|   |   |-- scaleAnaly_d2_resized.png
|   |   `-- scaleAnaly_state.png
|   `-- Test_state
|       `-- scaleAnaly_state.png
|-- torchinductor_eng_bhavana
`-- weights
    |-- checkpoints
    |   |-- kd_student
    |   `-- scratch
    `-- onnx
        |-- kd_student
        `-- scratch

24 directories, 24 files
```

> Before final handoff, confirm `weights/checkpoints/` holds the same
> (or newer/better) checkpoints as what was actually tested under
> `code/checkpoints/`.

## 4. Data

| Folder | Purpose |
|---|---|
| `Training_HCL` → `Training_HCL_101226` (symlink) | Training set (32,687 images). Symlink fixes a path mismatch between the expected folder name (`Training_HCL`) and the actual delivered folder name. |
| `validation/` | General validation set (13,503 images). |
| `JerseyNumber_Validation_Dataset/` | Validation set used for **digit accuracy** (with `jerseyNumberRecognitior_Testing.py`). Labels are `.json`. |
| `validation_for_State/` | Validation set used for **state accuracy** (with `State_Testing_script_121226.py`). Labels are `.txt` (`class_id cx cy w h`, normalized). This produced the confirmed release result (§6). |
| `test_clean/`, `test_hard/` | **Splits of `JerseyNumber_Validation_Dataset`** (clean = easier subset, hard = harder subset). |
| `number_labels/` (`DIGIT_BOX_DIR`) | 36,134 `.txt` label files, `class_id cx cy w h` (normalized), hashed image-ID filenames. Consumed during training as digit-box ground truth — likely by `real3_digits.py` for synthetic 3-digit sample generation. |
| `Testing_WithEmptyJersey/` | HCL testing data. |
| `validation_dataset_Ying/` | Validation dataset provided by Nikon. |

## 5. Weights / checkpoints

| Checkpoint | Trained via | FLOPs/MACs | Notes |
|---|---|---|---|
| `kd_student/jerseyNumberRecognitior_best_KD_student.pth` | Knowledge distillation (student) | **25.141M FLOPs** (within 27.1M limit) | Confirmed-tested checkpoint. |
| `scratch/` | from-scratch (no `--pre_trained_model`) | 25.141M FLOPs (within 27.1M limit) | checkpoint confirmed. |

ONNX exports live under `weights/onnx/{kd_student,scratch}/`.

## 6. Confirmed test results (this release)

Run against `checkpoints/kd_student/jerseyNumberRecognitior_best_KD_student.pth`:

**FLOPs/MACs compliance** (`jerseyNumberRecognitior_Testing.py`):
```
model FLOPs:25.141M  Params:231.512K  Macs:0.026060672
```

**State accuracy** (`State_Testing_script_121226.py`, against `validation_for_State/`):

| Metric | Accuracy |
|---|---|
| Overall | **94.37%** |
| state0 (empty) | **96.50%** |
| state1 (1–2 digit) | **96.70%** |
| state2 (3+ digit) | **89.89%** |

## 7. Pipeline overview

```
Raw images + labels
      │
      ▼
[BODY_CROP]  utils/body_crop.py — crops to player body region
      │        
      │        
      ▼
[Augmentation]  utils/autoAugment.py, LOWRES flag in jersey_dataset.py
      │
      ▼
[Dataset]  utils/jersey_dataset.py — loads images + number_labels/ boxes,
      │    REAL3_EXTRA synthetic 3-digit samples via real3_digits.py
      ▼
[Training]  code/jerseyNumberRecognitior_Training.py
      │     - MultiTaskLearnerWithState (subModules/backbone_ying.py)
      │     - optional KD (TEACHER env var) 
      │     - optional EMA shadow weights (EMA_DECAY)
      ▼
[Checkpoint]  weights/checkpoints/{scratch,kd_student}/*.pth
      │
      ▼
[Testing]  3 scripts — see README_code.md for exact commands/args
      │     - jerseyNumberRecognitior_Testing.py        (digit accuracy, .json labels)
      │     - jerseyNumberRecognitiorWithState_Testing.py (+ scale/angle robustness)
      │     - State_Testing_script_121226.py              (state accuracy, .txt labels)
      ▼
[Results]  results/Fig, results/Test, results/Test_state (plots + metrics)
```

