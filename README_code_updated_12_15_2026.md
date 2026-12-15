# `code/` folder guide — Release 2

## Folder layout

```
code/
├── jerseyNumberRecognitior_Training.py        # Main training script (KD, EMA, state head)
├── jerseyNumberRecognitior_Testing.py          # Testing: digit accuracy, FLOPs/MACs
├── jerseyNumberRecognitiorWithState_Testing.py # Testing: + scale/angle robustness analysis
├── State_Testing_script_121226.py              # Testing: state accuracy
├── inference_file.py                           # Inference: predicts digit 1, digit 2 and state on new images
├── subModules/
│   └── backbone_ying.py                        # Model backbone (HIGH_RES stride/dilation logic)
├── utils/
│   ├── body_crop.py        # Body-crop preprocessing
│   ├── jersey_dataset.py   # Dataset loader, LOWRES augmentation flag
│   ├── autoAugment.py      # Augmentation policies
│   ├── real3_digits.py     # Synthetic 3-digit sample generation
│   ├── lossWithState.py    # Loss functions (digit1, digit2, state heads)
│   └── util.py
├── logs/                   # Training run logs
├── output/                 # output
├── results/                # test outputs (Fig/, Test/, Test_state/)
```

## `# HCL Change` convention

Every change from the client's original codebase is tagged inline with
`# HCL Change`.

## Training

### Training commands (all fine-tune from `checkpoints/jerseyNumberRecognitior_best.pth`)

**1. Normal / scratch fine-tune:**
```bash
BODY_CROP=1 DIGIT_BOX_DIR="$DATA/number_labels/" LOWRES=1 REAL3_EXTRA=2500 \
python jerseyNumberRecognitior_Training.py \
  --epochs 480 --batch_size 16 --sticker_prob 0 \
  --pre_trained_model checkpoints/jerseyNumberRecognitior_best.pth
```

**2. Teacher training (high-res):**
```bash
HIGH_RES=1 BODY_CROP=1 DIGIT_BOX_DIR="$DATA/number_labels/" LOWRES=1 REAL3_EXTRA=2500 \
python jerseyNumberRecognitior_Training.py \
  --epochs 480 --batch_size 16 --sticker_prob 0 \
  --pre_trained_model checkpoints/jerseyNumberRecognitior_best.pth
```

**3. KD / student training (distills from teacher):**
```bash
TEACHER=checkpoints/Teacher_model/jerseyNumberRecognitior_best_teacher.pth \
KD_ALPHA=<value> KD_T=<value> EMA_DECAY=<value> \
BODY_CROP=1 DIGIT_BOX_DIR="$DATA/number_labels/" LOWRES=1 REAL3_EXTRA=2500 \
python jerseyNumberRecognitior_Training.py \
  --epochs 480 --batch_size 16 --sticker_prob 0 \
  --pre_trained_model checkpoints/jerseyNumberRecognitior_best.pth
```

### Dataset classes (`utils/jersey_dataset.py`)

**Training class `jerseyWithState_Dataset`:**
- Folder layout: `root/images` + `root/labels`
- Label format `[number, x, y, w, h]` → state auto-derived (`-1`→state0,
  1–2 digit→state1, 3+→state2)
- `_paste_random_number()` — original number-sticker (state0 → state2).
  Superseded by the text-sticker patch, which keeps the label at state0
  instead.
- `_real3_cands()` / `_make_three_from_two()` — generates genuine 3-digit
  samples from real digit boxes (`REAL3_EXTRA`/`REAL3_PROB`)

**Validation class `jerseyWithState_ValidationDataset`:**
- Same `root/images` + `root/labels` layout
- Accepts flexible label formats: whole number, space-separated digits,
  one-digit-per-line, or blank/`-1` for no jersey

### Environment variables

| Var | Purpose | Status |
|---|---|---|
| `DIGIT_BOX_DIR` | Path to digit-box label files (`number_labels/`) — consumed by `real3_digits.py` for synthetic 3-digit generation | Confirmed path/format; exact consumer file to be confirmed via `grep -rn "DIGIT_BOX_DIR" code/` |
| `LOWRES` | **Data augmentation** flag — in `jersey_dataset.py` | Confirmed |
| `REAL3_EXTRA` | Number of extra synthetic 3-digit samples to generate | Confirmed |
| `HIGH_RES` | **Model architecture** flag — `model = MultiTaskLearnerWithState(high_res=...)`, affects backbone stride/dilation in `backbone_ying.py`. | Confirmed |
| `BODY_CROP` | Enable body-crop preprocessing (`utils/body_crop.py`) | Confirmed |
| `TEACHER` | Path to teacher checkpoint — gates KD on/off | Confirmed |
| `KD_ALPHA` | KD loss weighting | Confirmed present, exact value/tuning not documented here |
| `KD_T` | KD temperature | Confirmed present |
| `EMA_DECAY` | EMA shadow-weight decay for validation/checkpointing | Confirmed |
| `BLANK_W` | Loss weighting (likely for empty/state0 class) | Present in code, exact effect not fully documented |
| `LR_MAX` | Max learning rate | Present in code |
| `CYCLE` | **Unconfirmed** — exact function not yet traced | TBD |

## Testing

All three scripts load `MultiTaskLearnerWithState()`. **Important caveat:**
none of the three currently pass a `high_res` argument at instantiation —
they default to `high_res=False`. This is fine for testing the KD-student
checkpoint (trained without `HIGH_RES=1`).

### 1. `jerseyNumberRecognitior_Testing.py` — digit accuracy + FLOPs/MACs

- Labels expected as **`.json`** (`body.rect`, `jersey_number` keys), in an
  `images/` + `labels/` folder pair.
- Does **not** evaluate the state head — digit-only accuracy.
- Measures FLOPs/MACs via `flopth`/`thop`.

```bash
python code/jerseyNumberRecognitior_Testing.py \
  --checkpoint checkpoints/kd_student/jerseyNumberRecognitior_best_KD_student.pth \
  --test_image_path data/JerseyNumber_Validation_Dataset/
```

Args: `--checkpoint`, `--test_image_path` (default
`./datasets/JerseyNumber_Validation_Dataset` — doesn't match actual layout,
always pass explicitly), `--numberOfDigits` (default 2), `--numberLocation`,
`--plot_CAM`, `--plot_graph`, `--plot_heatmap`.

Outputs: `./results/Test/heatmap.png`, `./results/Test/digit_bar_graph.png`.

**Confirmed result** (KD-student checkpoint):
```
model FLOPs:25.141M  Params:231.512K  Macs:0.026060672
```

### 2. `jerseyNumberRecognitiorWithState_Testing.py` — + robustness analysis

- Adds `ScaleRobustnessEvaluator` and `AngleRobustnessEvaluator` — bin-based
  accuracy-vs-scale and accuracy-vs-angle plotting.

```bash
python code/jerseyNumberRecognitiorWithState_Testing.py \
  --checkpoint checkpoints/kd_student/jerseyNumberRecognitior_best_KD_student.pth \
  --test_image_path <folder>
```

### 3. `State_Testing_script_121226.py` — state accuracy

- `TARGET_W, TARGET_H = 96, 96`.
- Labels expected as **`.txt`**, format `class_id cx cy w h` (normalized,
  5 fields per line).
- `state_from_class_id()`: state0 if `class_id==-1`, state1 if ≤2-digit,
  state2 if 3+ digit (`len(str(class_id))>2`).
- Loads `.pth` only (`assert opt.checkpoint.endswith('.pth')`).

```bash
python code/State_Testing_script_121226.py \
  --checkpoint checkpoints/kd_student/jerseyNumberRecognitior_best_KD_student.pth \
  --test_image_path data/validation_for_State/
```

Args: `--checkpoint`, `--test_image_path`, `--labels_folder` (default
`"labels"`), `--output_dir` (default `./results/Test_state`),
`--first_row_only`.

Reports overall + per-state accuracy (`safe_acc()`), plus a
scale-vs-accuracy plot (`scaleAnaly_state.png`).

**Confirmed result** (KD-student checkpoint, against `validation_for_State/`):

| Metric | Accuracy |
|---|---|
| Overall | 94.37% |
| state0 (empty) | 96.50% |
| state1 (1–2 digit) | 96.70% |
| state2 (3+ digit) | 89.89% |

## Inference

Run inference for jersey number recognition using a trained checkpoint (`.pth` or `.onnx`).

### Usage

```bash
python code/inference_file.py --checkpoint CHECKPOINT [--device {cpu,cuda}] \
  --mode {image,folder,dataset} --input_path INPUT_PATH \
  [--model_module MODEL_MODULE] [--model_class MODEL_CLASS] \
  [--labels_folder LABELS_FOLDER] [--label_format {auto,txt,json}] \
  [--first_row_only] [--quiet]
```

### Arguments

| Argument | Description |
|---|---|
| `--checkpoint CHECKPOINT` | Path to model checkpoint (`.pth` or `.onnx`) |
| `--device {cpu,cuda}` | Device to run on |
| `--mode {image,folder,dataset}` | `image`: single image \| `folder`: directory of images \| `dataset`: images+labels, computes digit and state accuracy |
| `--input_path INPUT_PATH` | Path to a single image file, a folder of images, or a dataset root (with `images/` and `labels/` subfolders) |
| `--model_module MODEL_MODULE` | Python module that contains the model class (`.pth` only) |
| `--model_class MODEL_CLASS` | Model class name (`.pth` only) |
| `--labels_folder LABELS_FOLDER` | Name of the labels folder inside the dataset root (dataset mode) |
| `--label_format {auto,txt,json}` | Label files to read in dataset mode: `auto` = `.txt` first, then `.json` |
| `--first_row_only` | Dataset mode: use only the first jersey of each label file (as the training dataset does) |
| `--quiet` | Folder mode: no per-image lines, only a progress bar |

### Example

```bash
python code/inference_file.py --checkpoint weights/best_model.pth --device cuda \
  --mode dataset --input_path data/validation \
  --model_module code.subModules.backbone_ying --model_class MultiTaskLearnerWithState \
  --labels_folder number_labels --label_format auto
```

## `results/` outputs

```
results/
├── Fig/
├── Test/
│   ├── angleAnaly_d1.png, angleAnaly_d2.png
│   ├── digit_bar_graph.png
│   ├── heatmap.png
│   ├── per_class_d1.png, per_class_d2.png
│   └── scaleAnaly_d1_resized.png, scaleAnaly_d2_resized.png, scaleAnaly_state.png
└── Test_state/
    └── scaleAnaly_state.png
```
