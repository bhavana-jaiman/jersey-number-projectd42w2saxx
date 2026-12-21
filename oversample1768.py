cat > ~/workspace_21_12_2026/code/utils/small_digit_sampler.py << 'EOF'
# HCL Change: small-digit oversampling -- upweight samples whose first or
# second digit is in the confused-digit set (default 1,6,7,8), without
# touching the sticker/real3 pipeline. Enabled via SD_OVERSAMPLE=1.
import os
import numpy as np
from torch.utils.data import WeightedRandomSampler


def _digits_for_sample(dataset, idx):
    """Reads only the label file (fast, no image) and returns this sample's
    digit list, mirroring the parsing logic in jersey_dataset.py's __getitem__."""
    label_path = dataset.labels_files[idx]
    number_text, jersey_number, _, _, _, _ = dataset._read_first_row(label_path)
    if jersey_number == -1:
        return []
    if len(number_text) > dataset.max_jerseyNumberLength:
        return []
    if len(number_text) == 1:
        return [int(number_text)]
    return [int(number_text[0]), int(number_text[1])]


def build_sampler(train_dataset):
    target_digits = set(int(d) for d in os.environ.get("SD_DIGITS", "1,6,7,8").split(","))
    oversample_w = float(os.environ.get("SD_WEIGHT", "2.5"))

    # train_dataset may be a Subset (if --max_train_samples was used)
    base = train_dataset.dataset if hasattr(train_dataset, "dataset") else train_dataset
    indices = train_dataset.indices if hasattr(train_dataset, "indices") else range(len(train_dataset))

    weights = []
    for idx in indices:
        digits = _digits_for_sample(base, idx)
        w = oversample_w if any(d in target_digits for d in digits) else 1.0
        weights.append(w)

    weights = np.array(weights, dtype=np.float32)
    print(f"[SD_OVERSAMPLE] target_digits={target_digits} weight={oversample_w} "
          f"boosted_samples={(weights > 1.0).sum()}/{len(weights)}")
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
EOF
