​# Combined testing script
#   - Base: Code 1 (state logic, [digit, 10] labels, HCL change for empty images)
#   - Preprocessing: direct resize to 96x96 + ToTensor (as in the client / initial script)
#   - State scale graph: enabled (it was commented out in the initial script)
#   - Wrong-prediction analysis (images + counts): every added line ends with the tag below  # HCL Change
#   - Graph classes: identical to the initial testing script, except the model-output
#     unpacking in AngleRobustnessEvaluator (matches MultiTaskLearnerWithState)
import os
import cv2
import numpy as np
import glob
import json
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torchvision.transforms as Transforms
import torchvision.transforms.functional as TF
import torch.nn.functional as F

from subModules.backbone_model_drop import MultiTaskLearnerWithState
from collections import Counter  # HCL Change
import time  # HCL Change


class ScaleRobustnessEvaluator:
    def __init__(self, name="Digit_Scale"):
        self.name = name
        self.scales = []
        self.corrects = []

    def update(self, logits, targets, bboxes, ignore_index = -100):
        if isinstance(targets, int):
            targets = torch.tensor([targets], device=logits.device)
        if isinstance(bboxes, list):
            bboxes = torch.tensor([bboxes], device=logits.device)
        valid_mask = targets != ignore_index


        if not valid_mask:
            return

        valid_logits  = logits[valid_mask]
        valid_targets = targets[valid_mask]
        valid_bboxes = bboxes[valid_mask]

        preds = torch.argmax(valid_logits, dim=1)
        correct = (preds == valid_targets).cpu().numpy().astype(int)

        widths = valid_bboxes[:, 2]
        heights = valid_bboxes[:, 3]

        areas = torch.clamp(widths * heights, min=1.0)
        scales = torch.sqrt(areas).cpu().numpy()

        self.scales.append(scales)
        self.corrects.append(correct)

    def plot_scale_analysis(self, num_bins = 10, save_path = None, scale_range = None):
        if len(self.scales) == 0:
            print('No data collected')
            return

        scales = np.array(self.scales)
        corrects = np.array(self.corrects)

        if scale_range is None:
            min_scale = np.floor(scales.min())
            max_scale = np.floor(scales.max())
        else:
            min_scale, max_scale = scale_range      # CHANGED: fixed bin range

        bins = np.linspace(min_scale, max_scale, num_bins + 1)

        bin_centers = []
        bin_accs = []
        bin_counts = []

        x_labels = []
        for i in range(num_bins):
            mask = (scales >= bins[i]) & (scales < bins[i + 1])

            if i == num_bins - 1:
                mask = (scales >= bins[i]) & (scales <= bins[i+1])

            count = mask.sum()
            bin_counts.append(count)

            bin_centers.append((bins[i] + bins[i+1]) / 2)

            x_labels.append(f"{int(bins[i])} - {int(bins[i+1])}")

            if count > 0:
                bin_accs.append(corrects[mask].mean())
            else:
                bin_accs.append(np.nan)

        fig, ax1 = plt.subplots(figsize=(12, 6))
        fig.suptitle(f'Accuracy vs. Digit Scale (BBox Size) - {self.name}', fontsize=16, fontweight='bold')

        ax2 = ax1.twinx()
        width = (max_scale - min_scale) / num_bins * 0.8
        bars = ax2.bar(bin_centers, bin_counts, width=width, color='gray', alpha=0.3, label='Sample Count')
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax2.annotate(f'{int(height)}',
                             xy=(bar.get_x() + bar.get_width() / 2, height),
                             xytext=(0, 4),
                             textcoords="offset points",
                             ha='center', va='bottom',
                             fontsize=10, color='#666666', fontweight='bold')
        ax2.set_yscale('symlog', linthresh=1.0)
        ax2.set_ylabel('Number of Samples', color='gray', fontsize = 12)
        ax2.tick_params('y', colors='gray')
        max_count = max(bin_counts) if len(bin_counts) > 0 else 10
        ax2.set_ylim(0, max_count * 5)

        ax1.plot(bin_centers, bin_accs, marker='o', markersize=8, linewidth=3, color='#d62728', label='Accuracy')
        ax1.set_ylabel('Accuracy', color='#d62728', fontsize=14)
        ax1.tick_params('y', colors='#d62728')
        ax1.set_ylim(0.5, 1.05)
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax1.set_xticks(bin_centers)
        ax1.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=11, fontweight='500')
        ax1.set_xlabel('Digit Scale Range ( pixels, $\\sqrt{W \\times H}$ )', fontsize=14, labelpad=10)


        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower right', fontsize=12)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"[{self.name}] figure save to : {save_path}")
        else:
            plt.show()


class AngleRobustnessEvaluator:
    def __init__(self,
                 name = 'Digit1_Angle',
                 angles=[-45, -30, -15, 0, 15, 30, 45]):
        self.name = name
        self.angles = angles
        self.correct_counts = {angle: 0 for angle in angles}
        self.total_counts = {angle: 0 for angle in angles}

    def evaluate_digit1(self, model, images, labels, device, ignore_index = -100):

        if isinstance(labels, int):
            labels = torch.tensor([labels], device=device)

        valid_mask = labels != ignore_index
        if not valid_mask:
            return
        valid_labels = labels[valid_mask]

        for angle in self.angles:
            rotated_images = TF.rotate(images, angle, interpolation=TF.InterpolationMode.BILINEAR).to(device)

            with torch.no_grad():
                _, logits_d1, logits_d2, logits_state = model(rotated_images)  # CHANGED: MultiTaskLearnerWithState output order (as in Code 1)

            valid_logits = logits_d1[valid_mask]

            preds = torch.argmax(valid_logits, dim=1)
            correct = (preds == valid_labels).sum().item()

            self.correct_counts[angle] += correct
            self.total_counts[angle] += len(valid_labels)

    def evaluate_digit2(self, model, images, labels, device, ignore_index = -100):

        if isinstance(labels, int):
            labels = torch.tensor([labels], device=device)

        valid_mask = labels != ignore_index
        if not valid_mask:
            return
        valid_labels = labels[valid_mask]

        for angle in self.angles:
            rotated_images = TF.rotate(images, angle, interpolation=TF.InterpolationMode.BILINEAR).to(device)

            with torch.no_grad():
                _, logits_d1, logits_d2, logits_state = model(rotated_images)  # CHANGED: MultiTaskLearnerWithState output order (as in Code 1)

            valid_logits = logits_d2[valid_mask]

            preds = torch.argmax(valid_logits, dim=1)
            correct = (preds == valid_labels).sum().item()

            self.correct_counts[angle] += correct
            self.total_counts[angle] += len(valid_labels)

    def plot_robustness_curve(self, save_path = None):
        accuracies = []
        for angle in self.angles:
            if self.total_counts[angle] > 0:
                acc = self.correct_counts[angle] / self.total_counts[angle]
            else:
                acc = 0
            accuracies.append(acc)

        plt.figure(figsize=(10, 6))

        plt.plot(self.angles, accuracies, marker='o', markersize=8, linewidth=3, color="#1f77b4", label='Model Accuracy')

        zero_index = self.angles.index(0) if 0 in self.angles else -1
        if zero_index != -1:
            baseline_acc = accuracies[zero_index]
            plt.axhline(y=baseline_acc, color='r', linestyle='--', alpha=0.5, label=f'Baseline(0° ) Acc:{baseline_acc:.3f}')

        plt.fill_between(self.angles, accuracies, color='#1f77b4', alpha=0.1)

        plt.title(f"Accuracy vs. Rotation Angle - {self.name}", fontsize=16, fontweight='bold')
        plt.xlabel("Rotation Angle (Degrees)", fontsize=14)
        plt.ylabel("Accuracy", fontsize=14)

        plt.xticks(self.angles, fontsize=12)
        plt.yticks(fontsize=12)

        plt.ylim(0.5, 1.05)
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.legend(fontsize=12)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"Anagle robustness analysis figure save to : {save_path}")
        else:
            plt.show()


class ConfidenceEvaluator:
    def __init__(self,
                 name = 'Digit'):
        self.name = name
        self.confidences = []
        self.predicitions = []
        self.labels = []

    def update(self, logits, targets, ignore_index = -100):

        if isinstance(targets, int):
            targets = torch.tensor([targets], device=logits.device)
        valid_mask = targets != ignore_index


        if not valid_mask:
            return

        valid_logits  = logits[valid_mask]
        valid_targets = targets[valid_mask]

        probs = F.softmax(valid_logits, dim=1)
        confs, preds = torch.max(probs, dim=1)

        self.confidences.extend(confs.detach().cpu().numpy())
        self.predicitions.extend(preds.detach().cpu().numpy())
        self.labels.extend(valid_targets.detach().cpu().numpy())

    def plot_analysis(self, save_path=None):
        confs = np.array(self.confidences)
        preds = np.array(self.predicitions)
        labels = np.array(self.labels)
        corrects = (preds == labels).astype(int)

        if len(confs) == 0:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Confidence Analysis for {self.name}', fontsize=16)
        bins = np.linspace(0, 1.0, 11)
        bin_accs, bin_confs, bin_counts = [], [], []

        for i in range(len(bins) - 1):
            mask = (confs >= bins[i]) & (confs < bins[i+1])
            if mask.sum() > 0:
                bin_accs.append(corrects[mask].mean())
                bin_confs.append(confs[mask].mean())
            else:
                bin_accs.append(0)
                bin_confs.append(0)
            bin_counts.append(mask.sum())

        ax1.bar(bins[:-1], bin_accs, width=0.1, align='edge', alpha=0.7, edgecolor='black', label='Actual Accuracy')
        ax1.plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
        ax1.set_xlabel('Confidence Bin')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Reliability Diagram (Calibration)')
        ax1.set_xlim(0, 1.0)
        ax1.set_ylim(0, 1.0)
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.5)

        thresholds = np.linspace(0.1, 0.99, 50)
        acc_at_th, coverage_at_th = [], []

        for th in thresholds:
            mask = confs >= th
            coverage = mask.sum() / len(confs)
            acc = corrects[mask].mean() if mask.sum() > 0 else 0.0
            acc_at_th.append(acc)
            coverage_at_th.append(coverage)

        ax2.plot(thresholds, acc_at_th, 'b-', linewidth=2, label='Accuracy (Retained)')
        ax2.set_xlabel('Confidence Threshold')
        ax2.set_ylabel('Accuracy', color='b')
        ax2.tick_params('y', colors='b')
        ax2.set_ylim(0.5, 1.01)

        ax2_right = ax2.twinx()
        ax2_right.plot(thresholds, coverage_at_th, 'g--', linewidth=2, label='Coverage (Retained %)')
        ax2_right.set_ylabel('Coverage', color='g')
        ax2_right.tick_params('y', colors='g')
        ax2_right.set_ylim(0, 1.05)

        ax2.set_title('Accuracy & Coverage vs Threshold')
        ax2.grid(True, linestyle='--', alpha=0.5)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"[{self.name}] figure save to : {save_path}")
        else:
            plt.show()

    def plot_per_class_analysis(self, target_classes = range(11), save_path = None):
        confs = np.array(self.confidences)
        preds = np.array(self.predicitions)
        labels = np.array(self.labels)
        corrects = (preds == labels).astype(int)

        if len(confs) == 0:
            return

        thresholds = np.linspace(0.1, 0.99, 40)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Per-Class Threshold Analysis for {self.name}', fontsize=16, fontweight='bold')

        cmap = plt.get_cmap('tab10')

        for c in target_classes:
            class_mask = (labels == c)
            if class_mask.sum() == 0:
                continue

            class_confs = confs[class_mask]
            class_corrects = corrects[class_mask]
            total_class_samples = len(class_confs)

            acc_at_th, cov_at_th = [], []

            for th in thresholds:
                th_mask = class_confs > th
                retained_samples = th_mask.sum()

                coverage = retained_samples / total_class_samples

                acc = class_corrects[th_mask].mean() if retained_samples > 0 else np.nan

                acc_at_th.append(acc)
                cov_at_th.append(coverage)

            color = cmap(c%10)

            ax1.plot(thresholds, acc_at_th, label=f'Digit {c}', color=color, linewidth=2, marker='o', markersize=3)

            ax2.plot(thresholds, cov_at_th, label=f'Digit {c}', color=color, linewidth=2, linestyle='--')

        ax1.set_xlabel('Confidence Threshold', fontsize=12)
        ax1.set_ylabel('Accuracy (Retained)', fontsize=12)
        ax1.set_title('Accuracy vs Threshold (Per Class)', fontsize=14)
        ax1.set_xlim(0.1, 1.0)
        ax1.set_ylim(0.5, 1.01)
        ax1.grid(True, linestyle='--', alpha=0.5)

        ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)

        ax2.set_xlabel('Confidence Threshold', fontsize=12)
        ax2.set_ylabel('Coverage (Retention %)', fontsize=12)
        ax2.set_title('Coverage vs Threshold (Per Class)', fontsize=14)
        ax2.set_xlim(0.1, 1.0)
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, linestyle='--', alpha=0.5)
        ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)

        plt.tight_layout(rect=[0, 0, 0.9, 1])

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[{self.name}] per-class analysis figure is saved in: {save_path}")
        else:
            plt.show()


def safe_acc(correct, total):
    return 100 * (correct / total) if total > 0 else float('nan')


def save_wrong_prediction(img_path, person_tag, crop_bgr, state_a, state_p, d1_a, d1_p, d2_a, d2_p, out_dir,  # HCL Change
                          full_bgr=None, body_rect=None, digit_rects=None, digits=None):  # HCL Change
    FONT = cv2.FONT_HERSHEY_SIMPLEX  # HCL Change
    GREEN, RED, YELLOW = (0, 160, 0), (0, 0, 255), (0, 200, 255)  # HCL Change

    def _label(img, text, org, color):  # HCL Change
        cv2.putText(img, text, org, FONT, 0.45, (255, 255, 255), 3, cv2.LINE_AA)  # HCL Change
        cv2.putText(img, text, org, FONT, 0.45, color, 1, cv2.LINE_AA)  # HCL Change

    tag = ''  # HCL Change
    rows = []  # HCL Change
    rows.append((f'STATE  actual={state_a}  pred={state_p}', state_a != state_p))  # HCL Change
    if state_a != state_p:  # HCL Change
        tag += f'_S{state_a}to{state_p}'  # HCL Change
    if d2_a is not None:  # HCL Change
        if d1_a is None:  # HCL Change
            rows.append(('DIGIT1 actual=- (masked)', False))  # HCL Change
        else:  # HCL Change
            rows.append((f'DIGIT1 actual={d1_a}  pred={d1_p}', d1_a != d1_p))  # HCL Change
            if d1_a != d1_p:  # HCL Change
                tag += f'_D1_{d1_a}to{d1_p}'  # HCL Change
        rows.append((f'DIGIT2 actual={d2_a}  pred={d2_p}', d2_a != d2_p))  # HCL Change
        if d2_a != d2_p:  # HCL Change
            tag += f'_D2_{d2_a}to{d2_p}'  # HCL Change

    size = 320  # HCL Change
    crop_panel = cv2.resize(crop_bgr, (size, size))  # HCL Change
    full_panel = None  # HCL Change
    if full_bgr is not None and body_rect is not None:  # HCL Change
        bx, by, bw, bh = [int(v) for v in body_rect]  # HCL Change
        boxes = []  # HCL Change
        n = len(digit_rects) if digit_rects else 0  # HCL Change
        for k in range(n):  # HCL Change
            x, y, w, h = [float(v) for v in digit_rects[k]]  # HCL Change
            inside_abs = x >= bx - 2 and y >= by - 2 and x + w <= bx + bw + 2 and y + h <= by + bh + 2  # HCL Change
            ax, ay = (x, y) if inside_abs else (x + bx, y + by)  # HCL Change
            if n <= 2 and d2_a is not None:  # HCL Change
                # [digit, 10]: the first box is digit 1 (a single digit is digit 1), the second box is digit 2
                slot = 1 if k == 0 else 2  # HCL Change
                a, p = (d1_a, d1_p) if slot == 1 else (d2_a, d2_p)  # HCL Change
                text = f'D{slot}:{a}>{p}'  # HCL Change
                color = GREEN if a == p else RED  # HCL Change
            else:  # HCL Change
                text = f'{digits[k]}' if digits else ''  # HCL Change
                color = YELLOW  # HCL Change
            boxes.append((ax, ay, w, h, text, color))  # HCL Change

        s_f = size / full_bgr.shape[0]  # HCL Change
        full_panel = cv2.resize(full_bgr, (max(1, int(full_bgr.shape[1] * s_f)), size))  # HCL Change
        body_color = GREEN if state_a == state_p else RED  # HCL Change
        cv2.rectangle(full_panel, (int(bx * s_f), int(by * s_f)), (int((bx + bw) * s_f), int((by + bh) * s_f)), body_color, 2)  # HCL Change
        _label(full_panel, f'state {state_a}>{state_p}', (int(bx * s_f), max(14, int(by * s_f) - 4)), body_color)  # HCL Change
        for (ax, ay, w, h, text, color) in boxes:  # HCL Change
            cv2.rectangle(full_panel, (int(ax * s_f), int(ay * s_f)), (int((ax + w) * s_f), int((ay + h) * s_f)), color, 1)  # HCL Change

        sx, sy = size / bw, size / bh  # HCL Change
        for (ax, ay, w, h, text, color) in boxes:  # HCL Change
            p1 = (int((ax - bx) * sx), int((ay - by) * sy))  # HCL Change
            p2 = (int((ax - bx + w) * sx), int((ay - by + h) * sy))  # HCL Change
            cv2.rectangle(crop_panel, p1, p2, color, 2)  # HCL Change
            if text:  # HCL Change
                _label(crop_panel, text, (p1[0], max(14, p1[1] - 4)), color)  # HCL Change

    panels = [crop_panel] if full_panel is None else [full_panel, np.full((size, 8, 3), 255, dtype=np.uint8), crop_panel]  # HCL Change
    top = np.hstack(panels)  # HCL Change
    banner_h = 26 * len(rows) + 30  # HCL Change
    canvas = np.full((size + banner_h, top.shape[1], 3), 255, dtype=np.uint8)  # HCL Change
    canvas[:size] = top  # HCL Change
    for k, (text, is_wrong) in enumerate(rows):  # HCL Change
        color = (0, 0, 255) if is_wrong else (0, 0, 0)  # HCL Change
        cv2.putText(canvas, text, (6, size + 22 + 26 * k), FONT, 0.5, color, 1, cv2.LINE_AA)  # HCL Change
    cv2.putText(canvas, 'boxes = ground truth (model outputs no boxes)', (6, size + banner_h - 8), FONT, 0.4, (120, 120, 120), 1, cv2.LINE_AA)  # HCL Change
    base = os.path.splitext(os.path.basename(img_path))[0]  # HCL Change
    cv2.imwrite(os.path.join(out_dir, f'{base}_{person_tag}{tag}.jpg'), canvas)  # HCL Change


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, help="path to checkpoint")
    parser.add_argument("--test_image_path", type=str, help="path to test image")
    parser.add_argument("--numberOfDigits", type=int, default=2, help="max digits to pad to")

    opt = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTaskLearnerWithState().to(device)

    assert os.path.exists(opt.checkpoint)
    if opt.checkpoint.endswith('.pth'):
        print('---')
        print('Testing pytorch model')
        print('---\n')

        pretrained_dict = torch.load(opt.checkpoint)
        if 'state_dict' in pretrained_dict:
            pretrained_dict = pretrained_dict['state_dict']
        model.load_state_dict(pretrained_dict, strict=False)
        model.cuda()

    assert os.path.exists(opt.test_image_path), 'the file is not exited'
    image_path = glob.glob(opt.test_image_path + '/images' + '/*.jpg')

    model.eval()

    jerseyNumber_correct = 0
    state_correct = 0
    total_body = 0
    count_0digit_bodies = 0
    count_2digit_bodies = 0
    cont_3digit_bodies = 0
    state_correct_0digit = 0
    state_correct_less3digit = 0
    state_correct_3digit = 0

    evaluator_d1 = ConfidenceEvaluator(name="Digit_1")
    evaluator_d2 = ConfidenceEvaluator(name="Digit_2")

    anlge_evaluator_d1 = AngleRobustnessEvaluator(name='Digit_1')
    anlge_evaluator_d2 = AngleRobustnessEvaluator(name='Digit_2')

    scale_evalutaor_d1 = ScaleRobustnessEvaluator(name='Digit_1')
    scale_evalutaor_d2 = ScaleRobustnessEvaluator(name='Digit_2')
    scale_evalutaor_state = ScaleRobustnessEvaluator(name='State')

    TARGET_W, TARGET_H = 96, 96

    wrong_dir = os.path.join('results/Test/wrong_predictions', time.strftime('%Y%m%d_%H%M%S'))  # HCL Change
    os.makedirs(wrong_dir, exist_ok=True)  # HCL Change
    state_confusion = Counter()  # HCL Change
    digit_confusion_d1 = Counter()  # HCL Change
    digit_confusion_d2 = Counter()  # HCL Change
    d1_total, d1_wrong, d2_total, d2_wrong = 0, 0, 0, 0  # HCL Change

    with torch.no_grad():
        for img in tqdm(image_path, desc=f"Testing..."):
            assert os.path.exists(img)
            label_info = img.replace('images', 'labels').replace('.jpg', '.json')

            with open(label_info, 'r', encoding='utf8') as f:
                data = json.load(f)

            body_cnt = len(data["data"]["jersey"])
            total_body += body_cnt

            org_img = cv2.imread(img)
            org_img_bgr = org_img.copy()  # HCL Change
            org_img = cv2.cvtColor(org_img, cv2.COLOR_BGR2RGB)

            # HCL Change
            if body_cnt == 0:
                total_body += 1
                state = 0
                jersey_number = [-100, -100]

                # CHANGED: direct resize to 96x96 (no 114 resize + center crop)
                body_img = cv2.resize(org_img, (TARGET_W, TARGET_H))

                if opt.checkpoint.endswith(".pth"):
                    # CHANGED: ToTensor does /255 and HWC -> CHW
                    body_img = Transforms.ToTensor()(body_img).unsqueeze(0).cuda()
                    _, logits_d1, logits_d2, logits_state = model(body_img)

                    _, predicted_state = torch.max(logits_state, 1)
                    pred_state_val = predicted_state.item()

                    state_correct += int(pred_state_val == state)
                    state_correct_0digit += int(pred_state_val == state)
                    count_0digit_bodies += 1
                    state_confusion[(state, pred_state_val)] += 1  # HCL Change
                    if pred_state_val != state:  # HCL Change
                        save_wrong_prediction(img, 'nobody', org_img_bgr,  # HCL Change
                                              state, pred_state_val, None, None, None, None, wrong_dir)  # HCL Change
                continue

            for i in data["data"]["jersey"]:
                person_idx = data["data"]["jersey"].index(i)  # HCL Change
                body_rect = i["body"]["rect"]
                all_jersey_numbers = i["jersey_number"]

                jersey_number = []
                digit_bboxes = []
                for j in range(len(all_jersey_numbers)):
                    digit = i['numbers'][j]['digits']
                    digit_bbox = i['numbers'][j]['rect']
                    jersey_number.append(digit)
                    digit_bboxes.append(digit_bbox)

                real_digits = list(jersey_number)  # HCL Change
                real_digit_rects = list(digit_bboxes)  # HCL Change

                if len(jersey_number) == 0:
                    count_0digit_bodies += 1
                    state = 0
                elif len(jersey_number) <= 2:
                    count_2digit_bodies += 1
                    state = 1
                else:
                    cont_3digit_bodies += 1
                    state = 2

                # match training's convention: a single-digit number is [digit, 10]
                # digit_1 holds the digit, digit_2 = 10 (blank, no second digit)
                if len(jersey_number) == 1:
                    jersey_number = [jersey_number[0], 10]
                    if len(digit_bboxes) < opt.numberOfDigits:
                        # the real digit box stays in slot 0 (digit_1); the dummy box is slot 1 (blank)
                        digit_bboxes.append([0, 0, 0, 0])

                minx = int(body_rect[0])
                miny = int(body_rect[1])
                maxx = int(body_rect[0] + body_rect[2])
                maxy = int(body_rect[1] + body_rect[3])

                body_img = org_img[miny:maxy, minx:maxx]

                # CHANGED: direct resize to 96x96 (no /255 + 114 resize + center crop here)
                body_img = cv2.resize(body_img, (TARGET_W, TARGET_H))

                ratio_w_metric = TARGET_W / body_rect[2]
                ratio_h_metric = TARGET_H / body_rect[3]

                # reshape(-1, 4): a jersey with no digit boxes gives an empty array instead of an IndexError
                digit_bboxes_metric = np.array(digit_bboxes.copy(), dtype=np.float32).reshape(-1, 4)
                digit_bboxes_metric[:, 2] *= ratio_w_metric
                digit_bboxes_metric[:, 3] *= ratio_h_metric
                digit_bboxes_metric[:, 0] *= ratio_w_metric
                digit_bboxes_metric[:, 1] *= ratio_h_metric

                if opt.checkpoint.endswith('.pth'):
                    # CHANGED: ToTensor does /255 and HWC -> CHW
                    body_img = Transforms.ToTensor()(body_img).unsqueeze(0).cuda()
                    _, logits_d1, logits_d2, logits_state = model(body_img)

                    _, predicted_state = torch.max(logits_state, 1)
                    pred_state_val = predicted_state.item()

                    state_correct += int(pred_state_val == state)
                    if state == 0:
                        state_correct_0digit += int(pred_state_val == state)
                    elif state == 1:
                        state_correct_less3digit += int(pred_state_val == state)
                    else:
                        state_correct_3digit += int(pred_state_val == state)

                    state_confusion[(state, pred_state_val)] += 1  # HCL Change
                    wrong_state = pred_state_val != state  # HCL Change
                    wrong_digit = False  # HCL Change
                    d1_a, d1_p, d2_a, d2_p = None, None, None, None  # HCL Change

                    # CHANGED: state scale graph enabled (was commented out in the initial script).
                    # Runs for every person (state 0, 1, 2); body_rect is in original-image pixels.
                    scale_evalutaor_state.update(logits_state, state,
                                                 [float(v) for v in body_rect],
                                                 ignore_index=-100)

                    if state == 1:
                        _, pred_d1 = torch.max(logits_d1, 1)
                        _, pred_d2 = torch.max(logits_d2, 1)

                        evaluator_d1.update(logits_d1, jersey_number[0], ignore_index=-100)
                        evaluator_d2.update(logits_d2, jersey_number[1], ignore_index=-100)

                        anlge_evaluator_d1.evaluate_digit1(model, body_img, jersey_number[0], device)
                        anlge_evaluator_d2.evaluate_digit2(model, body_img, jersey_number[1], device)

                        scale_evalutaor_d1.update(logits_d1, jersey_number[0], digit_bboxes_metric.tolist()[0])
                        scale_evalutaor_d2.update(logits_d2, jersey_number[1], digit_bboxes_metric.tolist()[1])

                        if jersey_number[0] == -100:
                            correct = pred_d2.eq(jersey_number[1])
                        else:
                            correct = pred_d1.eq(jersey_number[0]).logical_and(pred_d2.eq(jersey_number[1]))
                        jerseyNumber_correct += correct.item()

                        d1_a = None if jersey_number[0] == -100 else jersey_number[0]  # HCL Change
                        d2_a = jersey_number[1]  # HCL Change
                        d1_p = pred_d1.item()  # HCL Change
                        d2_p = pred_d2.item()  # HCL Change
                        if d1_a is not None:  # HCL Change
                            d1_total += 1  # HCL Change
                            if d1_p != d1_a:  # HCL Change
                                d1_wrong += 1  # HCL Change
                                digit_confusion_d1[(d1_a, d1_p)] += 1  # HCL Change
                        d2_total += 1  # HCL Change
                        if d2_p != d2_a:  # HCL Change
                            d2_wrong += 1  # HCL Change
                            digit_confusion_d2[(d2_a, d2_p)] += 1  # HCL Change
                        wrong_digit = (d1_a is not None and d1_p != d1_a) or (d2_p != d2_a)  # HCL Change

                    if wrong_state or wrong_digit:  # HCL Change
                        save_wrong_prediction(img, f'p{person_idx}', org_img_bgr[miny:maxy, minx:maxx],  # HCL Change
                                              state, pred_state_val, d1_a, d1_p, d2_a, d2_p, wrong_dir,  # HCL Change
                                              full_bgr=org_img_bgr, body_rect=body_rect,  # HCL Change
                                              digit_rects=real_digit_rects, digits=real_digits)  # HCL Change

    print("----")
    print("the accuracy of the 2 digit is %.2f" % safe_acc(jerseyNumber_correct, count_2digit_bodies))
    print(f'the accuracy of the state (overall) is {safe_acc(state_correct, total_body):.2f}')
    print(f'the accuracy of the state0 (empty jersey) is {safe_acc(state_correct_0digit, count_0digit_bodies):.2f}')
    print(f'the accuracy of the state1 (1-2 digit) is {safe_acc(state_correct_less3digit, count_2digit_bodies):.2f}')
    print(f'the accuracy of the state2 (3+ digit) is {safe_acc(state_correct_3digit, cont_3digit_bodies):.2f}')

    print("---- wrong prediction summary ----")  # HCL Change
    total_state_samples = sum(state_confusion.values())  # HCL Change
    total_state_wrong = total_state_samples - sum(state_confusion[(s_, s_)] for s_ in range(3))  # HCL Change
    print(f'state wrong (overall): {total_state_wrong} / {total_state_samples}')  # HCL Change
    for a_ in range(3):  # HCL Change
        total_a = sum(state_confusion[(a_, p_)] for p_ in range(3))  # HCL Change
        print(f'  actual state {a_}: {total_a - state_confusion[(a_, a_)]} wrong / {total_a}')  # HCL Change
    print('state confusion (rows = actual, cols = predicted):')  # HCL Change
    print('              pred0  pred1  pred2')  # HCL Change
    for a_ in range(3):  # HCL Change
        print(f'  actual {a_}  ' + '  '.join(f'{state_confusion[(a_, p_)]:5d}' for p_ in range(3)))  # HCL Change
    print(f'digit1 wrong: {d1_wrong} / {d1_total}')  # HCL Change
    print(f'digit2 wrong: {d2_wrong} / {d2_total}')  # HCL Change
    print(f'full number wrong (state-1 samples): {count_2digit_bodies - jerseyNumber_correct} / {count_2digit_bodies}')  # HCL Change
    print('most confused digit1 ((actual, predicted), count):', digit_confusion_d1.most_common(10))  # HCL Change
    print('most confused digit2 ((actual, predicted), count):', digit_confusion_d2.most_common(10))  # HCL Change
    print(f'wrong-prediction images saved in: {wrong_dir} ({len(os.listdir(wrong_dir))} files)')  # HCL Change

    os.makedirs('results/Test', exist_ok=True)
    evaluator_d1.plot_per_class_analysis(save_path="./results/Test/per_class_d1.png")
    evaluator_d2.plot_per_class_analysis(save_path="./results/Test/per_class_d2.png")

    anlge_evaluator_d1.plot_robustness_curve(save_path="./results/Test/angleAnaly_d1.png")
    anlge_evaluator_d2.plot_robustness_curve(save_path="./results/Test/angleAnaly_d2.png")

    for ev, rng_ in ((scale_evalutaor_d1, (5, 50)), (scale_evalutaor_d2, (7, 52))):  # HCL Change
        if len(ev.scales) > 0:  # HCL Change
            sc_ = np.concatenate(ev.scales)  # HCL Change
            n_out_ = int(((sc_ < rng_[0]) | (sc_ > rng_[1])).sum())  # HCL Change
            print(f'[{ev.name}] scale range {rng_}: {n_out_} of {len(sc_)} samples are outside the range and are not shown in the graph')  # HCL Change
    scale_evalutaor_d1.plot_scale_analysis(num_bins=10, scale_range=(5, 50),
                                           save_path='./results/Test/scaleAnaly_d1_resized.png')
    scale_evalutaor_d2.plot_scale_analysis(num_bins=10, scale_range=(7, 52),
                                           save_path='./results/Test/scaleAnaly_d2_resized.png')

    # CHANGED: state scale graph enabled (was commented out in the initial script)
    scale_evalutaor_state.plot_scale_analysis(num_bins=10, save_path='./results/Test/scaleAnaly_state.png')
