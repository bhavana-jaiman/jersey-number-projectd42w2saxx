"""Extra training-only augmentations (HCL)."""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF


class RandomMotionBlur:
    """Motion blur on a PIL image: a line-shaped kernel of random length and angle.
    kernel_sizes: odd kernel lengths to choose from (bigger = stronger blur)."""

    def __init__(self, kernel_sizes=(3, 5, 7), angle=(0.0, 180.0)):
        self.kernel_sizes = tuple(kernel_sizes)
        self.angle = tuple(angle)

    @staticmethod
    def make_kernel(k, angle_deg):
        kern = np.zeros((k, k), dtype=np.float32)
        c = (k - 1) / 2.0
        a = math.radians(angle_deg)
        dx, dy = math.cos(a), math.sin(a)
        for t in np.linspace(-c, c, num=4 * k):
            kern[int(round(c - t * dy)), int(round(c + t * dx))] = 1.0
        return kern / kern.sum()

    def __call__(self, img):
        k = random.choice(self.kernel_sizes)
        kern = torch.from_numpy(self.make_kernel(k, random.uniform(*self.angle)))
        x = TF.to_tensor(img)                       # (C, H, W) in [0, 1]
        c = x.shape[0]
        w = kern.view(1, 1, k, k).repeat(c, 1, 1, 1)
        p = k // 2
        out = F.conv2d(F.pad(x.unsqueeze(0), (p, p, p, p), mode="reflect"), w, groups=c)
        return TF.to_pil_image(out.squeeze(0).clamp(0, 1))

    def __repr__(self):
        return f"RandomMotionBlur(kernel_sizes={self.kernel_sizes}, angle={self.angle})"
