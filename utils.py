"""Small tensor/geometry helpers shared by the inference app."""

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def move_to(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to(v, device) for v in obj]
    return obj


def time_shift(mu: float, sigma: float, t: Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_schedule(num_steps: int, image_seq_len: int, base_shift: float = 0.5,
                 max_shift: float = 1.15, shift: bool = True):
    """Shifted flow-matching sigma schedule used by the DMD student."""
    timesteps = torch.linspace(1, 0, num_steps + 1)
    if shift:
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)
    return timesteps.tolist()


def mask_to_bbox(mask):
    mask = mask == 1
    if np.all(~mask):
        return [0, 0, 0, 0]
    assert len(mask.shape) == 2
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [cmin.item(), rmin.item(), cmax.item() + 1 - cmin.item(),
            rmax.item() + 1 - rmin.item()]  # xywh


def crop_and_resize(image, visible_mask, target_size=1024, padding=0.2, min_size=512,
                    min_scale=-1, padding_value=-1):
    """Crop a square region around the visible mask and resize it for the second pass."""
    if visible_mask.sum() == 0:
        return image

    H, W = image.shape[1], image.shape[2]
    bx0, by0, w, h = mask_to_bbox(visible_mask.float().cpu().numpy())
    cx, cy = bx0 + w // 2, by0 + h // 2

    original_length = int(max(h, w) * (1 + padding))
    if original_length > max(H, W):
        original_length = max(H, W)
    if min_size > 0 and original_length < min_size:
        original_length = min_size
    if min_scale > 0 and original_length < min_scale * min(H, W):
        original_length = min_scale * min(H, W)

    bbox = [cx - original_length // 2, cx + original_length - original_length // 2,
            cy - original_length // 2, cy + original_length - original_length // 2]  # xxyy

    # Clamp the crop window into the image while keeping its size.
    if bbox[0] < 0 and bbox[1] < H:
        if -bbox[0] < H - bbox[1]:
            bbox[0], bbox[1] = 0, bbox[1] - bbox[0]
        else:
            bbox[0], bbox[1] = bbox[0] + (H - bbox[1]), H
    if bbox[0] > 0 and bbox[1] > H:
        if bbox[0] < bbox[1] - H:
            bbox[0], bbox[1] = 0, bbox[1] - bbox[0]
        else:
            bbox[0], bbox[1] = bbox[0] + (H - bbox[1]), H
    if bbox[2] < 0 and bbox[3] < W:
        if -bbox[2] < W - bbox[3]:
            bbox[2], bbox[3] = 0, bbox[3] - bbox[2]
        else:
            bbox[2], bbox[3] = bbox[2] + (W - bbox[3]), W
    if bbox[2] > 0 and bbox[3] > W:
        if bbox[2] < bbox[3] - W:
            bbox[2], bbox[3] = 0, bbox[3] - bbox[2]
        else:
            bbox[2], bbox[3] = bbox[2] + (W - bbox[3]), W

    all = image[:, (bbox[0] if bbox[0] > 0 else 0):(bbox[1] if bbox[1] < H else H),
                (bbox[2] if bbox[2] > 0 else 0):(bbox[3] if bbox[3] < W else W)]
    all = F.pad(all, (-bbox[2] if bbox[2] < 0 else 0, (bbox[3] - W) if bbox[3] > W else 0,
                      -bbox[0] if bbox[0] < 0 else 0, (bbox[1] - H) if bbox[1] > H else 0),
                'constant', padding_value)
    all = F.interpolate(all[None], size=target_size, mode='bilinear')[0]
    return all, bbox


def put_back(patch, H, W, bbox):
    original_length = bbox[1] - bbox[0]
    patch = F.interpolate(patch[None], size=original_length, mode='bilinear')[0]
    patch = patch[:, (-bbox[0] if bbox[0] < 0 else 0):
                  original_length - ((bbox[1] - H) if bbox[1] > H else 0),
                  (-bbox[2] if bbox[2] < 0 else 0):
                  original_length - ((bbox[3] - W) if bbox[3] > W else 0)]
    patch = F.pad(patch, ((bbox[2] if bbox[2] > 0 else 0), W - (bbox[3] if bbox[3] < W else W),
                          (bbox[0] if bbox[0] > 0 else 0), H - (bbox[1] if bbox[1] < H else H)),
                  'constant', 0)
    return patch
