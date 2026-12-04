"""Deterministic multi-view Test-Time Augmentation (TTA) helpers operating on tensors."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

TTA_MODES: Tuple[str, ...] = ("none", "flip", "multiscale", "fivecrop", "tencrop")

_VIEW_COUNTS = {
    "none": 1,
    "flip": 2,
    "multiscale": 4,
    "fivecrop": 5,
    "tencrop": 10,
}


def tta_num_views(mode: str = "fivecrop") -> int:
    """Return the number of views generated for ``mode``."""
    if mode not in _VIEW_COUNTS:
        raise ValueError(f"Unknown TTA mode {mode!r}; expected one of {TTA_MODES}")
    return _VIEW_COUNTS[mode]


def _crop_and_resize(x: torch.Tensor, top: int, left: int, ch: int, cw: int) -> torch.Tensor:
    h, w = int(x.shape[-2]), int(x.shape[-1])
    patch = x[:, :, top : top + ch, left : left + cw]
    if ch == h and cw == w:
        return patch
    return F.interpolate(patch, size=(h, w), mode="bicubic", align_corners=False)


def make_tta_views(x: torch.Tensor, mode: str = "fivecrop") -> List[torch.Tensor]:
    """Generate deterministic ``(B, C, H, W)`` TTA views from normalized image tensor ``x``.

    Modes:
      - ``"none"``       : original view (1 view)
      - ``"flip"``       : original + horizontal flip (2 views)
      - ``"multiscale"`` : original, flip, center-0.85x crop, flipped center-0.85x crop (4 views)
      - ``"fivecrop"``   : original + 4 corner 0.875x crops resized back to ``(H, W)`` (5 views)
      - ``"tencrop"``    : ``fivecrop`` + horizontal flips of all 5 views (10 views)
    """
    if mode not in _VIEW_COUNTS:
        raise ValueError(f"Unknown TTA mode {mode!r}; expected one of {TTA_MODES}")
    if mode == "none":
        return [x]
    if mode == "flip":
        return [x, torch.flip(x, dims=[-1])]

    h, w = int(x.shape[-2]), int(x.shape[-1])
    if mode == "multiscale":
        ch = max(1, min(h, int(round(0.85 * h))))
        cw = max(1, min(w, int(round(0.85 * w))))
        top = (h - ch) // 2
        left = (w - cw) // 2
        zc = _crop_and_resize(x, top, left, ch, cw)
        return [x, torch.flip(x, dims=[-1]), zc, torch.flip(zc, dims=[-1])]

    ch = max(1, min(h, int(round(0.875 * h))))
    cw = max(1, min(w, int(round(0.875 * w))))
    tl = _crop_and_resize(x, 0, 0, ch, cw)
    tr = _crop_and_resize(x, 0, w - cw, ch, cw)
    bl = _crop_and_resize(x, h - ch, 0, ch, cw)
    br = _crop_and_resize(x, h - ch, w - cw, ch, cw)
    five = [x, tl, tr, bl, br]
    if mode == "fivecrop":
        return five
    return five + [torch.flip(v, dims=[-1]) for v in five]
