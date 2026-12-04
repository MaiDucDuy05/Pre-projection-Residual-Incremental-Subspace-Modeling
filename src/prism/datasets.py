"""CIL dataset loaders, deterministic splits, in-RAM caching, and Task-0 builder."""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from torchvision.datasets import CIFAR100, ImageFolder

from .prompts import extract_clip_text_features, get_clean_class_names, get_clip_prompt_templates

LAMDA_ARCHIVES: Dict[str, str] = {
    "cars": "1D8ReAuOPenWi6SMNUrOZhbm6ViyhDHbL",
    "food": "1rupzXpwrbxki4l-RVmsRawhz1Cm0lDY5",
    "cub": "1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb",
    "imagenet_r": "1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR",
    "imagenet_a": "19l52ua_vvTtttgVRziCZJjal0TPE9f2p",
    "aircraft": "1xI5r1fU0d6Nff51HuOo5w-e4sGEP46Z2",
}

DEFAULT_INCREMENTS: Dict[str, int] = {
    "cifar100": 10,
    "cars_lamda": 10,
    "aircraft_lamda": 10,
    "food101_lamda": 10,
    "imagenet_r": 20,
    "imagenet_a": 20,
    "cub200_lamda": 20,
}


def make_random_class_order(num_classes: int, seed: int) -> List[int]:
    """Standard CIL class order (PyCIL / PILOT / RanPAC): ``RandomState(seed).permutation(K)``."""
    return np.random.RandomState(int(seed)).permutation(int(num_classes)).tolist()


@dataclass
class CILSplits:
    task_indices: List[List[int]]
    task_classes: List[List[int]]
    num_tasks: int
    num_classes: int


def make_cil_splits(
    labels: Sequence[int],
    num_classes: int,
    class_order: Sequence[int],
    initial_increment: int,
    increment: int,
    allow_partial_last: bool = True,
) -> CILSplits:
    """Partition sample indices into incremental B0 Inc-k tasks."""
    boundaries = [0, int(initial_increment)]
    while boundaries[-1] < num_classes:
        nxt = boundaries[-1] + int(increment)
        boundaries.append(min(nxt, num_classes) if allow_partial_last else nxt)
    if boundaries[-1] != num_classes:
        raise ValueError(f"Split does not tile evenly: K={num_classes}, init={initial_increment}, inc={increment}")
    task_classes = [list(class_order[b:e]) for b, e in zip(boundaries[:-1], boundaries[1:])]
    cls_to_task = torch.full((num_classes,), -1, dtype=torch.long)
    for t, cls_list in enumerate(task_classes):
        for c in cls_list:
            cls_to_task[int(c)] = t
    lab_t = torch.as_tensor(labels, dtype=torch.long)
    sample_t = cls_to_task[lab_t]
    task_indices = [torch.where(sample_t == t)[0].tolist() for t in range(len(task_classes))]
    return CILSplits(task_indices=task_indices, task_classes=task_classes, num_tasks=len(task_classes), num_classes=num_classes)


def _find_split_root(root: str, nested: Sequence[str] = ("", "CUB_200_2011", "car_data/car_data", "car_data")) -> str:
    cands = [root]
    if str(root).startswith("/kaggle/input/"):
        cands.extend(sorted(glob.glob("/kaggle/input/datasets/*/" + str(root)[len("/kaggle/input/") :])))
    for base in cands:
        if not Path(base).is_dir():
            continue
        for sub in nested:
            cand = Path(base) / sub if sub else Path(base)
            if (cand / "train").is_dir() and (cand / "test").is_dir():
                return str(cand)
        for dirpath, dirnames, _ in os.walk(base):
            if len(Path(dirpath).relative_to(base).parts) > 3:
                dirnames[:] = []
                continue
            if "train" in dirnames and "test" in dirnames:
                return str(Path(dirpath))
    raise FileNotFoundError(f"Could not find train/ and test/ directories under {root!r}")


def load_cifar100(root: str, transform: Optional[Callable] = None, download: bool = True) -> Tuple[Any, Any]:
    return (
        CIFAR100(root=root, train=True, transform=transform, download=download),
        CIFAR100(root=root, train=False, transform=transform, download=download),
    )


def load_imagefolder_pair(root: str, transform: Optional[Callable] = None) -> Tuple[Any, Any]:
    split_root = _find_split_root(root)
    return (
        ImageFolder(str(Path(split_root) / "train"), transform=transform),
        ImageFolder(str(Path(split_root) / "test"), transform=transform),
    )


DATASET_LOADERS: Dict[str, Callable[..., Tuple[Any, Any]]] = {
    "cifar100": load_cifar100,
    "imagenet_r": load_imagefolder_pair,
    "imagenet_a": load_imagefolder_pair,
    "cars_lamda": load_imagefolder_pair,
    "cub200_lamda": load_imagefolder_pair,
    "food101_lamda": load_imagefolder_pair,
    "aircraft_lamda": load_imagefolder_pair,
}


def ensure_lamda_archive(archive_name: str, work_root: str) -> str:
    """Download and extract a public LAMDA-CL benchmark archive if ``train/``+``test/`` is absent."""
    if archive_name not in LAMDA_ARCHIVES:
        raise ValueError(f"Unknown LAMDA archive {archive_name!r}; choose from {sorted(LAMDA_ARCHIVES)}")
    work = Path(work_root) / archive_name
    extracted = work / "x"
    if extracted.is_dir():
        try:
            return _find_split_root(str(extracted))
        except FileNotFoundError:
            pass
    try:
        import gdown
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown
    dl_dir = work / "dl"
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dl_dir / f"{archive_name}.download"
    got = gdown.download(id=LAMDA_ARCHIVES[archive_name], output=str(archive_path), quiet=False)
    if not got or not Path(got).is_file():
        raise RuntimeError(f"Failed to download LAMDA archive {archive_name!r}")
    extracted.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extracted)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as tf:
            tf.extractall(extracted)
    else:
        raise RuntimeError(f"Unsupported archive format for {archive_path}")
    archive_path.unlink(missing_ok=True)
    return _find_split_root(str(extracted))


def split_stratified_val(labels: np.ndarray, num_classes: int, frac: float = 0.15, seed: int = 1993) -> Tuple[List[int], List[int]]:
    """Stratified train/val index split per class."""
    rng = np.random.RandomState(int(seed))
    fit_idx: List[int] = []
    val_idx: List[int] = []
    for c in range(int(num_classes)):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        k = max(1, int(round(frac * len(idx))))
        val_idx.extend(idx[:k].tolist())
        fit_idx.extend(idx[k:].tolist())
    return sorted(fit_idx), sorted(val_idx)


class _RAMAugDataset(Dataset):
    """In-RAM pre-resized uint8 tensor dataset with fast microsecond train augmentations."""

    def __init__(self, tensors_u8: torch.Tensor, labels: torch.Tensor, norm: T.Normalize, train_aug: bool = True) -> None:
        self.tensors_u8 = tensors_u8
        self.labels = labels.long()
        self.norm = norm
        self.train_aug = train_aug
        self.crop = T.RandomCrop(224, padding=4) if train_aug else None
        self.flip = T.RandomHorizontalFlip() if train_aug else None

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        img = self.tensors_u8[idx]
        if self.train_aug and self.crop is not None and self.flip is not None:
            img = self.flip(self.crop(img))
        x = self.norm(img.float().div_(255.0))
        return x, int(self.labels[idx])


def _preload_to_ram_u8(dataset, batch_size: int = 128, num_workers: int = 2) -> Tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y if torch.is_tensor(y) else torch.as_tensor(y, dtype=torch.long))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0).long()


def build_cil_datasets(
    dataset_name: str,
    root: str,
    *,
    split: str = "test",
    seed: int = 1993,
    initial_increment: int = 10,
    val_frac: float = 0.15,
    prompt_preset: str = "clip_auto",
    preprocess=None,
    text_model=None,
    tokenizer=None,
    batch_size: int = 128,
    num_workers: int = 2,
):
    """Build fit/eval/Task-0 datasets, text prototypes, class order, and DataLoader worker count."""
    from .backbones import load_openai_clip

    owned_oa = preprocess is None or text_model is None
    if owned_oa:
        oa_model, oa_preprocess = load_openai_clip("ViT-B/16", device="cpu")
        if preprocess is None:
            preprocess = oa_preprocess
        if text_model is None:
            text_model = oa_model

    norm = [t for t in preprocess.transforms if isinstance(t, T.Normalize)][0]
    u8_tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.PILToTensor()])
    aug_tf = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomCrop(224, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        norm,
    ])
    train_u8, test_u8 = DATASET_LOADERS[dataset_name](root, transform=u8_tf)
    class_names = get_clean_class_names(dataset_name, train_u8.classes)
    templates = get_clip_prompt_templates(dataset_name, preset=prompt_preset)
    text_feats = extract_clip_text_features(
        class_names, text_model, templates=templates, device="cpu", tokenizer=tokenizer
    )
    if owned_oa:
        del oa_model

    num_classes = len(class_names)
    order = make_random_class_order(num_classes, seed)
    t0_classes = order[: int(initial_increment)]
    t0_set = set(t0_classes)

    if len(train_u8) + len(test_u8) <= 35000:
        tr_x, tr_y = _preload_to_ram_u8(train_u8, batch_size=batch_size, num_workers=num_workers)
        if split == "val":
            fit_idx, val_idx = split_stratified_val(tr_y.numpy(), num_classes, val_frac, seed)
            fit_x, fit_y, ev_x, ev_y = tr_x[fit_idx], tr_y[fit_idx], tr_x[val_idx], tr_y[val_idx]
        else:
            fit_x, fit_y = tr_x, tr_y
            ev_x, ev_y = _preload_to_ram_u8(test_u8, batch_size=batch_size, num_workers=num_workers)
        fit_ds = _RAMAugDataset(fit_x, fit_y, norm=norm, train_aug=False)
        ev_ds = _RAMAugDataset(ev_x, ev_y, norm=norm, train_aug=False)
        mask = torch.tensor([int(v) in t0_set for v in fit_y.tolist()], dtype=torch.bool)
        t0_ds_noaug = _RAMAugDataset(fit_x[mask], fit_y[mask], norm=norm, train_aug=False)
        t0_ds_aug = _RAMAugDataset(fit_x[mask], fit_y[mask], norm=norm, train_aug=True)
        workers = 0
    else:
        train_raw, test_raw = DATASET_LOADERS[dataset_name](root, transform=preprocess)
        train_aug, _ = DATASET_LOADERS[dataset_name](root, transform=aug_tf)
        targets = np.asarray(train_raw.targets)
        if split == "val":
            fit_idx, val_idx = split_stratified_val(targets, num_classes, val_frac, seed)
            fit_ds, ev_ds = Subset(train_raw, fit_idx), Subset(train_raw, val_idx)
        else:
            fit_idx = list(range(len(targets)))
            fit_ds, ev_ds = train_raw, test_raw
        t0_idx = [i for i in fit_idx if int(targets[i]) in t0_set]
        t0_ds_noaug = Subset(train_raw, t0_idx)
        t0_ds_aug = Subset(train_aug, t0_idx)
        workers = num_workers
    return fit_ds, ev_ds, t0_ds_noaug, t0_ds_aug, text_feats, order, t0_classes, workers
