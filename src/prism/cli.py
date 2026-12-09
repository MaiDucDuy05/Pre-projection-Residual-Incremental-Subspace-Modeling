"""Command-line interface for running PRISM EFCIL benchmarks."""

from __future__ import annotations

import argparse

from .classifier import CCA_EPS_MODES, TEXT_GATE_MODES
from .datasets import DATASET_LOADERS, LAMDA_ARCHIVES
from .evaluate import format_markdown_report, run_cil_experiment
from .prompts import PROMPT_PRESETS
from .tta import TTA_MODES


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="prism",
        description="PRISM: Pre-projection Residual Incremental Subspace Modeling",
    )
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_LOADERS))
    ap.add_argument("--root", required=True, help="Dataset root or LAMDA archive cache directory")
    ap.add_argument("--archive", default=None, choices=sorted(LAMDA_ARCHIVES), help="Auto-download LAMDA archive name")
    ap.add_argument("--backend", default="openai", choices=("openai", "open_clip_hf"))
    ap.add_argument("--openclip-pretrained", default="laion400m_e32")
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--seed", type=int, default=1993)
    ap.add_argument("--initial-increment", type=int, default=None)
    ap.add_argument("--increment", type=int, default=None)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--mode", default="hybrid", choices=("hybrid", "preproj", "spatial_depth"), help="Feature representation mode")
    ap.add_argument("--layers", nargs="+", type=int, default=None, help="Transformer layer indices (default: 9 10 11 for spatial_depth, 8 9 10 11 otherwise)")
    ap.add_argument("--phase1", default="prism_lora", choices=("prism_lora", "frozen"))
    ap.add_argument("--prompt-preset", default="clip_auto", choices=PROMPT_PRESETS)
    ap.add_argument("--tta", default="none", choices=TTA_MODES)
    ap.add_argument("--tta-split", default="both", choices=("both", "test"))
    ap.add_argument("--layer-snr-thresh", type=float, default=0.25)
    ap.add_argument("--text-logit-weight", type=float, default=0.20)
    ap.add_argument("--text-logit-gate", default="joint", choices=TEXT_GATE_MODES)
    ap.add_argument("--cca-eps", default="relative", choices=CCA_EPS_MODES,
                    help="CCA regularization: absolute max(1e-4, 1/n_bar^2) or relative 0.1*tr(Sigma_W)/d")
    ap.add_argument("--rank-k", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--adapt-batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="Use CUDA FP16 autocast during ViT adaptation and extraction")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    res = run_cil_experiment(
        dataset=args.dataset,
        root=args.root,
        archive=args.archive,
        backend=args.backend,
        openclip_pretrained=args.openclip_pretrained,
        split=args.split,
        seed=args.seed,
        initial_increment=args.initial_increment,
        increment=args.increment,
        val_frac=args.val_frac,
        mode=args.mode,
        layers=args.layers,
        phase1=args.phase1,
        prompt_preset=args.prompt_preset,
        tta=args.tta,
        tta_split=args.tta_split,
        layer_snr_thresh=args.layer_snr_thresh,
        text_logit_weight=args.text_logit_weight,
        text_logit_gate=args.text_logit_gate,
        cca_eps=args.cca_eps,
        rank_k=args.rank_k,
        batch_size=args.batch_size,
        adapt_batch_size=args.adapt_batch_size,
        num_workers=args.num_workers,
        amp=args.amp,
        device=args.device,
        out_dir=args.out_dir,
    )
    print(format_markdown_report(res), flush=True)


if __name__ == "__main__":
    main()
