"""Backbone loading, OpenCLIP-to-HF alignment, and unified feature extraction."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .tta import make_tta_views


def vision_layers(clip_model: nn.Module):
    """Return the ViT transformer block list for an HF CLIPModel or OpenCLIP visual tower."""
    if hasattr(clip_model, "vision_model"):
        return clip_model.vision_model.encoder.layers
    if hasattr(clip_model, "visual") and hasattr(clip_model.visual, "transformer"):
        return clip_model.visual.transformer.resblocks
    if hasattr(clip_model, "blocks"):
        return clip_model.blocks
    raise TypeError(f"Unsupported vision backbone type: {type(clip_model).__name__}")


def vision_hidden_dim(clip_model: nn.Module) -> int:
    if hasattr(clip_model, "vision_model"):
        return int(clip_model.vision_model.config.hidden_size)
    if hasattr(clip_model, "visual"):
        vis = clip_model.visual
        if hasattr(vis, "conv1"):
            return int(vis.conv1.out_channels)
        if hasattr(vis, "ln_post"):
            return int(vis.ln_post.normalized_shape[0])
    if hasattr(clip_model, "embed_dim"):
        return int(clip_model.embed_dim)
    raise TypeError(f"Cannot infer vision hidden dim for {type(clip_model).__name__}")


def vision_proj_dim(clip_model: nn.Module) -> int:
    if hasattr(clip_model, "visual_projection"):
        return int(clip_model.visual_projection.out_features)
    if hasattr(clip_model, "visual"):
        vis = clip_model.visual
        if getattr(vis, "output_dim", None) is not None:
            return int(vis.output_dim)
        if getattr(vis, "proj", None) is not None:
            return int(vis.proj.shape[-1])
    if hasattr(clip_model, "num_features"):
        return int(clip_model.num_features)
    raise TypeError(f"Cannot infer projected feature dim for {type(clip_model).__name__}")


def _amp_ctx(device: str, amp: bool):
    if amp and str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def encode_image(
    clip_model: nn.Module,
    images: torch.Tensor,
    normalize: bool = True,
    pre_projection: bool = False,
    amp: bool = False,
) -> torch.Tensor:
    """Differentiable image encoder supporting HF CLIPModel, OpenCLIP, and timm ViT."""
    dev = str(images.device)
    with _amp_ctx(dev, amp):
        if pre_projection:
            if not hasattr(clip_model, "vision_model"):
                raise NotImplementedError("pre_projection=True requires an HF CLIPModel with .vision_model")
            feats = clip_model.vision_model(pixel_values=images).pooler_output.float()
        elif hasattr(clip_model, "vision_model"):
            pooled = clip_model.vision_model(pixel_values=images).pooler_output
            feats = clip_model.visual_projection(pooled).float()
        elif hasattr(clip_model, "encode_image"):
            feats = clip_model.encode_image(images).float()
        else:
            feats = clip_model(images).float()
    return F.normalize(feats, dim=-1) if normalize else feats


def load_openai_clip(model_name: str = "ViT-B/16", device: str = "cpu") -> Tuple[Any, Any]:
    """Load official OpenAI CLIP model (used for text tower & standard preprocess)."""
    try:
        import clip  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "openai/CLIP is required: pip install git+https://github.com/openai/CLIP.git"
        ) from exc
    model, preprocess = clip.load(model_name, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, preprocess


def load_hf_openai_clip(
    model_id: str = "openai/clip-vit-base-patch16",
    device: str = "cpu",
) -> nn.Module:
    """Load HuggingFace OpenAI CLIPModel with all parameters frozen."""
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _hf_vision_from_open_clip(visual: nn.Module, gelu: str):
    from transformers import CLIPConfig, CLIPModel

    width = int(visual.conv1.out_channels)
    patch = int(visual.conv1.kernel_size[0])
    blocks = visual.transformer.resblocks
    heads = int(blocks[0].attn.num_heads)
    mlp_dim = int(blocks[0].mlp.c_fc.out_features)
    n_pos = int(visual.positional_embedding.shape[0])
    image_size = int(round((n_pos - 1) ** 0.5)) * patch
    proj_dim = int(visual.proj.shape[1])
    cfg = CLIPConfig(
        vision_config=dict(
            hidden_size=width,
            intermediate_size=mlp_dim,
            num_hidden_layers=len(blocks),
            num_attention_heads=heads,
            image_size=image_size,
            patch_size=patch,
            projection_dim=proj_dim,
            hidden_act=gelu,
            layer_norm_eps=1e-5,
        ),
        text_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=100,
            max_position_embeddings=8,
            projection_dim=proj_dim,
        ),
        projection_dim=proj_dim,
    )
    hf = CLIPModel(cfg).eval()
    vm = hf.vision_model
    with torch.no_grad():
        vm.embeddings.patch_embedding.weight.copy_(visual.conv1.weight)
        vm.embeddings.class_embedding.copy_(visual.class_embedding)
        vm.embeddings.position_embedding.weight.copy_(visual.positional_embedding)
        vm.pre_layrnorm.load_state_dict(visual.ln_pre.state_dict())
        for blk, layer in zip(blocks, vm.encoder.layers):
            w_q, w_k, w_v = blk.attn.in_proj_weight.chunk(3, dim=0)
            b_q, b_k, b_v = blk.attn.in_proj_bias.chunk(3, dim=0)
            for lin, w, b in (
                (layer.self_attn.q_proj, w_q, b_q),
                (layer.self_attn.k_proj, w_k, b_k),
                (layer.self_attn.v_proj, w_v, b_v),
            ):
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            layer.self_attn.out_proj.load_state_dict(blk.attn.out_proj.state_dict())
            layer.layer_norm1.load_state_dict(blk.ln_1.state_dict())
            layer.layer_norm2.load_state_dict(blk.ln_2.state_dict())
            layer.mlp.fc1.load_state_dict(blk.mlp.c_fc.state_dict())
            layer.mlp.fc2.load_state_dict(blk.mlp.c_proj.state_dict())
        vm.post_layernorm.load_state_dict(visual.ln_post.state_dict())
        hf.visual_projection.weight.copy_(visual.proj.T)
    return hf


def _gelu_kind(visual: nn.Module) -> str:
    act = visual.transformer.resblocks[0].mlp.gelu
    return "quick_gelu" if type(act).__name__ == "QuickGELU" else "gelu"


def load_open_clip_as_hf(
    model_name: str = "ViT-B-16",
    pretrained: str = "laion400m_e32",
    device: str = "cpu",
    check: bool = True,
) -> Tuple[nn.Module, Any, Any, Any]:
    """Convert an OpenCLIP ViT into HF CLIPModel layout while returning OpenCLIP text tower."""
    import open_clip  # type: ignore

    oc, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device="cpu")
    oc.eval()
    for p in oc.parameters():
        p.requires_grad = False
    tokenizer = open_clip.get_tokenizer(model_name)
    for blk in oc.visual.transformer.resblocks:
        if not isinstance(getattr(blk, "ls_1", nn.Identity()), nn.Identity):
            raise NotImplementedError("LayerScale blocks are not supported by HF conversion")
    if getattr(oc.visual, "attn_pool", None) is not None or getattr(oc.visual, "global_average_pool", False):
        raise NotImplementedError("Only CLS-token pooling OpenCLIP ViTs are supported")
    hf = _hf_vision_from_open_clip(oc.visual, _gelu_kind(oc.visual))
    for p in hf.parameters():
        p.requires_grad = False
    if check:
        x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            ref = oc.encode_image(x).float()
            got = hf.visual_projection(hf.vision_model(pixel_values=x).pooler_output).float()
        err = float((ref - got).abs().max() / ref.abs().max())
        if err > 1e-3:
            raise RuntimeError(f"OpenCLIP->HF conversion mismatch: rel max err {err:.2e}")
    return hf.to(device).eval(), preprocess, oc, tokenizer


@torch.no_grad()
def _cls_to_patch_attention(block: nn.Module, hs_in: torch.Tensor) -> torch.Tensor:
    """Compute head-averaged ``[CLS] -> patch`` attention weights ``(B, N_patches)``."""
    h_in = block.layer_norm1(hs_in)
    sa = block.self_attn
    n_heads = int(sa.num_heads)
    head_dim = int(sa.head_dim)
    scale = float(getattr(sa, "scale", head_dim ** -0.5))
    bsz, seq_len, _ = h_in.shape
    q_cls = sa.q_proj(h_in[:, :1, :]).view(bsz, 1, n_heads, head_dim).transpose(1, 2)
    k_all = sa.k_proj(h_in).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    attn_logits = torch.matmul(q_cls, k_all.transpose(-1, -2)) * scale
    attn_probs = F.softmax(attn_logits.float(), dim=-1)
    return attn_probs.mean(dim=1)[:, 0, 1:]


@torch.no_grad()
def _ortho_fgbg_patch_pool(patch_feats: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
    """Pool Top-25% salient patches and de-bias via positive Gram-Schmidt onto Bottom-50% bg."""
    u = F.normalize(patch_feats.float(), dim=-1)
    n_patches = u.shape[1]
    k_fg = max(1, n_patches // 4)
    k_bg = max(1, n_patches // 2)

    w_top, idx_top = torch.topk(attn.float(), k=k_fg, dim=1, largest=True)
    w_norm = w_top / w_top.sum(dim=1, keepdim=True).clamp_min(1e-8)
    idx_fg_exp = idx_top.unsqueeze(-1).expand(-1, -1, u.shape[-1])
    u_fg = F.normalize((torch.gather(u, dim=1, index=idx_fg_exp) * w_norm.unsqueeze(-1)).sum(dim=1), dim=-1)

    _, idx_bg = torch.topk(attn.float(), k=k_bg, dim=1, largest=False)
    idx_bg_exp = idx_bg.unsqueeze(-1).expand(-1, -1, u.shape[-1])
    u_bg = F.normalize(torch.gather(u, dim=1, index=idx_bg_exp).mean(dim=1), dim=-1)

    proj = (u_fg * u_bg).sum(dim=-1, keepdim=True).clamp_min(0.0)
    return F.normalize(u_fg - proj * u_bg, dim=-1)


@torch.no_grad()
def extract_features(
    clip_model: nn.Module,
    dataset,
    mode: str = "hybrid",
    layer_indices: Sequence[int] = (8, 9, 10, 11),
    device: str = "cuda",
    batch_size: int = 128,
    num_workers: int = 2,
    tta: str = "none",
    amp: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    """Extract normalized ``hybrid``, ``preproj``, or ``spatial_depth`` (PRISM-SD) features.

    Single ViT forward pass per TTA view; each block is unit-normalized per view,
    averaged across views, and unit-normalized again prior to concatenation.
    """
    if mode not in ("hybrid", "preproj", "spatial_depth"):
        raise ValueError(f"Unknown extraction mode {mode!r}; expected 'hybrid', 'preproj', or 'spatial_depth'")
    if not hasattr(clip_model, "vision_model") or not hasattr(clip_model, "visual_projection"):
        raise TypeError(f"Feature extraction requires HF CLIPModel; got {type(clip_model).__name__}")
    idxs = [int(i) for i in layer_indices]
    if not idxs:
        raise ValueError("layer_indices must be non-empty")

    clip_model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    vm = clip_model.vision_model
    proj = clip_model.visual_projection
    d_proj = vision_proj_dim(clip_model)
    d_pre = vision_hidden_dim(clip_model)
    if mode == "preproj":
        layer_dims: Tuple[int, ...] = (d_pre,)
    elif mode == "spatial_depth":
        layer_dims = (d_pre,) + tuple([d_proj] * (len(idxs) - 1) + [d_pre])
    else:
        layer_dims = tuple([d_proj] * (len(idxs) - 1) + [d_pre])

    chunks: List[torch.Tensor] = []
    labs: List[torch.Tensor] = []
    for x, y in loader:
        views = make_tta_views(x, mode=tta)
        if mode == "preproj":
            last_li = idxs[-1]
            acc: Optional[torch.Tensor] = None
            for xv in views:
                with _amp_ctx(device, amp):
                    hs = vm(pixel_values=xv.to(device), output_hidden_states=True).hidden_states
                    cls_tok = vm.post_layernorm(hs[last_li + 1][:, 0]).float()
                f_v = F.normalize(cls_tok, dim=-1).cpu()
                acc = f_v if acc is None else (acc + f_v)
            assert acc is not None
            feat = acc / float(len(views))
            if len(views) > 1:
                feat = F.normalize(feat, dim=-1)
            chunks.append(feat)
        else:
            last_li = idxs[-1]
            acc_blocks: Optional[List[torch.Tensor]] = None
            for xv in views:
                with _amp_ctx(device, amp):
                    hs = vm(pixel_values=xv.to(device), output_hidden_states=True).hidden_states
                    per_block: List[torch.Tensor] = []
                    if mode == "spatial_depth":
                        attn_last = _cls_to_patch_attention(vm.encoder.layers[last_li], hs[last_li])
                        p_post = vm.post_layernorm(hs[last_li + 1][:, 1:, :]).float()
                        per_block.append(_ortho_fgbg_patch_pool(p_post, attn_last).cpu())
                    for pos, li in enumerate(idxs):
                        cls_tok = vm.post_layernorm(hs[li + 1][:, 0])
                        if pos == len(idxs) - 1:
                            per_block.append(F.normalize(cls_tok.float(), dim=-1).cpu())
                        else:
                            per_block.append(F.normalize(proj(cls_tok).float(), dim=-1).cpu())
                if acc_blocks is None:
                    acc_blocks = per_block
                else:
                    acc_blocks = [a + b for a, b in zip(acc_blocks, per_block)]
            assert acc_blocks is not None
            n_v = float(len(views))
            if len(views) > 1:
                pooled = [F.normalize(b / n_v, dim=-1) for b in acc_blocks]
            else:
                pooled = acc_blocks
            chunks.append(torch.cat(pooled, dim=1))
        labs.append(y.cpu() if torch.is_tensor(y) else torch.as_tensor(y, dtype=torch.long))
    return torch.cat(chunks, dim=0), torch.cat(labs, dim=0).long(), layer_dims
