"""
detection/engines.py — Deep-learning inference engines.

Two pre-trained HuggingFace models:
  1. SigLIP — `prithivMLmods/deepfake-detector-model-v1`  (94.4% accuracy)
  2. ViT-v2 — `prithivMLmods/Deep-Fake-Detector-v2-Model` (92.1% accuracy)

Both return a `fake_probability` ∈ [0, 1] (higher = more likely fake).

Models are loaded **lazily** on first use, so the web app boots fast
even if the user hasn't installed torch yet — classical forensics still
work as a fallback.
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

from PIL import Image

from config import SIGLIP_MODEL, VIT_MODEL

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

# ── Capability flags (mirrors original Tkinter script) ────────────
HAS_TORCH = False
HAS_SIGLIP = False
HAS_VIT = False

# Model holders — populated lazily
_siglip_processor = None
_siglip_model     = None
_vit_processor    = None
_vit_model        = None


def _try_import_torch() -> None:
    """Import torch + transformers, set capability flags. Safe to call repeatedly."""
    global HAS_TORCH, HAS_SIGLIP, HAS_VIT
    global _siglip_processor, _siglip_model
    global _vit_processor, _vit_model

    if HAS_TORCH:
        return

    try:
        import torch  # noqa: F401
        HAS_TORCH = True
        log.info("PyTorch loaded: %s", torch.__version__)
    except ImportError:
        log.warning("PyTorch not installed — DL engines disabled (classical only).")
        return

    try:
        from transformers import (
            AutoImageProcessor,
            SiglipForImageClassification,
            ViTForImageClassification,
            ViTImageProcessor,
        )

        log.info("Loading SigLIP model %s ...", SIGLIP_MODEL)
        _siglip_processor = AutoImageProcessor.from_pretrained(SIGLIP_MODEL)
        _siglip_model     = SiglipForImageClassification.from_pretrained(SIGLIP_MODEL)
        _siglip_model.eval()
        HAS_SIGLIP = True
        log.info("SigLIP engine ready.")

        log.info("Loading ViT-v2 model %s ...", VIT_MODEL)
        _vit_processor = ViTImageProcessor.from_pretrained(VIT_MODEL)
        _vit_model     = ViTForImageClassification.from_pretrained(VIT_MODEL)
        _vit_model.eval()
        HAS_VIT = True
        log.info("ViT-v2 engine ready.")

    except Exception as exc:  # pragma: no cover — depends on network / env
        log.warning("Transformers/model load failed: %s — falling back to classical only.", exc)


def run_siglip(pil_img: Image.Image) -> Optional[float]:
    """
    Returns fake_probability ∈ [0, 1], or None if the engine is unavailable.
    Label mapping for SigLIP: 0 → fake, 1 → real.
    """
    if not HAS_SIGLIP:
        return None
    try:
        import torch
        inputs = _siglip_processor(images=pil_img, return_tensors="pt")
        with torch.no_grad():
            logits = _siglip_model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()
        fake_prob = probs[0] if len(probs) == 2 else 0.5
        return float(fake_prob)
    except Exception as exc:
        log.exception("SigLIP error: %s", exc)
        return None


def run_vit(pil_img: Image.Image) -> Optional[float]:
    """
    Returns fake_probability ∈ [0, 1], or None if the engine is unavailable.
    Label mapping is read from id2label so we adapt to whatever the
    upstream model ships with.
    """
    if not HAS_VIT:
        return None
    try:
        import torch
        inputs = _vit_processor(images=pil_img, return_tensors="pt")
        with torch.no_grad():
            logits = _vit_model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()

        id2label = _vit_model.config.id2label  # e.g. {0: 'Realism', 1: 'Deepfake'}
        fake_index = None
        for idx, label in id2label.items():
            if "fake" in str(label).lower() or "deepfake" in str(label).lower():
                fake_index = int(idx)
                break
        if fake_index is None:
            fake_index = 1  # fallback assumption

        fake_prob = probs[fake_index] if fake_index < len(probs) else 0.5
        return float(fake_prob)
    except Exception as exc:
        log.exception("ViT error: %s", exc)
        return None


def ensure_loaded() -> None:
    """Eager-load all DL engines — call from app startup if you want."""
    _try_import_torch()