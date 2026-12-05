"""Verification tests guaranteeing zero external pretrained weights across all modules."""
from __future__ import annotations

from pathlib import Path

import torch

from src.density import ScratchDensityRegressor
from src.models import (
    FactorizedSpaceTimeViT,
    HybridStampedeModel,
    RegionCNNStem,
    ScratchCNNLSTM,
    TemporalAggregator,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_pretrained_api_calls_in_source() -> None:
    """Ensure no source file imports timm or calls pretrained/hub download APIs."""
    forbidden_tokens = [
        "pretrained=True",
        "torch.hub.load",
        "from_pretrained(",
        "import timm",
        "torchvision.models",
    ]
    src_files = list((REPO_ROOT / "src").rglob("*.py"))
    assert len(src_files) > 0
    for py_file in src_files:
        text = py_file.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden pretrained token '{tok}' found in {py_file}"


def test_models_randomly_initialized_from_scratch() -> None:
    """Confirm different random seeds yield distinct initial weights (no fixed pretrained init)."""
    torch.manual_seed(1)
    m1 = HybridStampedeModel(in_channels=4, grid_size=7, token_dim=64, vit_depth=2, vit_heads=4)
    torch.manual_seed(2)
    m2 = HybridStampedeModel(in_channels=4, grid_size=7, token_dim=64, vit_depth=2, vit_heads=4)

    diffs = [
        not torch.allclose(p1, p2)
        for p1, p2 in zip(m1.parameters(), m2.parameters())
        if p1.ndim >= 2
    ]
    assert any(diffs), "Model parameters appear identical across distinct random seeds!"

    torch.manual_seed(1)
    d1 = ScratchDensityRegressor(base_channels=32)
    torch.manual_seed(2)
    d2 = ScratchDensityRegressor(base_channels=32)
    assert not torch.allclose(d1.head_conv.weight, d2.head_conv.weight)

    torch.manual_seed(1)
    c1 = ScratchCNNLSTM(in_channels=4, grid_size=7, hidden_dim=64)
    torch.manual_seed(2)
    c2 = ScratchCNNLSTM(in_channels=4, grid_size=7, hidden_dim=64)
    assert not torch.allclose(c1.region_head.weight, c2.region_head.weight)

    # Verify standalone submodules instantiate cleanly from scratch
    stem = RegionCNNStem(in_channels=4, token_dim=64, grid_size=7)
    vit = FactorizedSpaceTimeViT(dim=64, depth=2, num_heads=4, grid_size=7)
    temp = TemporalAggregator(dim=64, mode="lstm")
    assert sum(p.numel() for p in stem.parameters()) > 0
    assert sum(p.numel() for p in vit.parameters()) > 0
    assert sum(p.numel() for p in temp.parameters()) > 0
