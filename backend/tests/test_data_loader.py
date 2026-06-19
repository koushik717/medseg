"""
tests/test_data_loader.py — Unit tests for the data pipeline
"""
import numpy as np
import pytest
import torch

from data_loader import (
    DummyBrainDataset,
    SPATIAL_SIZE,
    get_dataloaders,
    load_nifti,
    zscore_normalize,
)


class TestZScoreNormalize:
    def test_basic_normalization(self):
        """Z-score normalization should produce approximately zero mean and unit std."""
        rng = np.random.default_rng(0)
        vol = rng.normal(500, 100, size=(4, 32, 32, 32)).astype(np.float32)
        norm = zscore_normalize(vol)

        for c in range(4):
            channel = norm[c]
            nonzero = channel[channel != 0]
            assert abs(nonzero.mean()) < 0.1, f"Channel {c} mean not near zero"
            assert abs(nonzero.std() - 1.0) < 0.1, f"Channel {c} std not near 1"

    def test_zero_channel_is_skipped(self):
        """A channel that is entirely zero should remain zero after normalization."""
        vol = np.zeros((4, 32, 32, 32), dtype=np.float32)
        vol[1] = np.random.randn(32, 32, 32).astype(np.float32)  # only channel 1 has signal
        norm = zscore_normalize(vol)
        assert np.allclose(norm[0], 0.0), "All-zero channel should stay zero"

    def test_uniform_channel_is_safe(self):
        """A constant-valued channel should not produce NaN or Inf."""
        vol = np.ones((2, 16, 16, 16), dtype=np.float32) * 42.0
        norm = zscore_normalize(vol)
        assert not np.any(np.isnan(norm)), "NaN found after normalization of constant channel"
        assert not np.any(np.isinf(norm)), "Inf found after normalization of constant channel"


class TestDummyBrainDataset:
    def test_length(self):
        ds = DummyBrainDataset(num_samples=10)
        assert len(ds) == 10

    def test_item_shapes(self):
        ds = DummyBrainDataset(num_samples=5, spatial_size=(64, 64, 64))
        item = ds[0]
        assert "image" in item and "label" in item
        assert item["image"].shape == (4, 64, 64, 64), f"Unexpected image shape: {item['image'].shape}"
        assert item["label"].shape == (64, 64, 64), f"Unexpected label shape: {item['label'].shape}"

    def test_item_dtypes(self):
        ds = DummyBrainDataset(num_samples=3)
        item = ds[0]
        assert item["image"].dtype == torch.float32
        assert item["label"].dtype == torch.int64

    def test_label_values_in_range(self):
        ds = DummyBrainDataset(num_samples=5)
        for i in range(5):
            label = ds[i]["label"]
            assert label.min() >= 0, "Label has negative values"
            assert label.max() <= 3, "Label has values > 3 (out of BraTS class range)"

    def test_deterministic_per_index(self):
        """Same index should always produce the same item (seed = idx)."""
        ds = DummyBrainDataset(num_samples=5)
        item_a = ds[2]
        item_b = ds[2]
        assert torch.allclose(item_a["image"], item_b["image"]), "Dataset not deterministic"


class TestGetDataloaders:
    def test_dummy_dataloader_shapes(self):
        train_loader, val_loader, test_loader = get_dataloaders(
            data_dir="./data",
            batch_size=2,
            num_workers=0,
            dummy_data=True,
            dummy_samples=12,
        )

        batch = next(iter(train_loader))
        assert batch["image"].shape[0] == 2, "Batch size mismatch"
        assert batch["image"].shape[1] == 4, "Expected 4 input channels"

    def test_dummy_split_sizes(self):
        train, val, test = get_dataloaders(
            data_dir="./data",
            batch_size=1,
            num_workers=0,
            dummy_data=True,
            dummy_samples=20,
        )
        # With default 70/15/15 split on 20 samples
        assert len(train.dataset) + len(val.dataset) + len(test.dataset) == 20
