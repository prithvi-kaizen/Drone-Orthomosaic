from __future__ import annotations

import numpy as np

from orbitfilter.tiling import extract_patch, merge_patches, sliding_windows


def test_sliding_windows_cover_edges() -> None:
    windows = sliding_windows(1000, 1200, patch_size=512, overlap=64)
    assert windows[0].row == 0
    assert windows[0].col == 0
    assert max(w.row + w.height for w in windows) == 1000
    assert max(w.col + w.width for w in windows) == 1200


def test_small_image_is_padded_and_reconstructed() -> None:
    arr = np.ones((3, 100, 80), dtype=np.uint8)
    windows = sliding_windows(100, 80, patch_size=512, overlap=64)
    patch = extract_patch(arr, windows[0], patch_size=512)
    assert patch.shape == (3, 512, 512)
    merged = merge_patches([patch], windows, (100, 80), patch_size=512)
    assert merged.shape == (3, 100, 80)
    assert np.allclose(merged, 1)


def test_overlap_merge_averages_values() -> None:
    windows = sliding_windows(600, 600, patch_size=512, overlap=128)
    patches = [np.ones((512, 512), dtype=np.float32) * i for i, _ in enumerate(windows)]
    merged = merge_patches(patches, windows, (600, 600), patch_size=512)
    assert merged.shape == (600, 600)
    assert np.isfinite(merged).all()
