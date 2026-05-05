from __future__ import annotations

import numpy as np

from orbitfilter.change import compute_change, transition_matrix


def test_transition_matrix_counts_changed_pixels() -> None:
    t1 = np.array([[1, 1, 2], [2, 3, 3]], dtype=np.uint8)
    t2 = np.array([[1, 2, 2], [4, 3, 5]], dtype=np.uint8)
    matrix = transition_matrix(t1, t2, num_classes=6)
    assert matrix[1, 2] == 1
    assert matrix[2, 4] == 1
    assert matrix[3, 5] == 1
    assert matrix.sum() == 3


def test_compute_change_report_stats() -> None:
    t1 = np.zeros((8, 8), dtype=np.uint8)
    t2 = t1.copy()
    t2[2:6, 2:6] = 4
    stats = compute_change(t1, t2, pixel_area_sqm=0.25, kernel_size=1)
    assert stats.changed_pixels == 16
    assert stats.changed_area_sqm == 4.0
    assert stats.dominant_change == "background -> vegetation"
