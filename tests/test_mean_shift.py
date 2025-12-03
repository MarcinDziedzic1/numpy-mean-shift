import pathlib
import sys

from typing import cast

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
for path in (ROOT, PARENT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from project import project


def _blob_data(n_samples=160, centers=3, cluster_std=0.4, random_state=42):
    X, _ = cast(
        tuple[np.ndarray, np.ndarray],
        make_blobs(
            n_samples=n_samples,
            centers=centers,
            cluster_std=cluster_std,
            random_state=random_state,
        ),
    )
    return X


def test_custom_matches_sklearn_on_blobs():
    X = _blob_data(n_samples=160, centers=3, cluster_std=0.4, random_state=42)
    bandwidth = project.estimate_bandwidth_np(X, quantile=0.2, n_samples=160)

    custom_centers, custom_labels, _ = project.run_mean_shift(
        X, bandwidth=bandwidth, max_iter=150, merge_factor=1.0
    )
    sklearn_centers, sklearn_labels, _ = project.run_sklearn_mean_shift(
        X, bandwidth=bandwidth, max_iter=150, bin_seeding=False
    )

    ari = adjusted_rand_score(custom_labels, sklearn_labels)
    assert ari > 0.95, f"Adjusted Rand Index too low: {ari}"
    assert len(np.unique(custom_labels)) == len(np.unique(sklearn_labels))
    assert sklearn_centers.shape == custom_centers.shape


def test_custom_centers_close_to_true():
    true_centers = np.array([[0.0, 0.0], [3.0, 3.0], [-3.0, 3.0]])
    X, _ = cast(
        tuple[np.ndarray, np.ndarray],
        make_blobs(
            n_samples=180,
            centers=true_centers,
            cluster_std=0.25,
            random_state=7,
            shuffle=True,
            return_centers=False,
        ),
    )
    bandwidth = 1.0
    centers, labels, _ = project.run_mean_shift(X, bandwidth=bandwidth, merge_factor=1.0, max_iter=200)

    assert len(np.unique(labels)) == len(true_centers)
    for center in true_centers:
        dists = np.linalg.norm(centers - center, axis=1)
        assert dists.min() < 0.6
