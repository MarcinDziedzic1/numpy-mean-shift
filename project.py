from collections import Counter
import sys
from typing import Tuple, cast

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import MeanShift as SkMeanShift
from sklearn.metrics import adjusted_rand_score
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils import Bunch


def estimate_bandwidth_np(X: np.ndarray, quantile: float = 0.1, n_samples: int = 200) -> float:
    """Rough bandwidth estimate based on a distance quantile between sampled points."""
    rng = np.random.default_rng(0)
    if len(X) > n_samples:
        sample = X[rng.choice(len(X), size=n_samples, replace=False)]
    else:
        sample = X

    # Pairwise distances for the sample
    diffs = sample[:, None, :] - sample[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    upper = dists[np.triu_indices_from(dists, k=1)]
    if upper.size == 0:
        return 1.0

    bw = float(np.quantile(upper, quantile))
    # Fallback to mean distance if quantile is too small
    if bw <= 0:
        bw = float(np.mean(upper))
    return bw


def _shift_points(X: np.ndarray, bandwidth: float, max_iter: int, tol: float) -> np.ndarray:
    """Iteratively shift each point toward the local mean within bandwidth."""
    points = X.copy()
    for _ in range(max_iter):
        new_points = np.empty_like(points)
        max_shift = 0.0

        for i, p in enumerate(points):
            dists = np.linalg.norm(X - p, axis=1)
            mask = dists < bandwidth
            new_p = p if not np.any(mask) else X[mask].mean(axis=0)
            shift = np.linalg.norm(new_p - p)
            max_shift = max(max_shift, shift)
            new_points[i] = new_p

        points = new_points
        if max_shift < tol:
            break
    return points


def _merge_modes(points: np.ndarray, X: np.ndarray, tol_merge: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge converged seeds into modes and assign each sample to nearest mode."""
    dist_matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    labels_seed = np.full(len(points), -1, dtype=int)
    centers: list[np.ndarray] = []
    cluster_id = 0

    for i in range(len(points)):
        if labels_seed[i] != -1:
            continue
        mask = dist_matrix[i] < tol_merge
        labels_seed[mask] = cluster_id
        centers.append(points[mask].mean(axis=0))
        cluster_id += 1

    centers_arr = np.stack(centers)
    dists_to_centers = np.linalg.norm(X[:, None, :] - centers_arr[None, :, :], axis=2)
    labels = np.argmin(dists_to_centers, axis=1)
    return centers_arr, labels


def mean_shift(
    X: np.ndarray,
    bandwidth: float,
    max_iter: int = 300,
    tol: float = 1e-3,
    merge_tol: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simple NumPy mean-shift implementation."""

    shifted = _shift_points(X, bandwidth, max_iter, tol)
    merge_tol = bandwidth * 0.5 if merge_tol is None else merge_tol
    centers_arr, labels = _merge_modes(shifted, X, merge_tol)
    return centers_arr, labels


def prepare_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = cast(Bunch, load_breast_cancer())
    X = StandardScaler().fit_transform(data.data)
    return X, data.target, data.target_names


def run_mean_shift(
    X: np.ndarray,
    bandwidth: float | None = None,
    quantile: float = 0.2,
    max_iter: int = 300,
    tol: float = 1e-3,
    merge_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    if bandwidth is None:
        bandwidth = estimate_bandwidth_np(X, quantile=quantile, n_samples=200)
        if bandwidth <= 0:
            raise ValueError(
                "Estimated bandwidth is non-positive. Try a smaller quantile or pass bandwidth manually."
            )

    centers, labels = mean_shift(
        X,
        bandwidth=bandwidth,
        max_iter=max_iter,
        tol=tol,
        merge_tol=bandwidth * merge_factor,
    )
    return centers, labels, bandwidth


def run_sklearn_mean_shift(
    X: np.ndarray,
    bandwidth: float | None = None,
    quantile: float = 0.2,
    max_iter: int = 300,
    bin_seeding: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    if bandwidth is None:
        bandwidth = estimate_bandwidth_np(X, quantile=quantile, n_samples=200)
    model = SkMeanShift(bandwidth=bandwidth, max_iter=max_iter, bin_seeding=bin_seeding)
    labels = model.fit_predict(X)
    centers = model.cluster_centers_
    model_bandwidth = bandwidth if bandwidth is not None else float(model.bandwidth)
    return centers, labels, float(model_bandwidth)


def describe_clusters(labels, y, target_names):
    counts = Counter(labels)
    ordered = sorted(counts.items(), key=lambda item: -item[1])
    lines = []

    for cluster_id, size in ordered:
        cluster_labels = y[labels == cluster_id]
        label_counts = Counter(int(label) for label in cluster_labels)
        majority_label, majority_count = label_counts.most_common(1)[0]
        majority_name = target_names[majority_label] if majority_label < len(target_names) else str(majority_label)
        purity = majority_count / size
        lines.append(
            f"Cluster {cluster_id}: size={size}, dominant={majority_name} ({purity:.1%}), distribution={dict(label_counts)}"
        )

    return "\n".join(lines)


def make_breast_mean_shift_figure():
    """Run mean-shift (custom + sklearn) on breast cancer with fixed params and save a comparison figure."""
    # Tuned bandwidth to keep a modest number of clusters (avoid both over- and under-fragmentation).
    quantile = 0.4
    max_iter = 300
    random_state = 0

    X, y, target_names = prepare_data()
    bandwidth = estimate_bandwidth_np(X, quantile=quantile, n_samples=300)

    custom_centers, custom_labels, _ = run_mean_shift(
        X,
        bandwidth=bandwidth,
        quantile=quantile,
        max_iter=max_iter,
        tol=1e-3,
        merge_factor=1.0,
    )
    sk_centers, sk_labels, _ = run_sklearn_mean_shift(
        X,
        bandwidth=bandwidth,
        quantile=quantile,
        max_iter=max_iter,
        bin_seeding=False,
    )

    ari = adjusted_rand_score(custom_labels, sk_labels)
    print(f"Bandwidth: {bandwidth:.3f}, custom clusters={len(custom_centers)}, sklearn clusters={len(sk_centers)}, ARI={ari:.3f}")
    print("[Custom] " + describe_clusters(custom_labels, y, target_names))
    print("[sklearn] " + describe_clusters(sk_labels, y, target_names))

    # Shared PCA for comparability.
    pca = PCA(n_components=2, random_state=random_state)
    x_2d = pca.fit_transform(X)
    custom_centers_2d = pca.transform(custom_centers)
    sk_centers_2d = pca.transform(sk_centers)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.reshape(2, 2)

    def scatter(ax, x2d, centers2d, labels, title):
        unique_labels = sorted(np.unique(labels))
        cmap = cm.get_cmap("tab20", len(unique_labels))
        for idx, cluster_id in enumerate(unique_labels):
            mask = labels == cluster_id
            ax.scatter(
                x2d[mask, 0],
                x2d[mask, 1],
                s=14,
                alpha=0.7,
                color=cmap(idx),
                label=f"Cluster {cluster_id}",
            )
        ax.scatter(
            centers2d[:, 0],
            centers2d[:, 1],
            marker="X",
            s=140,
            color="black",
            edgecolor="white",
            linewidth=0.8,
            label="Centers",
        )
        ax.set_title(title)
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.legend(loc="best", framealpha=0.85, fontsize=8)

    scatter(axes[0, 0], x_2d, custom_centers_2d, custom_labels, "Custom mean-shift (shared PCA)")
    scatter(axes[0, 1], x_2d, sk_centers_2d, sk_labels, "sklearn mean-shift (shared PCA)")

    def bar_sizes(ax, labels, title):
        counts = Counter(labels)
        items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        ids, sizes = zip(*items)
        ax.bar(range(len(ids)), sizes, color="steelblue")
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels(ids, rotation=45, ha="right")
        ax.set_ylabel("Points")
        ax.set_title(title)

    bar_sizes(axes[1, 0], custom_labels, "Custom cluster sizes")
    bar_sizes(axes[1, 1], sk_labels, "sklearn cluster sizes")

    fig.suptitle("Breast cancer mean-shift comparison (shared bandwidth & PCA)", fontsize=14)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path = "mean_shift_breast_comparison.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Figure saved to {output_path}")
    return output_path

# Expose the module as `project` so tests can import `from project import project`.
project = sys.modules[__name__]


if __name__ == "__main__":
    make_breast_mean_shift_figure()
