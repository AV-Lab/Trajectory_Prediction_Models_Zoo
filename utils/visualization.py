# utils/visualization.py

from typing import List, Dict, Any, Optional

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path


def plot_agent_centric_examples(
    features: np.ndarray,
    labels: np.ndarray,
    n_samples_geom: int,
    out_path: Optional[Path] = None,
    max_examples_per_cluster: int = 20,
    title: str = "Agent-centric trajectory shapes by cluster",
) -> None:
    """
    Visualize normalized/resampled trajectory shapes per cluster in agent-centric coordinates.

    Assumes:
      - features: (N, D) feature matrix
      - first 2 * n_samples_geom dimensions are geometry (x1, y1, ..., xN, yN)
      - labels: cluster labels of length N
    """

    if features.shape[0] == 0:
        print("[WARN] plot_agent_centric_examples: empty feature matrix, skipping.")
        return

    geom_dim = 2 * n_samples_geom
    if features.shape[1] < geom_dim:
        raise ValueError(
            f"Expected at least {geom_dim} dimensions for geometry, got {features.shape[1]}"
        )

    # use only geometric part
    geom = features[:, :geom_dim]

    unique_labels = sorted(set(labels.tolist()))
    cluster_counts = Counter(labels.tolist())

    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    rng = np.random.default_rng(0)

    for lab in unique_labels:
        # Get indices of this cluster
        idxs = np.where(labels == lab)[0]
        if idxs.size == 0:
            continue

        # sample a subset for visualization
        k = min(max_examples_per_cluster, idxs.size)
        chosen = rng.choice(idxs, size=k, replace=False)
        color = cmap(lab % 10)

        for i in chosen:
            vec = geom[i]
            pts = vec.reshape(n_samples_geom, 2)
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color=color,
                alpha=0.6,
                linewidth=0.8,
            )

    ax.set_title(title)
    ax.set_xlabel("x (agent-centric)")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_aspect("equal")

    # legend with counts
    from matplotlib.lines import Line2D

    legend_elems = [
        Line2D(
            [0],
            [0],
            color=cmap(lab % 10),
            lw=2,
            label=f"Cluster {lab} (n={cluster_counts[lab]})",
        )
        for lab in unique_labels
    ]
    ax.legend(handles=legend_elems, bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"[INFO] Saved agent-centric cluster plot to: {out_path}")
        plt.close()
    else:
        plt.show()


def plot_pca_clusters(
    features_scaled: np.ndarray,
    labels: np.ndarray,
    out_path: Optional[Path] = None,
    title: str = "PCA of features colored by cluster",
) -> None:
    """
    Plot PCA(2D) of feature matrix with points colored by cluster label.
    """

    if features_scaled.shape[0] == 0:
        print("[WARN] plot_pca_clusters: empty feature matrix, skipping.")
        return

    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=0)
    proj = pca.fit_transform(features_scaled)
    evr = pca.explained_variance_ratio_

    unique_labels = sorted(set(labels.tolist()))
    cluster_counts = Counter(labels.tolist())
    cmap = plt.get_cmap("tab10")

    plt.figure(figsize=(8, 6))
    for lab in unique_labels:
        mask = labels == lab
        plt.scatter(
            proj[mask, 0],
            proj[mask, 1],
            s=20,
            alpha=0.8,
            color=cmap(lab % 10),
            label=f"Cluster {lab} (n={cluster_counts[lab]})",
        )

    plt.title(f"{title}\nExplained variance: {evr[0]:.2f}, {evr[1]:.2f}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"[INFO] Saved PCA cluster plot to: {out_path}")
        plt.close()
    else:
        plt.show()


def plot_xy_trajectories(
    trajectories: List[Dict[str, Any]],
    labels: Optional[np.ndarray] = None,
    out_path: Optional[Path] = None,
    max_traj: int = 400,
    title: str = "XY trajectories (global coordinates)",
) -> None:
    """
    Plot raw xy trajectories, optionally colored by cluster labels.

    trajectories: list of dicts with key "trajectory": List[(t, x, y, yaw)]
    labels: optional np.ndarray of shape (N,) with cluster labels
    """

    if len(trajectories) == 0:
        print("[WARN] plot_xy_trajectories: no trajectories, skipping.")
        return

    n = len(trajectories)
    max_traj = min(max_traj, n)

    # if too many trajectories, subsample
    rng = np.random.default_rng(0)
    idxs = np.arange(n)
    if n > max_traj:
        idxs = rng.choice(n, size=max_traj, replace=False)

    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(8, 8))
    ax = plt.gca()

    for i in idxs:
        tr = trajectories[i]["trajectory"]
        arr = np.array(tr, dtype=float)
        x = arr[:, 1]
        y = arr[:, 2]

        if labels is not None:
            lab = int(labels[i])
            color = cmap(lab % 10)
        else:
            color = "gray"

        ax.plot(x, y, color=color, alpha=0.6, linewidth=0.8)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_aspect("equal")

    plt.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"[INFO] Saved XY trajectory plot to: {out_path}")
        plt.close()
    else:
        plt.show()
