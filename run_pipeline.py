# run_pipeline.py

"""
Main pipeline runner.

Steps:
  1. Load trajectories from a selected dataset (Waymo for now)
  2. Preprocess trajectories (filter too short, etc.)
  3. Extract features (geometry + dynamics)
  4. Cluster features (KMeans)
  5. Sample trajectories (uniform or cluster-aware)
  6. Visualize clusters and trajectories
  7. Save everything to output/YYYYMMDD_HHMM/ as .pkl and .png
"""

from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from dataloaders import WaymoTrajectoryLoader  # later: add Argoverse/NuScenes
from preprocessing import TrajectoryPreprocessor
from features import GeometryFeatureExtractor, DynamicsFeatureExtractor, FeaturePipeline
from clustering import KMeansClusterer
from sampling import UniformSampler, ClusterAwareSampler
from utils import (
    save_pickle,
    make_run_output_dir,
    plot_agent_centric_examples,
    plot_pca_clusters,
    plot_xy_trajectories,
)


def main() -> None:
    # -----------------------------
    # Configuration
    # -----------------------------
    # Dataset choice: for now only "waymo" is implemented
    dataset_name = "waymo"

    # Waymo TFRecord files (adjust to your paths)
    waymo_tfrecords = [
        "./sample.tfrecord",  # example, replace with real list or glob
    ]

    # Loader config
    waymo_agent_types = ("VEHICLE",)
    min_traj_points = 3

    # Feature config
    n_samples_geom = 20
    use_dynamics = True

    # Clustering config
    n_clusters = 15
    random_state = 0

    # Sampling config
    sampling_policy = "cluster_aware"  # "uniform" or "cluster_aware"
    n_sampled = None  # None -> use all trajectories

    # -----------------------------
    # Output directory
    # -----------------------------
    run_dir = make_run_output_dir("./output")
    print(f"[INFO] Output directory: {run_dir}")

    # -----------------------------
    # 1. Load trajectories
    # -----------------------------
    if dataset_name == "waymo":
        loader = WaymoTrajectoryLoader(
            tfrecord_paths=waymo_tfrecords,
            agent_types=waymo_agent_types,
            min_points=min_traj_points,
        )
    else:
        raise ValueError(f"Dataset '{dataset_name}' is not supported yet.")

    print("[INFO] Loading trajectories...")
    raw_trajectories = loader.load()
    print(f"[INFO] Loaded {len(raw_trajectories)} raw trajectories.")

    # -----------------------------
    # 2. Preprocess
    # -----------------------------
    preprocessor = TrajectoryPreprocessor(min_points=min_traj_points)
    processed_trajectories = preprocessor.process(raw_trajectories)
    print(f"[INFO] After preprocessing: {len(processed_trajectories)} trajectories.")

    preprocessed_path = run_dir / "preprocessed.pkl"
    save_pickle(processed_trajectories, preprocessed_path)
    print(f"[INFO] Saved preprocessed trajectories to: {preprocessed_path}")

    if len(processed_trajectories) == 0:
        print("[WARN] No trajectories after preprocessing, exiting.")
        return

    # -----------------------------
    # 3. Feature extraction
    # -----------------------------
    geom_extractor = GeometryFeatureExtractor(n_samples=n_samples_geom)
    dyn_extractor = DynamicsFeatureExtractor() if use_dynamics else None
    feat_pipeline = FeaturePipeline(geom_extractor, dyn_extractor)

    print("[INFO] Extracting features...")
    features = feat_pipeline.extract_features(processed_trajectories)
    print(f"[INFO] Feature matrix shape: {features.shape}")

    # Optional: standardize features (recommended for KMeans)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    features_path = run_dir / "features.pkl"
    save_pickle({"features": features, "features_scaled": features_scaled}, features_path)
    print(f"[INFO] Saved features to: {features_path}")

    # -----------------------------
    # 4. Clustering
    # -----------------------------
    print("[INFO] Running clustering (KMeans)...")
    clusterer = KMeansClusterer(n_clusters=n_clusters, random_state=random_state)
    labels = clusterer.fit_predict(features_scaled)
    print("[INFO] Clustering done.")
    unique, counts = np.unique(labels, return_counts=True)
    cluster_stats = dict(zip(unique.tolist(), counts.tolist()))
    print(f"[INFO] Cluster counts: {cluster_stats}")

    clustered_path = run_dir / "clustered.pkl"
    save_pickle({"labels": labels, "cluster_stats": cluster_stats}, clustered_path)
    print(f"[INFO] Saved clustering results to: {clustered_path}")

    # -----------------------------
    # 5. Sampling
    # -----------------------------
    print(f"[INFO] Sampling policy: {sampling_policy}")
    if sampling_policy == "uniform":
        sampler = UniformSampler(random_state=random_state)
        sampled_trajs = sampler.sample(
            processed_trajectories, labels=None, n_samples=n_sampled
        )
    elif sampling_policy == "cluster_aware":
        sampler = ClusterAwareSampler(random_state=random_state)
        sampled_trajs = sampler.sample(
            processed_trajectories, labels=labels, n_samples=n_sampled
        )
    else:
        raise ValueError(f"Unknown sampling_policy='{sampling_policy}'")

    sampled_path = run_dir / "sampled.pkl"
    save_pickle(sampled_trajs, sampled_path)
    print(f"[INFO] Sampled {len(sampled_trajs)} trajectories -> {sampled_path}")

    # -----------------------------
    # 6. Visualization
    # -----------------------------
    print("[INFO] Creating visualizations...")

    # 6.1 PCA clusters
    pca_path = run_dir / "clusters_pca.png"
    plot_pca_clusters(
        features_scaled=features_scaled,
        labels=labels,
        out_path=pca_path,
        title="PCA of combined features (geometry + dynamics)",
    )

    # 6.2 Agent-centric examples (uses unscaled features to interpret geometry)
    agent_centric_path = run_dir / "clusters_agent_centric.png"
    plot_agent_centric_examples(
        features=features,
        labels=labels,
        n_samples_geom=n_samples_geom,
        out_path=agent_centric_path,
        max_examples_per_cluster=30,
        title="Agent-centric trajectory shapes by cluster",
    )

    # 6.3 Raw XY trajectories colored by cluster
    xy_path = run_dir / "trajectories_xy.png"
    plot_xy_trajectories(
        trajectories=processed_trajectories,
        labels=labels,
        out_path=xy_path,
        max_traj=400,
        title="XY trajectories colored by cluster",
    )

    print("[INFO] Pipeline finished successfully.")


if __name__ == "__main__":
    main()
