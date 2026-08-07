"""
clustering.py
==============
Segments district-months into distinct tourism-pressure regimes using
K-Means, validates the partition with internal cluster-quality indices,
auto-labels the clusters in business terms, and visualises the result
in 2-D via PCA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                              silhouette_score)
from sklearn.preprocessing import StandardScaler

from . import config
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt
import seaborn as sns

set_style()


def scale_features(features: pd.DataFrame, cols: list[str] = config.CLUSTER_FEATURES):
    """Standardise the clustering feature block (zero mean, unit variance)."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features[cols])
    return X_scaled, scaler


def select_k_and_fit(X_scaled: np.ndarray, k_range=range(2, 9), random_state: int = config.RANDOM_STATE):
    """Grid-search k by maximum silhouette score (cross-checked against the
    elbow curve), then fit the final KMeans model at the chosen k.

    Returns (kmeans, k_opt, inertias, silhouettes).
    """
    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, km.labels_))

    k_opt = list(k_range)[int(np.argmax(sils))]
    kmeans = KMeans(n_clusters=k_opt, random_state=random_state, n_init=10).fit(X_scaled)
    return kmeans, k_opt, inertias, sils


def plot_k_selection(k_range, inertias, sils, k_opt):
    """Side-by-side elbow (inertia) and silhouette curves used to justify k."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].plot(list(k_range), inertias, "o-", color="#2c3e50")
    ax[0].set_title("Elbow - Inertia vs k"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
    ax[1].plot(list(k_range), sils, "o-", color="#27ae60")
    ax[1].axvline(k_opt, color="#c0392b", linestyle="--", label=f"Chosen k = {k_opt}")
    ax[1].set_title("Silhouette vs k"); ax[1].set_xlabel("k"); ax[1].set_ylabel("Silhouette")
    ax[1].legend(); plt.tight_layout()
    save_fig(fig, "clustering_k_selection")
    return fig


def validate_clusters(X_scaled: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Three complementary internal cluster-quality indices."""
    return pd.DataFrame({
        "Metric": ["Silhouette (higher better)", "Davies-Bouldin (lower better)",
                   "Calinski-Harabasz (higher better)"],
        "Score": [round(silhouette_score(X_scaled, labels), 3),
                  round(davies_bouldin_score(X_scaled, labels), 3),
                  round(calinski_harabasz_score(X_scaled, labels), 1)],
    })


def profile_and_label_clusters(features: pd.DataFrame, cluster_features: list[str] = config.CLUSTER_FEATURES):
    """Compute per-cluster mean indicators and auto-name clusters from the
    ranking of tourist pressure and accident count (business-readable labels
    rather than opaque cluster IDs).
    """
    profile = features.groupby("Cluster")[cluster_features].mean().round(2)
    profile["n_cells"] = features["Cluster"].value_counts().sort_index().values

    press_rank = profile["Tourist_Pressure_Index"].rank()
    acc_rank = profile["Accidents"].rank()
    names = {}
    for cl in profile.index:
        p, a = press_rank[cl], acc_rank[cl]
        if p == press_rank.max():
            names[cl] = "High-pressure tourism hotspot"
        elif a == acc_rank.max():
            names[cl] = "Elevated-accident corridor"
        elif p == press_rank.min():
            names[cl] = "Low-volume / low-strain zone"
        else:
            names[cl] = "Moderate steady-flow zone"

    features["Cluster_Label"] = features["Cluster"].map(names)
    return profile, names


def plot_cluster_sizes(features: pd.DataFrame):
    fig = plt.figure(figsize=(9, 5))
    order = features["Cluster"].value_counts().sort_index().index
    sns.countplot(data=features, x="Cluster", hue="Cluster", order=order, palette="Set2", legend=False)
    plt.title("District-Months per Cluster")
    plt.xlabel("Cluster"); plt.ylabel("Number of district-months")
    plt.tight_layout()
    save_fig(fig, "cluster_sizes")
    return fig


def plot_pca_projection(X_scaled: np.ndarray, kmeans: KMeans, labels: np.ndarray,
                         random_state: int = config.RANDOM_STATE):
    """Project scaled features onto the first two principal components and
    colour by cluster, to visually confirm separation.
    """
    pca = PCA(n_components=2, random_state=random_state)
    pcs = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_

    fig = plt.figure(figsize=(10, 7))
    sc = plt.scatter(pcs[:, 0], pcs[:, 1], c=labels, cmap="Set2", s=45,
                      edgecolor="k", linewidth=0.3, alpha=0.85)
    centers = pca.transform(kmeans.cluster_centers_)
    plt.scatter(centers[:, 0], centers[:, 1], marker="X", s=260, c="black", label="Centroids")
    plt.title(f"PCA Projection of Clusters (PC1+PC2 = {evr.sum()*100:.1f}% variance)")
    plt.xlabel(f"PC1 ({evr[0]*100:.1f}%)"); plt.ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    plt.legend(*sc.legend_elements(), title="Cluster", loc="best")
    plt.tight_layout()
    save_fig(fig, "clustering")
    return fig, pca, evr
