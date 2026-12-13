import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


def prepare_customer_data(customers):
    """Validate and standardise customer behavioural features."""

    features = customers[CUSTOMER_FEATURES].copy()

    if customers["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Missing or invalid customer features.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    return X_scaled, scaler


def dunn_index(distances, labels):
    """Calculate Dunn index using exact pairwise distances."""

    clusters = [
        np.flatnonzero(labels == label)
        for label in np.unique(labels)
    ]

    if len(clusters) < 2:
        raise ValueError("Dunn index requires at least two clusters.")

    max_diameter = max(
        distances[np.ix_(cluster, cluster)].max()
        for cluster in clusters
    )

    min_separation = min(
        distances[np.ix_(clusters[i], clusters[j])].min()
        for i in range(len(clusters))
        for j in range(i + 1, len(clusters))
    )

    if max_diameter == 0:
        raise ValueError("Maximum cluster diameter is zero.")

    return float(min_separation / max_diameter)


def evaluate_kmeans(X_scaled):
    """Evaluate K-Means for K=2 through K=7."""

    distances = cdist(
        X_scaled,
        X_scaled,
        metric="euclidean",
    )

    results = []
    models = {}

    for k in range(2, 8):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42,
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "k": k,
            "wcss": float(model.inertia_),
            "dunn_index": dunn_index(distances, labels),
        })

        models[k] = model

    return pd.DataFrame(results), models

def profile_clusters(customers, labels):
    """Summarise clusters using original behavioural features."""

    profiled = customers[CUSTOMER_FEATURES].copy()
    profiled["cluster"] = labels

    grouped = profiled.groupby("cluster")

    profiles = grouped[CUSTOMER_FEATURES].mean()

    profiles.insert(
        0,
        "customer_count",
        grouped.size(),
    )

    return profiles.reset_index()


def analyse_pca(X_scaled, model):
    """Calculate PCA variance and projected cluster centroids."""

    pca = PCA(n_components=X_scaled.shape[1])

    pca.fit(X_scaled)

    variance_ratios = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(variance_ratios)

    components_95 = int(
        np.searchsorted(cumulative_variance, 0.95) + 1
    )

    variance_summary = pd.DataFrame({
        "component": [
            f"PC{i + 1}"
            for i in range(len(variance_ratios))
        ],
        "explained_variance_ratio": variance_ratios,
        "cumulative_variance": cumulative_variance,
    })

    projected_centroids = pca.transform(
        model.cluster_centers_
    )

    centroid_summary = pd.DataFrame({
        "cluster": np.arange(model.n_clusters),
        "PC1": projected_centroids[:, 0],
        "PC2": projected_centroids[:, 1],
    })

    return variance_summary, components_95, centroid_summary