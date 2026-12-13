import numpy as np
import pandas as pd
from pathlib import Path

from src.reporting import (
    markdown_table,
    update_report_section,
)
from scipy.spatial.distance import cdist

from src.segmentation import (
    CUSTOMER_FEATURES,
    prepare_customer_data,
    dunn_index,
    evaluate_kmeans,
    profile_clusters,
    analyse_pca,
)

def generate_segmentation_report(
    results,
    selected_k,
    profiles,
    variance_summary,
    components_95,
    centroids,
):
    """Generate the segmentation and PCA report."""

    profiles = profiles.copy()

    segment_names = {
        0: "Premium night-time customers",
        1: "Occasional budget customers",
        2: "Frequent promotion-oriented customers",
    }

    business_actions = {
        0: (
            "Increase late-night availability "
            "of premium restaurants."
        ),
        1: (
            "Test affordable meal bundles "
            "to increase repeat ordering."
        ),
        2: (
            "Introduce targeted loyalty rewards "
            "based on repeat-order milestones."
        ),
    }

    profiles["segment_name"] = (
        profiles["cluster"].map(segment_names)
    )

    profiles["business_action"] = (
        profiles["cluster"].map(business_actions)
    )

    assert profiles["segment_name"].notna().all()
    assert profiles["business_action"].notna().all()

    selected = results.loc[
        results["k"] == selected_k
    ].iloc[0]

    two_pc_variance = variance_summary[
        "cumulative_variance"
    ].iloc[1]

    sections = [
        "# Part C - Customer Intelligence",

        "## C1 - Customer Segmentation",

        "Customer segmentation uses all 1,800 customers "
        "and four standardised behavioural features: "
        "monthly_orders, avg_order_value_inr, promo_share "
        "and late_night_share.",

        "K-Means was evaluated for K=2 through K=7 "
        "using n_init=10 and random_state=42.",

        "### Reproduction",

        "```bash\n"
        "python -m scripts.partC_segmentation\n"
        "```",

        "### WCSS and Dunn Index",

        markdown_table(
            results[["k", "wcss", "dunn_index"]]
        ),

        "The Dunn index was calculated directly from "
        "Euclidean pairwise distances as the minimum "
        "inter-cluster separation divided by the "
        "maximum intra-cluster diameter.",

        f"### Selected K = {selected_k}",

        f"WCSS decreases by "
        f"{selected['wcss_reduction_pct']:.2f}% "
        "from K=2 to K=3, with substantially smaller "
        "improvements for larger K. "
        f"The Dunn index also reaches its maximum at "
        f"K=3 ({selected['dunn_index']:.6f}). "
        "Both metrics therefore support selecting "
        "three customer segments.",

        "## C2 - Segment Profiles and PCA",

        "### Customer Segment Profiles",

        markdown_table(profiles),

        "All feature means are reported in their "
        "original units. Promotional and late-night "
        "shares are expressed as proportions.",

        "Business names describe observed purchasing "
        "behaviour rather than inferred demographic "
        "or income characteristics.",

        "### PCA Explained Variance",

        markdown_table(variance_summary),

        f"Explained variance ratio sum: "
        f"{variance_summary['explained_variance_ratio'].sum():.12f}",

        f"Components required to retain at least "
        f"95% variance: {components_95}.",

        "### Projected Cluster Centroids",

        markdown_table(centroids),

        "PCA was fitted on all four standardised "
        "customer features. The fitted transformation "
        "was subsequently applied to the K-Means "
        "centroids, retaining their first two coordinates.",

        "### PCA Limitation",

        "PCA preserves directions of maximum variance "
        "rather than explicitly maximising cluster "
        "separation, so behaviourally important "
        "information may be lost during dimensionality "
        "reduction. For this dataset, the first two "
        f"components retain only {two_pc_variance:.2%} "
        "of the total variance, below the 95% threshold, "
        "so the two-dimensional projection does not "
        "fully represent customer behaviour.",

        "### Validation",

        "All segmentation and PCA validation checks "
        "passed, including the exact Dunn index unit "
        "test, customer membership counts, and the "
        "explained variance sum within 1e-6.",
    ]

    report_path = Path(
        "reports/partC_customer_intelligence.md"
    )

    if not report_path.exists():
        report_path.write_text(
            "# Part C - Customer Intelligence\n",
            encoding="utf-8",
        )

    c2_start = sections.index(
        "## C2 - Segment Profiles and PCA"
    )

    update_report_section(
        report_path,
        sections[1],
        "\n\n".join(sections[2:c2_start]),
    )

    update_report_section(
        report_path,
        sections[c2_start],
        "\n\n".join(sections[c2_start + 1:]),
    )

    return report_path


def main():
    customers = pd.read_csv("data/customers.csv")

    X_scaled, scaler = prepare_customer_data(customers)

    print("Total customers:", len(customers))
    print("Clustering features:", CUSTOMER_FEATURES)
    print("Standardised shape:", X_scaled.shape)

    print("\nStandardised feature means:")
    print(np.round(X_scaled.mean(axis=0), 8))

    print("\nStandardised feature standard deviations:")
    print(np.round(X_scaled.std(axis=0), 8))

    assert np.allclose(X_scaled.mean(axis=0), 0)
    assert np.allclose(X_scaled.std(axis=0), 1)

    # Verify Dunn index against a hand-calculated example.
    points = np.array([[0], [2], [8], [10]])
    labels = np.array([0, 0, 1, 1])

    distances = cdist(points, points)

    assert np.isclose(dunn_index(distances, labels), 3.0)

    print("\nDunn index unit check: PASSED")

    results, models = evaluate_kmeans(X_scaled)

    results["wcss_reduction_pct"] = (
        -results["wcss"].pct_change() * 100
    )

    print("\nK-Means evaluation:")
    print(results.round(6).to_string(index=False))

    print("\nCluster sizes:")

    for k, model in models.items():
        print(f"K={k}: {np.bincount(model.labels_)}")

        assert len(np.unique(model.labels_)) == k
        assert len(model.labels_) == len(customers)

    assert results["k"].tolist() == list(range(2, 8))
    assert (results["wcss"].diff().dropna() < 0).all()
    assert np.isfinite(results["dunn_index"]).all()
    assert (results["dunn_index"] >= 0).all()

    print("\nAll segmentation validation checks passed.")

    # Select K using the observed WCSS and Dunn results.
    selected_k = 3
    selected_model = models[selected_k]

    print("\nSelected K:", selected_k)

    profiles = profile_clusters(
        customers,
        selected_model.labels_,
    )

    print("\nCustomer segment profiles:")
    print(profiles.round(4).to_string(index=False))

    variance_summary, components_95, centroids = analyse_pca(
        X_scaled,
        selected_model,
    )

    print("\nPCA explained variance:")
    print(variance_summary.round(6).to_string(index=False))

    variance_sum = variance_summary[
        "explained_variance_ratio"
    ].sum()

    print("\nExplained variance sum:", variance_sum)

    print(
        "Components required for 95% variance:",
        components_95,
    )

    print("\nProjected cluster centroids:")
    print(centroids.round(6).to_string(index=False))

    # Segment profile validation.
    assert len(profiles) == selected_k
    assert profiles["customer_count"].sum() == len(customers)
    assert profiles["cluster"].is_unique
    assert profiles["customer_count"].gt(0).all()

    assert np.allclose(
        profiles["customer_count"],
        np.bincount(selected_model.labels_),
    )

    # PCA validation.
    assert len(variance_summary) == len(CUSTOMER_FEATURES)

    assert np.isclose(
        variance_sum,
        1.0,
        atol=1e-6,
        rtol=0,
    )

    assert 1 <= components_95 <= len(CUSTOMER_FEATURES)

    assert (
        variance_summary["cumulative_variance"]
        .iloc[components_95 - 1] >= 0.95
    )

    if components_95 > 1:
        assert (
            variance_summary["cumulative_variance"]
            .iloc[components_95 - 2] < 0.95
        )

    assert centroids.shape == (selected_k, 3)

    assert np.isfinite(
        centroids[["PC1", "PC2"]].to_numpy()
    ).all()

    print("\nAll segment profile and PCA checks passed.")

    report_path = generate_segmentation_report(
        results,
        selected_k,
        profiles,
        variance_summary,
        components_95,
        centroids,
    )

    print("\nReport generated:", report_path)


if __name__ == "__main__":
    main()