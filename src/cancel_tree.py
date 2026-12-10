import numpy as np
import pandas as pd

from sklearn.tree import (
    DecisionTreeClassifier,
    export_text
)

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import average_precision_score

from src.cancel_models import (
    RANDOM_STATE,
    prepare_classification_data,
    build_cancel_pipeline
)

from src.cancel_cv import build_cv_folds

from src.frequency_transformer import (
    RestaurantFrequencyTransformer
)

def build_unrestricted_tree():

    model = DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE
    )

    return build_cancel_pipeline(
        model=model,
        linear_family=False
    )

def build_pruned_tree(
    max_depth,
    min_samples_leaf
):

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_STATE
    )

    return build_cancel_pipeline(
        model=model,
        linear_family=False
    )

def tune_pruned_tree(X_train, y_train):

    pipeline = build_unrestricted_tree()

    param_grid = {

        "model__max_depth": [
            2, 3, 4, 5, 6, 8
        ],

        "model__min_samples_leaf": [
            10, 25, 50
        ]
    }

    folds = build_cv_folds(
        X_train,
        y_train
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="average_precision",
        cv=folds,
        n_jobs=1,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    search.fit(
        X_train,
        y_train
    )

    results = pd.DataFrame(
        search.cv_results_
    )

    columns = [
        "param_model__max_depth",
        "param_model__min_samples_leaf",
        "mean_train_score",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]

    results = (
        results[columns]
        .sort_values("rank_test_score")
        .reset_index(drop=True)
    )

    print("\nPruning Search Results")
    print("=" * 60)

    print(
        results.round(4).to_string(
            index=False
        )
    )

    print("\nBest pruning parameters:")
    print(search.best_params_)

    print(
        f"Best mean CV AP: "
        f"{search.best_score_:.4f}"
    )

    return search, results

def validate_root_gini(pipeline, y_train):

    total = len(y_train)

    negative_count = int(
        (y_train == 0).sum()
    )

    positive_count = int(
        (y_train == 1).sum()
    )

    p_negative = negative_count / total

    p_positive = positive_count / total

    manual_gini = 1 - (
        p_negative ** 2 +
        p_positive ** 2
    )

    tree = pipeline.named_steps["model"]

    library_gini = tree.tree_.impurity[0]

    difference = abs(
        manual_gini - library_gini
    )

    print("\nRoot Gini Impurity Verification")
    print("=" * 45)

    print("Negative samples:", negative_count)

    print("Positive samples:", positive_count)

    print(
        f"Manual Gini: {manual_gini:.12f}"
    )

    print(
        f"Library Gini: {library_gini:.12f}"
    )

    print(
        f"Absolute difference: {difference:.12e}"
    )

    assert difference <= 1e-9, (
        "Root Gini impurity mismatch"
    )

    assert tree.tree_.n_node_samples[0] == total

    print("Root Gini impurity assertion passed.")

    return manual_gini

def evaluate_tree(
    name,
    pipeline,
    X_train,
    y_train,
    X_test,
    y_test
):

    assert list(pipeline.classes_) == [0, 1]

    train_probabilities = (
        pipeline.predict_proba(X_train)[:, 1]
    )

    test_probabilities = (
        pipeline.predict_proba(X_test)[:, 1]
    )

    train_ap = average_precision_score(
        y_train,
        train_probabilities
    )

    test_ap = average_precision_score(
        y_test,
        test_probabilities
    )

    ap_gap = train_ap - test_ap

    tree = pipeline.named_steps["model"]

    result = {
        "model": name,
        "depth": tree.get_depth(),
        "leaves": tree.get_n_leaves(),
        "nodes": tree.tree_.node_count,
        "train_ap": train_ap,
        "test_ap": test_ap,
        "ap_gap": ap_gap
    }

    assert len(train_probabilities) == len(y_train)
    assert len(test_probabilities) == len(y_test)

    assert np.isfinite(train_probabilities).all()
    assert np.isfinite(test_probabilities).all()

    print(f"\n{name}")
    print("=" * 45)

    print("Tree depth:", result["depth"])
    print("Number of leaves:", result["leaves"])
    print("Number of nodes:", result["nodes"])

    print(f"Training AP: {train_ap:.4f}")
    print(f"Testing AP: {test_ap:.4f}")
    print(f"Train-test AP gap: {ap_gap:.4f}")

    return result


def print_tree_rules(pipeline):

    preprocessor = (
        pipeline.named_steps["preprocessor"]
    )

    tree = pipeline.named_steps["model"]

    feature_names = (
        preprocessor
        .get_feature_names_out()
        .tolist()
    )

    assert len(feature_names) == (
        tree.n_features_in_
    )

    rules = export_text(
        tree,
        feature_names=feature_names,
        max_depth=3,
        decimals=3,
        show_weights=True
    )

    print("\nPruned Tree Decision Rules")
    print("=" * 60)

    print(rules)

    print("Tree rule extraction passed.")

    return rules