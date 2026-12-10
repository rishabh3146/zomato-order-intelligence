from sklearn.linear_model import LogisticRegression

from src.preprocessing import build_model_pipeline


TARGET = "cancelled"

RANDOM_STATE = 42

PROHIBITED_FEATURES = [
    "cancelled",
    "refund_issued",
    "delivery_time_min"
]


def prepare_classification_data(df):

    y = df[TARGET].copy()

    X = df.drop(
        columns=PROHIBITED_FEATURES
    )

    assert y.notna().all()

    assert set(y.unique()) == {0, 1}

    assert all(
        column not in X.columns
        for column in PROHIBITED_FEATURES
    )

    assert len(X) == len(y)

    return X, y


def build_cancel_pipeline(
    model,
    linear_family=True
):

    return build_model_pipeline(
        model=model,
        linear_family=linear_family
    )


def build_logistic_models():

    models = {
        "Default Logistic Regression":
            LogisticRegression(),

        "Balanced Logistic Regression":
            LogisticRegression(
                class_weight="balanced"
            )
    }

    return {
        name: build_cancel_pipeline(model)
        for name, model in models.items()
    }