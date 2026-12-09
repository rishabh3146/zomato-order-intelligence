import numpy as np
import pandas as pd

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.eta_final import (
    reproduce_final_eta_model
)

from src.eta_artifact import (
    save_eta_pipeline,
    load_eta_pipeline,
    verify_reloaded_predictions
)

from src.experiment_tracking import (
    PROJECT_ROOT
)


def main():

    pipeline, final_record = (
        reproduce_final_eta_model()
    )

    test = pd.read_csv(
        PROJECT_ROOT / "data" / "test.csv"
    )

    X_test = test.drop(
        columns=["delivery_time_min"]
    )

    y_test = test["delivery_time_min"]

    predictions = pipeline.predict(X_test)

    assert np.isclose(
        root_mean_squared_error(
            y_test,
            predictions
        ),
        final_record["test_rmse"]
    )

    assert np.isclose(
        mean_absolute_error(
            y_test,
            predictions
        ),
        final_record["test_mae"]
    )

    assert np.isclose(
        r2_score(
            y_test,
            predictions
        ),
        final_record["test_r2"]
    )

    print(
        "\nReproduced model matches all "
        "FINAL evaluation metrics."
    )

    model_hash = save_eta_pipeline(
        pipeline
    )

    loaded_pipeline = load_eta_pipeline()

    comparison = verify_reloaded_predictions(
        pipeline,
        loaded_pipeline,
        test
    )

    print("\nETA artefact verification completed.")


if __name__ == "__main__":
    main()