import numpy as np
import pandas as pd

from src.eta_final import (
    reproduce_final_eta_model
)

from src.eta_residuals import (
    analyse_eta_residuals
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

    predictions = pipeline.predict(X_test)

    (
        overall_summary,
        city_summary,
        distance_summary,
        missing_summary,
        residual_data
    ) = analyse_eta_residuals(
        test,
        predictions
    )

    assert np.isclose(
        overall_summary["rmse"],
        final_record["test_rmse"]
    )

    assert np.isclose(
        overall_summary["mae"],
        final_record["test_mae"]
    )

    print(
        "\nResidual metrics match the existing "
        "FINAL experiment record."
    )


if __name__ == "__main__":
    main()