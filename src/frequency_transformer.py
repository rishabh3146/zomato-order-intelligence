from sklearn.preprocessing import FunctionTransformer

from src.features import build_features


class RestaurantFrequencyTransformer(FunctionTransformer):

    def __init__(self):

        super().__init__(
            func=build_features,
            validate=False
        )

    def fit(self, X, y=None):

        self.freq_counts_ = (
            X["restaurant_id"]
            .value_counts()
            .to_dict()
        )

        self.kw_args = {
            "freq_counts": self.freq_counts_
        }

        return super().fit(X, y)