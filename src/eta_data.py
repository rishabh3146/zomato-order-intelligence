from sklearn.model_selection import train_test_split


def get_eta_validation_split(train):

    eta_fit, eta_val = train_test_split(
        train,
        test_size=0.2,
        random_state=42
    )

    assert len(eta_fit) + len(eta_val) == len(train)

    assert set(eta_fit["order_id"]).isdisjoint(
        set(eta_val["order_id"])
    )

    return eta_fit, eta_val