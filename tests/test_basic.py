from src.data_generator import generate_registration_data
from src.model import FederatedConfig, FederatedLogisticRegression
from src.preprocessing import FEATURE_COLUMNS, make_train_test_split


def test_data_generator_shape():
    df = generate_registration_data(n_samples=200, n_clients=4, seed=7)
    assert len(df) == 200
    assert set(FEATURE_COLUMNS).issubset(df.columns)
    assert "fraud" in df.columns
    assert "client_id" in df.columns


def test_preprocessing_split():
    df = generate_registration_data(n_samples=200, n_clients=4, seed=7)
    split = make_train_test_split(df, test_size=0.2, seed=7)
    assert split.X_train.shape[1] == len(FEATURE_COLUMNS)
    assert split.X_test.shape[1] == len(FEATURE_COLUMNS)


def test_federated_model_predicts_probability():
    df = generate_registration_data(n_samples=300, n_clients=3, seed=9)
    split = make_train_test_split(df, test_size=0.2, seed=9)
    model = FederatedLogisticRegression(
        n_features=split.X_train.shape[1],
        config=FederatedConfig(rounds=2, local_steps=2, noise_std=0.0, seed=9),
    )
    model.fit(split.X_train, split.y_train, split.train_clients)
    proba = model.predict_proba(split.X_test)
    assert proba.shape == (len(split.X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
