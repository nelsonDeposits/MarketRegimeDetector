import config.settings as parameters
from data.data_loader import DataLoader
from features.feature_builder import build_features
from features.feature_scaler import FeatureScaler
from regime_detection.hmm import HMM
from regime_detection.hmm_trainer import HMMTrainer
from regime_detection.hmm_predictor import HMMPredictor
from regime_detection.hmm_filter import HMMFilter
from regime_detection.model_selection import ModelSelection

import numpy as np
import pandas as pd

K = 4

def prepare_trained_hmm():

    # Download market data
    data = DataLoader.download(
        parameters.TICKER,
        parameters.START_DATE,
        parameters.END_DATE
    )

    # Build and standardize features
    close_prices = data["Close"]

    X = FeatureScaler.standardize_features(
        build_features(close_prices)
    )

    # Initialize and train HMM
    hmm = HMM(nb_hidden_state=K, nb_iteration=100)

    trainer = HMMTrainer(
        features=X,
        hmm=hmm
    )

    trained_hmm = trainer.train()

    return X, trained_hmm


def test_hmm_trainer():

    X, trained_hmm = prepare_trained_hmm()

    # Check returned object type
    assert isinstance(trained_hmm, HMM)

    # Check that model parameters have been estimated
    assert hasattr(trained_hmm.model, "startprob_")
    assert hasattr(trained_hmm.model, "transmat_")
    assert hasattr(trained_hmm.model, "means_")
    assert hasattr(trained_hmm.model, "covars_")

    # Check parameter dimensions
    n_features = X.shape[1]

    assert trained_hmm.model.startprob_.shape == (K,)
    assert trained_hmm.model.transmat_.shape == (K, K)
    assert trained_hmm.model.means_.shape == (K, n_features)

def test_hmm_predictor():

    X, trained_hmm = prepare_trained_hmm()

    # Initialize HMM predictor
    predictor = HMMPredictor(
        features=X,
        trained_hmm=trained_hmm
    )

    # Predict hidden states
    probabilities, predicted_states = predictor.predict()

    # Expected dimensions
    T = X.shape[0]


    assert probabilities.shape == (T, K)
    assert predicted_states.shape == (T,)

    # Check probability bounds
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    # Probabilities must sum to 1 for each observation
    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )

    # Predicted states must correspond to maximum probabilities
    assert np.array_equal(
        predicted_states,
        np.argmax(probabilities, axis=1)
    )


def test_hmm_filter():

    # Download market data
    data = DataLoader.download(
        parameters.TICKER,
        parameters.START_DATE,
        parameters.END_DATE
    )

    # Build and standardize features
    close_prices = data["Close"]
    X = FeatureScaler.standardize_features(
        build_features(close_prices)
    )

    # Initialize and train HMM
    hmm = HMM(nb_hidden_state=K, nb_iteration=100)
    trainer = HMMTrainer(features=X, hmm=hmm)
    trained_hmm = trainer.train()

    # Apply HMM filter
    hmm_filter = HMMFilter(features=X, hmm=trained_hmm)
    filtered_proba, filtered_states = hmm_filter.filter()

    # Expected dimensions
    T = X.shape[0]


    assert filtered_proba.shape == (T, K)
    assert filtered_states.shape == (T,)

    # Probabilities must be between 0 and 1
    assert np.all(filtered_proba >= 0)
    assert np.all(filtered_proba <= 1)

    # Probabilities must sum to 1 for each observation
    assert np.allclose(filtered_proba.sum(axis=1), 1.0)

    # Predicted states must correspond to maximum probabilities
    assert np.array_equal(
        filtered_states,
        np.argmax(filtered_proba, axis=1)
    )



def test_compare_predictor_filter():

    # Prepare data and train HMM
    X, trained_hmm = prepare_trained_hmm()

    # Initialize predictor and filter
    predictor = HMMPredictor(
        features=X,
        trained_hmm=trained_hmm
    )

    hmm_filter = HMMFilter(
        features=X,
        hmm=trained_hmm
    )

    # Calculate probabilities and predicted states
    smoothed_proba, predicted_states = predictor.predict()
    filtered_proba, filtered_states = hmm_filter.filter()

    # Compare predicted states
    comparison = pd.DataFrame(
        {
            "Predicted_State": predicted_states,
            "Filtered_State": filtered_states,
            "Agreement": predicted_states == filtered_states
        },
        index=X.index
    )

    # Display comparison
    print("\nComparison between predicted and filtered states:")
    print(comparison)

    # Calculate agreement percentage
    agreement = comparison["Agreement"].mean() * 100

    print(f"\nAgreement: {agreement:.2f}%")

    # Number of disagreements
    disagreements = (~comparison["Agreement"]).sum()

    print(f"Number of disagreements: {disagreements}")


def test_model_selection():

    features = prepare_trained_hmm()[0]

    results = ModelSelection.compare_models(features)

    print("\nHMM Model Comparison:")
    print(results.to_string(index=False))

    # Vérification de la structure
    assert len(results) == len(parameters.STATES)
    assert list(results["K"]) == parameters.STATES

    # Vérification des critères
    assert results["AIC"].notna().all()
    assert results["BIC"].notna().all()
    assert results["Log_Likelihood"].notna().all()

    # Vérification de la convergence
    assert results["Converged"].dtype == bool
