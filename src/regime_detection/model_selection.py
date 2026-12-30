import numpy as np
import pandas as pd
from regime_detection.hmm import HMM
import config.settings as parameters
from regime_detection.hmm_trainer import HMMTrainer


class ModelSelection:

    @staticmethod
    def compute_aic(trained_hmm: HMM, features: pd.DataFrame) -> float:
        """
        Compute the AIC criteria of given trained HMM
        :param trained_hmm:
        :param features:
        """
        p = trained_hmm.get_nb_free_parameters(features.shape[1])
        l = trained_hmm.model.score(features.to_numpy())
        return 2 * p - 2 * l

    @staticmethod
    def compute_bic(trained_hmm: HMM, features: pd.DataFrame) -> float:
        """
        Compute the BIC criteria of given trained HMM
        :param trained_hmm:
        :param features:
        """
        p = trained_hmm.get_nb_free_parameters(features.shape[1])
        l = trained_hmm.model.score(features.to_numpy())
        t = features.shape[0]
        return p * np.log(t) - 2 * l

    @staticmethod
    def compare_models(features: pd.DataFrame) -> pd.DataFrame:
        """
        Compare trained HMM models with given features based on the number of hidden states
        :param features:
        :return:
        """
        aics, bics, log_likelihoods, convergences, nb_iterations = [], [], [], [], []
        for k in parameters.STATES:
            trained_hmm = HMMTrainer(features=features, hmm=HMM(k, 100)).train()
            aics.append(ModelSelection.compute_aic(trained_hmm, features))
            bics.append(ModelSelection.compute_bic(trained_hmm, features))
            log_likelihoods.append(trained_hmm.model.score(features.to_numpy()))
            convergences.append(trained_hmm.model.monitor_.converged)
            nb_iterations.append(trained_hmm.model.monitor_.iter)

        df = pd.DataFrame({
            "K": parameters.STATES,
            "Log_Likelihood": log_likelihoods,
            "AIC": aics,
            "BIC": bics,
            "Converged": convergences,
            "Nb_Iterations": nb_iterations
        })
        return df





