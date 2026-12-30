import pandas as pd
import numpy as np
from regime_detection.hmm import HMM


class HMMFilter:

    def __init__(self, features: pd.DataFrame, hmm: HMM):
        self.hmm = hmm
        self.features = features

    def compute_emission_prob(self, t: int, i: int):
        """
        Compute the emission probability for a given date and state.
        P(X_t | S_t = i)
        """
        sigma_i = self.hmm.model.covars_[i]
        mu_i = self.hmm.model.means_[i]
        feature_t = self.features.iloc[t].to_numpy()

        a = 2 * np.pi * np.sqrt(np.abs(np.linalg.det(sigma_i)))
        b = -((feature_t - mu_i) @ (np.linalg.inv(sigma_i)) @ (feature_t - mu_i))/2
        return np.exp(b)/a

    def compute_prediction_prob(self, t: int, j: int, filtered_prob: np.ndarray):
        """
        Compute the prediction probability for a given date and state.
        :param t: date
        :param j: state
        :param filtered_prob:
        :return: delta_t_j
        """
        last_filtered_prob = filtered_prob[t-1]
        transition_to_j = self.hmm.model.transmat_[:,j]
        return np.dot(last_filtered_prob, transition_to_j)


    def filter(self):
        K = self.hmm.nb_states # nb_states
        T = self.features.shape[0] # nb_observations
        filtered_proba = np.zeros((T, K)) # filtered_probabilities

        #Initialisation
        start_prob = self.hmm.model.startprob_
        denominator_0 = np.dot([self.compute_emission_prob(0, k) for k in range(K)], start_prob)
        for j in range(K):
            filtered_proba[0][j] = (self.compute_emission_prob(0, j) * start_prob[j]) / denominator_0

        #Recurrency
        for t in range(1, T):
            denominator_t = sum([self.compute_emission_prob(t, k) * self.compute_prediction_prob(t, k, filtered_proba) for k in range(K)])
            for j in range(K):
                delta_t_j = self.compute_prediction_prob(t, j, filtered_proba)
                density_t_j = self.compute_emission_prob(t, j)
                filtered_proba[t][j] = (delta_t_j * density_t_j)/denominator_t

        filtered_states = np.argmax(filtered_proba, axis=1)
        return filtered_proba, filtered_states




