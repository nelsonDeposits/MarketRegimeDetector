from hmmlearn.hmm import GaussianHMM

class HMM:

    def __init__(self, 
                 nb_hidden_state: int, 
                 nb_iteration: int):
        self.model = GaussianHMM(n_components=nb_hidden_state,
                                 covariance_type="full",
                                 n_iter=nb_iteration,
                                 random_state=42)
        self.nb_states = nb_hidden_state

    def get_nb_free_parameters(self, d: int) -> int:
        k = self.nb_states

        if k <= 0 or d <= 0:
            raise ValueError("The number of states and features must be positive.")

        nb_initial_parameters = k - 1
        nb_transition_parameters = k * (k - 1)
        nb_mean_parameters = k * d
        nb_covariance_parameters = k * d * (d + 1) // 2

        return (
                nb_initial_parameters
                + nb_transition_parameters
                + nb_mean_parameters
                + nb_covariance_parameters
        )

