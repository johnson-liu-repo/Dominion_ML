


import numpy as np



class TabularQAgent:
    def __init__(
            self,
            n_actions: int
        ) -> None:
        
        self.n_actions = n_actions

        # Empty dictionary for dynamic memory allocation when adding visited states.
        self.q_table = {}


    # -----------------------------------------------------------------
    def _get_q_values(self, observation: np.ndarray) -> np.ndarray:
        # Convert the observation into a suitable dictionary key.
        key = tuple(observation)

        # Return the state's Q-values.
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.n_actions, dtype = np.float32)

        return self.q_table[key]
            

        

