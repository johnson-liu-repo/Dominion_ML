


import numpy as np



class TabularQAgent:
    def __init__(
            self,
            n_actions: int
        ) -> None:
        """

        """
        
        self.n_actions = n_actions

        # Empty dictionary for dynamic memory allocation when adding visited states.
        self.q_table = {}


    # -----------------------------------------------------------------
    def _get_q_values(
            self,
            observation: np.ndarray
        ) -> np.ndarray:
        """

        """

        # Convert the observation into a suitable dictionary key.
        key = tuple(observation)

        # Return the state's Q-values.
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.n_actions, dtype = np.float32)

        return self.q_table[key]


    def _explore(
            self,
            action_mask: np.ndarray
        ) -> int:
        """

        """

        # Extract the legal action IDs.
        valid_action_indices = np.flatnonzero(action_mask)

        # Randomly select one of those IDs.
        random_choice_index = np.random.choice(valid_action_indices)

        # Return the selected action as an integer.
        return int(random_choice_index)
        

if __name__ == "__main__":

    agent = TabularQAgent(n_actions=8)

    action_mask = np.array(
            [True, True, True, False,
            True, False, False, True],
            dtype=np.bool_
        )

    action_counts = np.zeros(8, dtype = np.int32)

    for _ in range(10_000):
        selected_action_index = agent._explore(action_mask)

        action_counts[selected_action_index] += 1

        assert action_mask[selected_action_index]

    print(action_counts)

    action_mask = np.array(
        [True, False, False, False,
        False, False, False, False],
        dtype=np.bool_
    )

    action_counts = np.zeros(8, dtype = np.int32)

    for _ in range(10_000):
        selected_action_index = agent._explore(action_mask)

        action_counts[selected_action_index] += 1

        assert action_mask[selected_action_index]

    print(action_counts)