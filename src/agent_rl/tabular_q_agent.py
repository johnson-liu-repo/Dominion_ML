


import numpy as np



class TabularQAgent:
    def __init__(
            self,
            rng,
            n_actions: int
        ) -> None:
        """

        """

        self.rng = rng
        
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


    # -----------------------------------------------------------------
    def _explore(
            self,
            action_mask: np.ndarray
        ) -> int:
        """

        """

        # Extract the legal action IDs.
        valid_action_indices = np.flatnonzero(action_mask)

        # Randomly select one of those IDs.
        random_choice_index = self.rng.choice(valid_action_indices)

        # Return the selected action as an integer.
        return int(random_choice_index)


    # -----------------------------------------------------------------
    def _exploit(
            self,
            action_mask: np.ndarray,
            observation: np.ndarray
        ) -> int:
        """

        """

        # Retrieve the state's Q-values.
        q_values = self._get_q_values(observation)

        # Extract the legal action IDs.
        valid_action_indices = np.flatnonzero(action_mask)

        # And their corresponding q-values.
        valid_qs = q_values[valid_action_indices]

        # Determine the action with the highest legal Q-value, while breaking ties with a random choice.
        best_valid_position = self.rng.choice(
                np.flatnonzero( valid_qs == valid_qs.max() )
            )

        chosen_action = int( valid_action_indices[best_valid_position] )

        return chosen_action


    # -----------------------------------------------------------------
    def select_action(
            self,
            action_mask: np.ndarray,
            observation: np.ndarray,
            epsilon: float
        ) -> int:
        """

        """

        rand_num = self.rng.random()

        selected_action_index = ( self._explore(action_mask)
                                  if rand_num <= epsilon
                                  else self._exploit(action_mask, observation)
                                )


        return selected_action_index
        

if __name__ == "__main__":

    rng = np.random.default_rng()

    agent = TabularQAgent(rng, n_actions = 8)

    action_mask = np.array(
            [True, True, True, False,
            True, False, False, True],
            dtype=np.bool_
        )

    action_counts = np.zeros(8, dtype = np.int32)

    observation = np.array([4, 3, 1])

    q_values = agent._get_q_values(observation)

    q_values[:] = [0, 0.5, 3, 5,
                   3, 2, 8, -1]

    epsilons = [0.0, 1.0, 0.2]

    for epsilon in epsilons:
        for _ in range(10_000):
            # selected_action_index = agent._explore(action_mask)

            # selected_action_index = agent._exploit(action_mask, observation)

            selected_action_index = agent.select_action(action_mask, observation, epsilon)

            action_counts[selected_action_index] += 1

            assert action_mask[selected_action_index]

        print(f"epsilon {epsilon} action counts: {action_counts}")