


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
    def _get_q_values(
            self,
            observation: np.ndarray
        ) -> np.ndarray:

        # Convert the observation into a suitable dictionary key.
        key = tuple(observation)

        # Return the state's Q-values.
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.n_actions, dtype = np.float32)

        return self.q_table[key]

    # def _update_q_values(
    #         self,
    #         observation: np.ndarray,
    #         update: np.ndarray
    #     ) -> None:

    #     key = tuple(observation)

    #     self.q_table[key] = update
        

if __name__ == "__main__":
    obs_1 = np.array( [3, 3, 1], dtype = np.float32 )
    obs_2 = np.array( [4, 3, 2], dtype = np.float32 )
    obs_3 = np.array( [3, 3, 1], dtype = np.float32 )

    agent = TabularQAgent(n_actions = 8)

    print(agent.q_table)

    q_1 = agent._get_q_values(obs_1)

    print(f"Q-table after retrieving obs_1:\n{agent.q_table}")

    q_2 = agent._get_q_values(obs_2)

    print(f"Q-table after retrieving obs_2:\n{agent.q_table}")

    q_3 = agent._get_q_values(obs_3)
    
    print(f"Q-table after retrieving obs_3:\n{agent.q_table}")

    q_1[2] = 0.25

    print(f"Q-table after updating obs_1:\n{agent.q_table}")

    print(f"q_1 is q_3: {q_1 is q_3}")
    print(f"q_1 is q_2: {q_1 is q_2}")

    print(q_1[2])
    print(q_2[2])
    print(q_3[2])
