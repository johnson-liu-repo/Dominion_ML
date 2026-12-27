'''
Simple starting environment.
python3.14.7
gymnasium-1.4.0
'''


import gymnasium as gym
from gymnasium import spaces
import numpy as np



from pyminion_master.pyminion.game import Game
from pyminion_master.pyminion.core import Card



class DominionBuyEnv(gym.Env):
    def __init__(
            self,
            player,
            max_turns: int = 100
        ) -> None:

        super().__init__()

        # -----------------------------------------------------------------
        self.action_map = {
            0: None,
            1: "Copper",
            2: "Silver",
            3: "Gold",
            4: "Estate",
            5: "Duchy",
            6: "Province",
            7: "Curse",
        }

        # -----------------------------------------------------------------
        # self.action_space = spaces.Discrete(8)
        self.action_space: spaces.Discrete = spaces.Discrete(8)

        # -----------------------------------------------------------------
        self.observation_space = spaces.Box(
            low = -np.inf,
            high = np.inf,
            shape = (3,),
            dtype = np.float32
        )

        # -----------------------------------------------------------------
        self.player = player

        # -----------------------------------------------------------------
        self.max_turns = max_turns
        self.steps_taken = 0

        # -----------------------------------------------------------------


    # -----------------------------------------------------------------
    def _get_obs(self):
        '''
        Return observation of environment 
        (player money, total sum of victory points in full deck, turn number).
        '''
        money = self.player.state.money
        victory_points = self.player.get_victory_points()
        turns = self.player.turns

        observation = np.array(
            [ money, victory_points, turns ],
              dtype = np.float32
        )

        return observation


    # -----------------------------------------------------------------
    def _get_action_card(self, action: int) -> Card | None:
        '''
        Return the Card object of the specific card chosen with {action}.
        '''

        # Check whether the action is in the action space.
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action} not in action space.")

        # Handle Action 0 (Pass) by returning None.
        if action == 0:
            return None

        # Retrieve the corresponding card name.
        card_name = self.action_map[action]

        # Find and return the corresponding Card object from the available supply cards.
        for card in self.game.supply.available_cards():
            if card.name == card_name:
                return card

        # Raise ValueError if the card is unavailable.
        raise ValueError("Selected card is not available.")


    # -----------------------------------------------------------------
    def _is_action_legal(self, action: int) -> bool:
        '''
        Check to see if an action is a legal move.

        Passing is always legal.

        Illegal actions include
            1. Trying to buy when the player has no more buys.
            2. Trying to buy when the player does not have the required money.
        '''

        # Retrieve the Card object.
        try:
            card = self._get_action_card(action)
        except ValueError:
            return False
        
        if card is None:
            return True

        # Check whether the player has remaining buys.
        if self.player.state.buys < 1:
            return False

        # Check whether the player can afford the card.
        cost = card.get_cost(self.player, self.game)
        player_money = self.player.state.money

        return cost.money <= player_money


    def _get_action_mask(self) -> np.ndarray:
        '''
        Return a Boolean array indicating which actions are currently legal.
        '''

        n = self.action_space.n

        mask = np.zeros(n, dtype = np.bool)

        for i in range(n):
            mask[i] = self._is_action_legal(i)

        return mask



    # -----------------------------------------------------------------
    def _execute_purchase(self, action: int) -> None:
        '''
        Translate agent action into buying a card from the board.
        '''

        # Retrieve the Card object using self._get_action_card().
        card = self._get_action_card(action)

        # If the returned object is None, return without purchasing anything.
        if card is None:
            return

        # Execute the purchase using Pyminion's Player.buy() method.
        self.player.buy(card, self.game)


    # -----------------------------------------------------------------
    def _advance_turn(self) -> None:
        '''
        Buy phase end, Cleanup, end turn, check if game is over, start 
        the next turn, Action phase, Treasure phase.
        '''

        # Trigger Buy phase end effects.
        self.game.effect_registry.on_buy_phase_end(self.player, self.game)

        # Execute the Cleanup phase.
        self.player.start_cleanup_phase(self.game)

        # End the current turn.
        self.player.end_turn(self.game)

        # Reset the game's card cost reduction.
        # self.game.card_cost_reduction = 0

        # Check whether the game is over.
        # If so, return without starting another turn.
        if self.game.is_over():
            return

        # Start the next turn.
        self.player.start_turn(self.game, is_extra_turn = False)

        # Execute the Action phase.
        self.player.start_action_phase(self.game)

        # Execute the Treasure phase.
        self.player.start_treasure_phase(self.game)



    # -----------------------------------------------------------------
    def reset(self, *, seed = None, options = None):
        '''
        Reset the environment for the agent to play a new match.
        '''

        super().reset(seed = seed)

        # Reset the turn counter.
        self.steps_taken = 0

        # Create a new Game object.
        self.game = Game(
            players = [self.player],
            expansions = [],
            random_order = False
        )

        # Initialize the game.
        self.game.start()

        # Start the player's first turn.
        self.player.start_turn(self.game)

        # Execute the Action phase.
        self.player.start_action_phase(self.game)

        # Execute the Treasure phase.
        self.player.start_treasure_phase(self.game)

        # Retrieve the observation.
        observation = self._get_obs()
        info = {}

        # Return observation and info.
        return observation, info


    # -----------------------------------------------------------------
    def step(self, action: int):
        '''
        Take a step in the reinforcement learning algorithm.
        '''

        # Record the player's initial victory points.
        old_victory_points = self.player.get_victory_points()


        # Determine whether the action is legal.
        is_legal = self._is_action_legal(action)

        # If legal, execute the purchase and assign a reward of 0.0.
        # Otherwise, skip the purchase.
        if is_legal:
            self._execute_purchase(action)

        # Advance the turn.
        self._advance_turn()

        # Record the player's updated victory points.
        new_victory_points = self.player.get_victory_points()

        # Calculate the reward.
        # Legal action: change in victory points.
        # Illegal action: -1.0.
        if is_legal:
            reward = new_victory_points - old_victory_points
        else:
            reward = -1.0

        # Retrieve updated observation.
        observation = self._get_obs()

        # Check if the game is over.
        terminated = self.game.is_over()

        # Increment the turn counter.
        self.steps_taken += 1

        # Tell the algorithm to stop the current episode if the game runs for too long.
        truncated = (
            self.steps_taken >= self.max_turns
            and not terminated
        )
    
        info = {}

        # Return Gymnasium's five outputs.
        return observation, reward, terminated, truncated, info


    # -----------------------------------------------------------------



if __name__ == "__main__":

    from typing import cast

    from pyminion_master.pyminion.player import Player

    from pyminion_master.pyminion.decider import Decider
    from src.agent_rl.basic_decider import BasicDecider

    from gymnasium.utils.env_checker import check_env


    decider = BasicDecider()

    player = Player(
        decider = cast(Decider, decider),
        player_id = "rl_agent"
    )

    max_turns = 30

    env = DominionBuyEnv(player, max_turns)
    check_env(env, skip_render_check=True)

    # for episode in range(1):

    #     observation, info = env.reset()

    #     terminated = False
    #     truncated = False
    #     total_reward = 0.0

    #     initial_victory_points = env.player.get_victory_points()

    #     # print(f"Episode {episode} ...")

    #     initial_provinces = env.game.supply.pile_length("Province")
    #     print(f"Starting number of Provinces: {initial_provinces}")

    #     while not (terminated or truncated):

    #         '''
    #         # Retrieve the action mask.
    #         mask = env._get_action_mask()

    #         # Extract legal action IDs.
    #         legal_actions = np.flatnonzero(mask)

    #         # Randomly select a legal action.
    #         action = int(np.random.choice(legal_actions))

    #         # Execute env.step(action).
    #         observation, reward, terminated, truncated, info = env.step(action)
    #         assert env.observation_space.contains(observation)

    #         # Accumulate the reward.
    #         total_reward += reward

    #         # Print the action, observation, and reward.
    #         # print(f"Action: {action}, Observation: {observation}, Reward: {reward}")
    #         '''

    #         # TODO: Give the player eight coins.
    #         env.player.state.money = 8

    #         # TODO: Purchase a Province using env.step().
    #         observation, reward, terminated, truncated, info = env.step(action = 6)

    #         total_reward += reward

    #         # TODO: Print the remaining Province count.
    #         print(f"Remaining Provinces: {env.game.supply.pile_length("Province")}")

    #         # TODO: Print the current victory points.
    #         print(f"Current victory points: {env.player.get_victory_points()}")

    #         # TODO: Print terminated and truncated.
    #         print(f"terminated: {terminated}, truncated: {truncated}")
            
    #     assert env.steps_taken <= env.max_turns
    #     assert env.steps_taken == env.player.turns
    #     assert env.game.supply.pile_length("Province") == 0
    #     assert env.steps_taken == initial_provinces
    #     assert total_reward == 6 * initial_provinces
    #     assert total_reward == env.player.get_victory_points() - initial_victory_points
    #     assert terminated
    #     assert not truncated

    #     print(f"Episode {episode}: Steps={env.steps_taken}, VP={env.player.get_victory_points()}, Total reward={total_reward}, terminated={terminated}, truncated={truncated}")
    #     # print(f"-------------------------------")

    