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
    def __init__( self,
                  player ):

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

        self.action_space = spaces.Discrete(8)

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



    # -----------------------------------------------------------------
    def _get_obs(self):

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

        # Retrieve the Card object.
        try:
            card = self._get_action_card(action)
        except ValueError:
            return False
        
        if card is None:
            return True

        # TODO 4: Check whether the player has remaining buys.
        if self.player.state.buys < 1:
            return False

        # TODO 5: Check whether the player can afford the card.
        cost = card.get_cost(self.player, self.game)
        player_money = self.player.state.money

        return cost.money > player_money


    # -----------------------------------------------------------------
    def _execute_purchase(self, action: int) -> None:

        # Retrieve the Card object using self._get_action_card().
        card = self._get_action_card(action)

        # If the returned object is None, return without purchasing anything.
        if card is None:
            return

        # Execute the purchase using Pyminion's Player.buy() method.
        self.player.buy(card, self.game)


    # -----------------------------------------------------------------
    def _advance_turn(self) -> None:
        # Trigger Buy phase end effects.
        self.game.effect_registry.on_buy_phase_end(self.player, self.game)

        # Execute the Cleanup phase.
        self.player.start_cleanup_phase(self.game)

        # End the current turn.
        self.player.end_turn(self.game)

        # Reset the game's card cost reduction.
        self.game.card_cost_reduction = 0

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

        super().reset(seed = seed)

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

        # Translate action into a purchase.
        self._execute_purchase(action)

        # Advance the turn.
        self._advance_turn()

        # Retrieve updated observation.
        observation = self._get_obs()

        # Check if the game is over.
        terminated = self.game.is_over()

        reward = 0.0
        truncated = False
        info = {}

        # Return Gymnasium's five outputs.
        return observation, reward, terminated, truncated, info

        

    # -----------------------------------------------------------------



if __name__ == "__main__":

    from typing import cast

    from pyminion_master.pyminion.player import Player

    from pyminion_master.pyminion.decider import Decider
    from src.agent_rl.basic_decider import BasicDecider


    decider = BasicDecider()

    player = Player(
        decider = cast(Decider, decider),
        player_id = "rl_agent"
    )

    env = DominionBuyEnv(player)

    observation, info = env.reset()

    for money in range(2, 9):
        player.state.money = money

        for action in range(9):
            print(
                f"Available money: {player.state.money}, Action {action}: {env._is_action_legal(action)}"
            )


    # print(f"Initial observation: {observation}")

    # observation, reward, terminated, truncated, info = env.step(0)

    # print(f"New observation: {observation}")
    # print(f"Reward: {reward}")
    # print(f"Terminated: {terminated}")
    # print(f"Truncated: {truncated}")
    # print(f"Info: {info}")


    '''
    print("Before purchase:")
    print("------------------------")
    print(f"Money: {player.state.money}")
    print(f"Buys: {player.state.buys}")
    print(f"Discard pile: {player.discard_pile}")
    print(f"Estates remaning: {env.game.supply.pile_length("Estate")}")
    print(f"Observation: {env._get_obs()}")

    env._execute_purchase(4) # Buy an Estate

    print("\n\nAfter purchase:")
    print("------------------------")
    print(f"Money: {player.state.money}")
    print(f"Buys: {player.state.buys}")
    print(f"Discard pile: {player.discard_pile}")
    print(f"Estates remaning: {env.game.supply.pile_length("Estate")}")
    print(f"Observation: {env._get_obs()}")

    env._advance_turn()

    print("\nNext turn:")
    print("------------------------")
    print(f"Money: {player.state.money}")
    print(f"Buys: {player.state.buys}")
    print(f"Hand: {player.hand}")
    print(f"Playmat: {player.playmat}")
    print(f"Observation: {env._get_obs()}")

    assert player.turns == 2
    assert player.state.buys == 1
    assert player.get_victory_points() == 4
    assert env.observation_space.contains(env._get_obs())
    '''