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
    def _execute_purchase(self, action: int) -> None:

        # Retrieve the Card object using self._get_action_card().
        card = self._get_action_card(action)

        # If the returned object is None, return without purchasing anything.
        if card is None:
            return

        # Execute the purchase using Pyminion's Player.buy() method.
        self.player.buy(card, self.game)


    # -----------------------------------------------------------------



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

        # TODO: Translate action into a purchase

        # TODO: Advance the game

        # TODO: Return Gymnasium's five outputs

        raise NotImplementedError

    # -----------------------------------------------------------------



if __name__ == "__main__":

    from typing import cast

    from pyminion_master.pyminion.human import Human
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


    print("Before purchase:")
    print("------------------------")
    print(f"Money: {player.state.money}")
    print(f"Buys: {player.state.buys}")
    print(f"Discard pile: {player.discard_pile}")
    print(f"Estates remaning: {env.game.supply.pile_length("Estate")}")
    print(f"Observation: {env._get_obs()}")

    env._execute_purchase(4)

    print("\n\nAfter purchase:")
    print("------------------------")
    print(f"Money: {player.state.money}")
    print(f"Buys: {player.state.buys}")
    print(f"Discard pile: {player.discard_pile}")
    print(f"Estates remaning: {env.game.supply.pile_length("Estate")}")
    print(f"Observation: {env._get_obs()}")


    # for action in range(8):
    #     card = env._get_action_card(action)

    #     if card is None:
    #         print(f"Action {action}: Pass")

    #     else:
    #         print(f"Action {action}: {card.name}, {type(card)}")
    #         print(f"Is Card object: {isinstance(card, Card)}")

    # print(f"Observation: {observation}")
    # print(f"Info: {info}")
    # print(f"Hand: {player.hand}")
    # print(f"Playmat: {player.playmat}")

    # assert env.observation_space.contains(observation)
    # assert player.turns == 1

    # assert isinstance(env.game, Game)
    # assert env.game.players[0] is env.player

    # observation, info = env.reset()

    # print(f"Observation: {observation}")
    # print(f"Info: {info}")
    # print(f"Hand: {player.hand}")
    # print(f"Playmat: {player.playmat}")

    # assert env.observation_space.contains(observation)
    # assert player.turns == 1

    # assert isinstance(env.game, Game)
    # assert env.game.players[0] is env.player