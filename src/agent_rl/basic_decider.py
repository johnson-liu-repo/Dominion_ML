


from typing import Protocol

from pyminion_master.pyminion.core import Card
from pyminion_master.pyminion.player import Player
from pyminion_master.pyminion.effects import Effect
from pyminion_master.pyminion.game import Game



class BasicDecider():


    def action_phase_decision(
            self,
            valid_actions,
            player,
            game
    ):
        """
        This currently tells the bot to play no actions during the Action Phase.
        """

        return None

    def treasure_phase_decision(
            self,
            valid_treasures,
            player,
            game
    ):
        """
        This currently tells the bot to play all available treasures in hand during the Treasure Phase.
        """
        
        return valid_treasures

    def buy_phase_decision(
            self,
            valid_cards,
            player,
            game
    ):
        """
        This currently tells the bot to buy nothing during the Buy Phase.
        """
        
        return None


