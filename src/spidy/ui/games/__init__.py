"""Lightweight Qt6 mini-games for Spidy."""

from spidy.ui.games.block_puzzle import BlockPuzzleEngine, BlockPuzzleWindow, Piece, PlacementResult
from spidy.ui.games.rps import (
    RockPaperScissorsWindow,
    RPSChoice,
    RPSGame,
    RPSOutcome,
    RPSRoundResult,
)

__all__ = [
    "BlockPuzzleEngine",
    "BlockPuzzleWindow",
    "Piece",
    "PlacementResult",
    "RPSChoice",
    "RPSGame",
    "RPSOutcome",
    "RPSRoundResult",
    "RockPaperScissorsWindow",
]
