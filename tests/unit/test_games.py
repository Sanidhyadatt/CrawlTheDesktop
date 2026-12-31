"""Headless unit tests for Rock Paper Scissors and 8x8 Block Puzzle mini-games."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtWidgets import QApplication

from spidy.core.event_bus import EventBus
from spidy.core.events import PetReactionEvent
from spidy.ui.bridge import AsyncEventBridge
from spidy.ui.games.block_puzzle import BlockPuzzleEngine, BlockPuzzleWindow, Piece
from spidy.ui.games.rps import RockPaperScissorsWindow, RPSChoice, RPSGame, RPSOutcome


def test_rps_game_outcomes_and_reactions() -> None:
    game = RPSGame()
    win = game.play(RPSChoice.ROCK, pet_choice=RPSChoice.SCISSORS)
    assert win.outcome is RPSOutcome.WIN
    assert win.pet_reaction == "celebrate"

    tie = game.play(RPSChoice.PAPER, pet_choice=RPSChoice.PAPER)
    assert tie.outcome is RPSOutcome.TIE
    assert tie.pet_reaction == "swing"

    loss = game.play(RPSChoice.SCISSORS, pet_choice=RPSChoice.ROCK)
    assert loss.outcome is RPSOutcome.LOSS
    assert loss.pet_reaction == "snack"

    assert (game.wins, game.losses, game.ties) == (1, 1, 1)


def test_rps_window_emits_pet_reaction_over_event_bus(qapp: object) -> None:
    bus = EventBus()
    bridge = AsyncEventBridge(bus)
    bridge.start()

    received: list[PetReactionEvent] = []
    bridge.pet_reaction.connect(received.append)

    win = RockPaperScissorsWindow(bridge=bridge)
    try:
        res = win.play_move(RPSChoice.ROCK, pet_choice=RPSChoice.SCISSORS)
        assert res.outcome is RPSOutcome.WIN
        assert "You win!" in win.status_text

        deadline = time.monotonic() + 2.0
        while not received and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)

        assert len(received) == 1
        assert received[0].reaction == "celebrate"
    finally:
        win.close()
        bridge.stop()


def test_block_puzzle_snap_preview_line_clear_combo_and_highscore(tmp_path: Path) -> None:
    hs_file = tmp_path / "hs.json"
    engine = BlockPuzzleEngine(highscore_path=hs_file)

    dot = Piece("dot", ((0, 0),), "#6AE3FF")
    engine.tray = [dot, dot, dot]

    # Fill row 0 (cols 0..6) and col 7 (rows 1..7) so placing dot at (0, 7) clears BOTH row 0 and col 7!
    for c in range(7):
        engine.grid[0][c] = "#7CFFA8"
    for r in range(1, 8):
        engine.grid[r][7] = "#FFE066"

    cells, valid = engine.preview_cells(0, 0, 7)
    assert cells == [(0, 7)]
    assert valid is True

    _, invalid = engine.preview_cells(0, 0, 0)
    assert invalid is False

    res = engine.place_piece(0, 0, 7)
    assert res.placed is True
    assert res.cleared_rows == 1
    assert res.cleared_cols == 1
    assert res.lines_cleared == 2
    assert res.combo_streak == 1
    assert res.points_earned > 200
    assert res.new_high_score is True
    assert all(engine.grid[0][c] is None for c in range(8))
    assert all(engine.grid[r][7] is None for r in range(8))

    # High score persisted across instances
    reloaded = BlockPuzzleEngine(highscore_path=hs_file)
    assert reloaded.high_score == engine.high_score


def test_block_puzzle_game_over_and_widget(qapp: object, tmp_path: Path) -> None:
    engine = BlockPuzzleEngine(highscore_path=tmp_path / "hs2.json")
    big = Piece("line4_h", ((0, 0), (0, 1), (0, 2), (0, 3)), "#4CC9F0")
    dot = Piece("dot", ((0, 0),), "#6AE3FF")
    engine.tray = [dot, big, big]

    # Checkerboard pattern: no full rows/cols, and no 4-in-a-row horizontal space anywhere
    for r in range(8):
        for c in range(8):
            if (r + c) % 2 == 0:
                engine.grid[r][c] = "#222"
    engine.grid[0][0] = None

    # Placing dot at (0,0) does not clear any line, and line4_h cannot fit anywhere -> game over!
    res = engine.place_piece(0, 0, 0)
    assert res.placed is True
    assert res.lines_cleared == 0
    assert res.game_over is True

    win = BlockPuzzleWindow(engine=engine)
    win.repaint()
    win.close()
