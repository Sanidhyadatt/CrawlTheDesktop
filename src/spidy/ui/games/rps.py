"""Rock Paper Scissors mini-game with DesktopPet win/loss/tie reactions."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from spidy.core.events import PetReactionEvent
from spidy.ui.bridge import AsyncEventBridge


class RPSChoice(str, Enum):
    ROCK = "rock"
    PAPER = "paper"
    SCISSORS = "scissors"


class RPSOutcome(str, Enum):
    WIN = "win"
    LOSS = "loss"
    TIE = "tie"


BEATS: dict[RPSChoice, RPSChoice] = {
    RPSChoice.ROCK: RPSChoice.SCISSORS,
    RPSChoice.PAPER: RPSChoice.ROCK,
    RPSChoice.SCISSORS: RPSChoice.PAPER,
}

OUTCOME_TO_REACTION: dict[RPSOutcome, str] = {
    RPSOutcome.WIN: "celebrate",
    RPSOutcome.TIE: "swing",
    RPSOutcome.LOSS: "snack",
}


@dataclass(frozen=True)
class RPSRoundResult:
    """Outcome of a single Rock Paper Scissors round."""

    player_choice: RPSChoice
    pet_choice: RPSChoice
    outcome: RPSOutcome
    pet_reaction: str


class RPSGame:
    """Pure game engine for Rock Paper Scissors."""

    def __init__(self, *, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self.wins = 0
        self.losses = 0
        self.ties = 0

    def play(
        self,
        player_choice: RPSChoice,
        *,
        pet_choice: RPSChoice | None = None,
    ) -> RPSRoundResult:
        chosen_pet = pet_choice or self._rng.choice(list(RPSChoice))
        if player_choice is chosen_pet:
            outcome = RPSOutcome.TIE
            self.ties += 1
        elif BEATS[player_choice] is chosen_pet:
            outcome = RPSOutcome.WIN
            self.wins += 1
        else:
            outcome = RPSOutcome.LOSS
            self.losses += 1

        return RPSRoundResult(
            player_choice=player_choice,
            pet_choice=chosen_pet,
            outcome=outcome,
            pet_reaction=OUTCOME_TO_REACTION[outcome],
        )


class RockPaperScissorsWindow(QWidget):
    """Dark-mode Qt6 widget for playing Rock Paper Scissors with Spidy."""

    pet_reaction_triggered = Signal(str)

    def __init__(
        self,
        *,
        bridge: AsyncEventBridge | None = None,
        game: RPSGame | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._game = game or RPSGame()

        self.setWindowTitle("Spidy — Rock Paper Scissors")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setFixedSize(340, 220)
        self.setStyleSheet(
            "QWidget { background-color: #141724; color: #E8ECF5; font-family: 'Segoe UI'; }"
            "QPushButton { background-color: #222840; color: #E8ECF5; border: 1px solid #354066; "
            "border-radius: 8px; padding: 10px 14px; font-weight: 600; }"
            "QPushButton:hover { background-color: #2E375A; border-color: #6AE3FF; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel("Rock • Paper • Scissors")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #6AE3FF;")
        layout.addWidget(title)

        self._status_label = QLabel("Pick your move to challenge Spidy!")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._score_label = QLabel("Wins: 0  |  Losses: 0  |  Ties: 0")
        self._score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._score_label.setStyleSheet("color: #9BA6C4; font-size: 12px;")
        layout.addWidget(self._score_label)

        btn_row = QHBoxLayout()
        for choice in RPSChoice:
            btn = QPushButton(choice.value.capitalize())
            btn.clicked.connect(lambda _checked=False, c=choice: self.play_move(c))
            btn_row.addWidget(btn)
        layout.addLayout(btn_row)

    @property
    def game(self) -> RPSGame:
        return self._game

    @property
    def status_text(self) -> str:
        return self._status_label.text()

    def play_move(
        self,
        choice: RPSChoice,
        *,
        pet_choice: RPSChoice | None = None,
    ) -> RPSRoundResult:
        """Play a round, update UI labels, and emit a PetReactionEvent."""
        result = self._game.play(choice, pet_choice=pet_choice)
        verdict = {
            RPSOutcome.WIN: "You win!",
            RPSOutcome.LOSS: "Spidy wins!",
            RPSOutcome.TIE: "It's a tie!",
        }[result.outcome]

        self._status_label.setText(
            f"You chose {result.player_choice.value}, Spidy chose {result.pet_choice.value}. {verdict}"
        )
        self._score_label.setText(
            f"Wins: {self._game.wins}  |  Losses: {self._game.losses}  |  Ties: {self._game.ties}"
        )

        self.pet_reaction_triggered.emit(result.pet_reaction)
        if self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(
                PetReactionEvent(
                    source="rps_game",
                    reaction=result.pet_reaction,
                    source_game="rock_paper_scissors",
                    message=verdict,
                )
            )
        return result
