"""8x8 Drag-and-Drop Block Puzzle mini-game with snap preview, combos, and high-score tracking."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from spidy.core.events import PetReactionEvent
from spidy.ui.bridge import AsyncEventBridge


@dataclass(frozen=True)
class Piece:
    """Polyomino shape defined by relative (row, col) cell offsets."""

    name: str
    cells: tuple[tuple[int, int], ...]
    color: str

    @property
    def height(self) -> int:
        return max(r for r, _ in self.cells) + 1

    @property
    def width(self) -> int:
        return max(c for _, c in self.cells) + 1


PIECE_CATALOG: tuple[Piece, ...] = (
    Piece("dot", ((0, 0),), "#6AE3FF"),
    Piece("domino_h", ((0, 0), (0, 1)), "#7CFFA8"),
    Piece("domino_v", ((0, 0), (1, 0)), "#7CFFA8"),
    Piece("tri_h", ((0, 0), (0, 1), (0, 2)), "#FFE066"),
    Piece("tri_v", ((0, 0), (1, 0), (2, 0)), "#FFE066"),
    Piece("square2", ((0, 0), (0, 1), (1, 0), (1, 1)), "#FF6B9D"),
    Piece("l_small", ((0, 0), (1, 0), (1, 1)), "#B388FF"),
    Piece("j_small", ((0, 1), (1, 0), (1, 1)), "#F4A261"),
    Piece("line4_h", ((0, 0), (0, 1), (0, 2), (0, 3)), "#4CC9F0"),
    Piece("line4_v", ((0, 0), (1, 0), (2, 0), (3, 0)), "#4CC9F0"),
    Piece("t_shape", ((0, 0), (0, 1), (0, 2), (1, 1)), "#FF9F1C"),
)


@dataclass(frozen=True)
class PlacementResult:
    """Result of attempting to place a tray piece on the 8x8 board."""

    placed: bool
    cleared_rows: int = 0
    cleared_cols: int = 0
    lines_cleared: int = 0
    points_earned: int = 0
    combo_streak: int = 0
    new_high_score: bool = False
    game_over: bool = False


class BlockPuzzleEngine:
    """Pure 8x8 Block Puzzle logic with snap preview, line-clear combos, and high-score tracking."""

    GRID_SIZE = 8

    def __init__(
        self,
        *,
        highscore_path: Path | str = Path("data/block_puzzle_highscore.json"),
        rng: random.Random | None = None,
    ) -> None:
        self._highscore_path = Path(highscore_path)
        self._rng = rng or random.Random()
        self.grid: list[list[str | None]] = [
            [None for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)
        ]
        self.tray: list[Piece | None] = [None, None, None]
        self.score: int = 0
        self.combo_streak: int = 0
        self.high_score: int = self._load_high_score()
        self.game_over: bool = False
        self._refill_tray()

    def _load_high_score(self) -> int:
        if not self._highscore_path.exists():
            return 0
        try:
            data = json.loads(self._highscore_path.read_text(encoding="utf-8"))
            return int(data.get("high_score", 0))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return 0

    def _save_high_score(self) -> None:
        try:
            self._highscore_path.parent.mkdir(parents=True, exist_ok=True)
            self._highscore_path.write_text(
                json.dumps({"high_score": self.high_score}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def reset(self) -> None:
        self.grid = [[None for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)]
        self.score = 0
        self.combo_streak = 0
        self.game_over = False
        self._refill_tray()

    def _refill_tray(self) -> None:
        self.tray = [self._rng.choice(PIECE_CATALOG) for _ in range(3)]

    def can_place(self, piece: Piece, row: int, col: int) -> bool:
        """Return True if every cell of `piece` fits inside the 8x8 grid on empty tiles."""
        for dr, dc in piece.cells:
            r = row + dr
            c = col + dc
            if not (0 <= r < self.GRID_SIZE and 0 <= c < self.GRID_SIZE):
                return False
            if self.grid[r][c] is not None:
                return False
        return True

    def preview_cells(self, piece_index: int, row: int, col: int) -> tuple[list[tuple[int, int]], bool]:
        """Return candidate board cells and validity flag for snap-preview rendering."""
        if not (0 <= piece_index < len(self.tray)):
            return [], False
        piece = self.tray[piece_index]
        if piece is None:
            return [], False
        cells = [(row + dr, col + dc) for dr, dc in piece.cells]
        valid = self.can_place(piece, row, col)
        return cells, valid

    def place_piece(self, piece_index: int, row: int, col: int) -> PlacementResult:
        """Place the piece at `piece_index` onto `(row, col)`, clear full lines, and score combos."""
        if self.game_over or not (0 <= piece_index < len(self.tray)):
            return PlacementResult(placed=False, game_over=self.game_over)
        piece = self.tray[piece_index]
        if piece is None or not self.can_place(piece, row, col):
            return PlacementResult(placed=False, game_over=self.game_over)

        for dr, dc in piece.cells:
            self.grid[row + dr][col + dc] = piece.color
        self.tray[piece_index] = None

        full_rows = [
            r for r in range(self.GRID_SIZE) if all(self.grid[r][c] is not None for c in range(self.GRID_SIZE))
        ]
        full_cols = [
            c for c in range(self.GRID_SIZE) if all(self.grid[r][c] is not None for r in range(self.GRID_SIZE))
        ]

        for r in full_rows:
            for c in range(self.GRID_SIZE):
                self.grid[r][c] = None
        for c in full_cols:
            for r in range(self.GRID_SIZE):
                self.grid[r][c] = None

        lines_cleared = len(full_rows) + len(full_cols)
        if lines_cleared > 0:
            self.combo_streak += 1
            line_points = lines_cleared * 100 * self.combo_streak
            if lines_cleared >= 2:
                line_points += lines_cleared * 50  # multi-line combo bonus
        else:
            self.combo_streak = 0
            line_points = 0

        points_earned = len(piece.cells) * 10 + line_points
        self.score += points_earned

        new_high = False
        if self.score > self.high_score:
            self.high_score = self.score
            new_high = True
            self._save_high_score()

        if all(slot is None for slot in self.tray):
            self._refill_tray()

        self.game_over = not self._has_any_valid_move()

        return PlacementResult(
            placed=True,
            cleared_rows=len(full_rows),
            cleared_cols=len(full_cols),
            lines_cleared=lines_cleared,
            points_earned=points_earned,
            combo_streak=self.combo_streak,
            new_high_score=new_high,
            game_over=self.game_over,
        )

    def _has_any_valid_move(self) -> bool:
        for piece in self.tray:
            if piece is None:
                continue
            for r in range(self.GRID_SIZE):
                for c in range(self.GRID_SIZE):
                    if self.can_place(piece, r, c):
                        return True
        return False


class BlockPuzzleCanvas(QWidget):
    """Interactive drag-and-drop 8x8 grid + 3-piece tray with snap preview."""

    state_changed = Signal(object)

    def __init__(self, engine: BlockPuzzleEngine, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._engine = engine
        self._cell_size = 38
        self._board_origin = QPointF(20.0, 16.0)
        self._tray_y = self._board_origin.y() + self._cell_size * BlockPuzzleEngine.GRID_SIZE + 26.0
        self._dragging_index: int | None = None
        self._drag_pos = QPointF()
        self._hover_cell: tuple[int, int] | None = None

        self.setFixedSize(
            int(self._board_origin.x() * 2 + self._cell_size * BlockPuzzleEngine.GRID_SIZE),
            int(self._tray_y + 115),
        )
        self.setMouseTracking(True)

    def _tray_slot_rect(self, index: int) -> QRectF:
        slot_w = (self.width() - 40.0) / 3.0
        return QRectF(20.0 + index * slot_w, self._tray_y, slot_w - 8.0, 96.0)

    def _point_to_grid_cell(self, pos: QPointF, piece: Piece) -> tuple[int, int] | None:
        # Center the dragged piece around cursor for intuitive snapping
        px = pos.x() - self._board_origin.x() - (piece.width * self._cell_size) / 2.0 + self._cell_size / 2.0
        py = pos.y() - self._board_origin.y() - (piece.height * self._cell_size) / 2.0 + self._cell_size / 2.0
        col = int(round(px / self._cell_size))
        row = int(round(py / self._cell_size))
        if -2 <= row < BlockPuzzleEngine.GRID_SIZE and -2 <= col < BlockPuzzleEngine.GRID_SIZE:
            return row, col
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        for idx in range(3):
            if self._engine.tray[idx] is not None and self._tray_slot_rect(idx).contains(pos):
                self._dragging_index = idx
                self._drag_pos = pos
                self._hover_cell = None
                self.update()
                event.accept()
                return

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging_index is None:
            return
        self._drag_pos = event.position()
        piece = self._engine.tray[self._dragging_index]
        if piece is not None:
            self._hover_cell = self._point_to_grid_cell(self._drag_pos, piece)
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._dragging_index is None:
            return
        idx = self._dragging_index
        cell = self._hover_cell
        self._dragging_index = None
        self._hover_cell = None
        if cell is not None:
            result = self._engine.place_piece(idx, cell[0], cell[1])
            if result.placed:
                self.state_changed.emit(result)
        self.update()
        event.accept()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Draw 8x8 board
        cs = self._cell_size
        ox, oy = self._board_origin.x(), self._board_origin.y()
        for r in range(BlockPuzzleEngine.GRID_SIZE):
            for c in range(BlockPuzzleEngine.GRID_SIZE):
                rect = QRectF(ox + c * cs + 2, oy + r * cs + 2, cs - 4, cs - 4)
                color = self._engine.grid[r][c]
                painter.setBrush(QBrush(QColor(color) if color else QColor("#1D2235")))
                painter.setPen(QPen(QColor("#2D3552"), 1.0))
                painter.drawRoundedRect(rect, 5.0, 5.0)

        # Snap preview overlay while dragging
        if self._dragging_index is not None and self._hover_cell is not None:
            cells, valid = self._engine.preview_cells(
                self._dragging_index, self._hover_cell[0], self._hover_cell[1]
            )
            fill = QColor(106, 227, 255, 110) if valid else QColor(255, 92, 122, 110)
            border = QColor("#6AE3FF") if valid else QColor("#FF5C7A")
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(border, 1.8))
            for r, c in cells:
                if 0 <= r < BlockPuzzleEngine.GRID_SIZE and 0 <= c < BlockPuzzleEngine.GRID_SIZE:
                    rect = QRectF(ox + c * cs + 2, oy + r * cs + 2, cs - 4, cs - 4)
                    painter.drawRoundedRect(rect, 5.0, 5.0)

        # Draw 3-piece tray
        mini = 18.0
        for idx in range(3):
            slot = self._tray_slot_rect(idx)
            painter.setBrush(QBrush(QColor("#181C2B")))
            painter.setPen(QPen(QColor("#2B324C"), 1.0))
            painter.drawRoundedRect(slot, 8.0, 8.0)

            piece = self._engine.tray[idx]
            if piece is None or idx == self._dragging_index:
                continue

            pw = piece.width * mini
            ph = piece.height * mini
            start_x = slot.center().x() - pw / 2.0
            start_y = slot.center().y() - ph / 2.0
            painter.setBrush(QBrush(QColor(piece.color)))
            painter.setPen(QPen(QColor("#111420"), 1.0))
            for dr, dc in piece.cells:
                rect = QRectF(start_x + dc * mini + 1, start_y + dr * mini + 1, mini - 2, mini - 2)
                painter.drawRoundedRect(rect, 3.0, 3.0)

        # Draw floating dragged piece under pointer
        if self._dragging_index is not None:
            piece = self._engine.tray[self._dragging_index]
            if piece is not None:
                start_x = self._drag_pos.x() - (piece.width * cs) / 2.0
                start_y = self._drag_pos.y() - (piece.height * cs) / 2.0
                col = QColor(piece.color)
                col.setAlpha(210)
                painter.setBrush(QBrush(col))
                painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
                for dr, dc in piece.cells:
                    rect = QRectF(start_x + dc * cs + 2, start_y + dr * cs + 2, cs - 4, cs - 4)
                    painter.drawRoundedRect(rect, 5.0, 5.0)


class BlockPuzzleWindow(QWidget):
    """Dark-mode Qt6 window hosting the 8x8 Block Puzzle mini-game."""

    pet_reaction_triggered = Signal(str)

    def __init__(
        self,
        *,
        bridge: AsyncEventBridge | None = None,
        engine: BlockPuzzleEngine | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._engine = engine or BlockPuzzleEngine()

        self.setWindowTitle("Spidy — 8x8 Block Puzzle")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setStyleSheet(
            "QWidget { background-color: #121521; color: #E8ECF5; font-family: 'Segoe UI'; }"
            "QPushButton { background-color: #222840; color: #E8ECF5; border: 1px solid #354066; "
            "border-radius: 6px; padding: 6px 12px; font-weight: 600; }"
            "QPushButton:hover { border-color: #6AE3FF; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 12, 10, 12)

        header = QHBoxLayout()
        self._score_label = QLabel()
        self._score_label.setStyleSheet("font-weight: 700; color: #6AE3FF;")
        self._high_label = QLabel()
        self._high_label.setStyleSheet("color: #FFE066; font-weight: 600;")
        reset_btn = QPushButton("New Game")
        reset_btn.clicked.connect(self._reset_game)
        header.addWidget(self._score_label)
        header.addStretch()
        header.addWidget(self._high_label)
        header.addWidget(reset_btn)
        layout.addLayout(header)

        self._combo_label = QLabel("Drag blocks onto the 8x8 board!")
        self._combo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._combo_label.setStyleSheet("color: #9BA6C4; font-size: 12px;")
        layout.addWidget(self._combo_label)

        self._canvas = BlockPuzzleCanvas(self._engine, self)
        self._canvas.state_changed.connect(self._on_placed)
        layout.addWidget(self._canvas, alignment=Qt.AlignmentFlag.AlignCenter)

        self._refresh_labels()

    @property
    def engine(self) -> BlockPuzzleEngine:
        return self._engine

    def _refresh_labels(self) -> None:
        self._score_label.setText(f"Score: {self._engine.score}")
        self._high_label.setText(f"Best: {self._engine.high_score}")

    def _reset_game(self) -> None:
        self._engine.reset()
        self._combo_label.setText("New game started!")
        self._refresh_labels()
        self._canvas.update()

    def _on_placed(self, result: PlacementResult) -> None:
        self._refresh_labels()
        if result.game_over:
            self._combo_label.setText(f"Game Over! Final score: {self._engine.score}")
        elif result.lines_cleared > 0:
            self._combo_label.setText(
                f"Cleared {result.lines_cleared} line(s)! Combo x{result.combo_streak} (+{result.points_earned})"
            )
            self.pet_reaction_triggered.emit("celebrate")
            if self._bridge is not None and self._bridge.is_running:
                self._bridge.publish(
                    PetReactionEvent(
                        source="block_puzzle",
                        reaction="celebrate",
                        source_game="block_puzzle",
                        message=f"Cleared {result.lines_cleared} lines!",
                    )
                )
        else:
            self._combo_label.setText(f"+{result.points_earned} pts")
