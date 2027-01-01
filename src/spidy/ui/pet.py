"""Desktop Pet: state machine, multi-monitor throw/gravity physics, and PySide6 transparent widget."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QGuiApplication,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QMenu, QWidget


class PetState(str, Enum):
    """Supported animation and behavior states for DesktopPet."""

    IDLE = "idle"
    WALK = "walk"
    SWING = "swing"
    SNACK = "snack"
    SLEEP = "sleep"
    CELEBRATE = "celebrate"


@dataclass(frozen=True)
class ScreenRect:
    """Monitor available geometry rectangle (multi-monitor aware)."""

    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    def contains_point(self, px: float, py: float) -> bool:
        return self.x <= px <= self.right and self.y <= py <= self.bottom

    def distance_sq_to_point(self, px: float, py: float) -> float:
        cx = min(max(px, self.x), self.right)
        cy = min(max(py, self.y), self.bottom)
        dx = px - cx
        dy = py - cy
        return dx * dx + dy * dy


class PetStateMachine:
    """Autonomous and user-driven state machine for the desktop pet."""

    def __init__(self, *, calm_mode: bool = False) -> None:
        self._state: PetState = PetState.IDLE
        self._calm_mode = calm_mode
        self._timed_remaining: float = 0.0
        self._idle_elapsed: float = 0.0
        self._walk_elapsed: float = 0.0
        self._walk_direction: int = 1

    @property
    def state(self) -> PetState:
        return self._state

    @property
    def calm_mode(self) -> bool:
        return self._calm_mode

    @property
    def walk_direction(self) -> int:
        return self._walk_direction

    def set_state(self, state: PetState, *, duration: float | None = None) -> None:
        """Transition immediately to `state`, optionally returning to IDLE after `duration` seconds."""
        self._state = state
        self._timed_remaining = max(0.0, duration) if duration is not None else 0.0
        if state is not PetState.IDLE:
            self._idle_elapsed = 0.0
        if state is not PetState.WALK:
            self._walk_elapsed = 0.0

    def toggle_calm_mode(self) -> bool:
        """Toggle between Sit Calm and Walk Around modes. Returns new calm_mode."""
        self._calm_mode = not self._calm_mode
        if self._calm_mode and self._state is PetState.WALK:
            self.set_state(PetState.IDLE)
        elif not self._calm_mode and self._state in {PetState.IDLE, PetState.SLEEP}:
            self.set_state(PetState.WALK)
        return self._calm_mode

    def trigger_snack(self, duration: float = 4.0) -> None:
        self.set_state(PetState.SNACK, duration=duration)

    def trigger_celebrate(self, duration: float = 3.5) -> None:
        self.set_state(PetState.CELEBRATE, duration=duration)

    def trigger_swing(self, duration: float = 2.5) -> None:
        self.set_state(PetState.SWING, duration=duration)

    def flip_walk_direction(self) -> None:
        self._walk_direction *= -1

    def apply_reaction(self, reaction: str) -> PetState:
        """Map a semantic reaction string (e.g. from mini-games) to a PetState."""
        normalized = reaction.strip().lower()
        if normalized in {"win", "celebrate", "happy"}:
            self.trigger_celebrate()
        elif normalized in {"tie", "swing", "play"}:
            self.trigger_swing()
        elif normalized in {"loss", "snack", "eat"}:
            self.trigger_snack()
        elif normalized == "sleep":
            self.set_state(PetState.SLEEP)
        elif normalized == "walk" and not self._calm_mode:
            self.set_state(PetState.WALK)
        else:
            self.set_state(PetState.IDLE)
        return self._state

    def tick(self, dt: float) -> PetState:
        """Advance state timers by `dt` seconds."""
        if dt <= 0:
            return self._state

        if self._timed_remaining > 0:
            self._timed_remaining -= dt
            if self._timed_remaining <= 0:
                self._timed_remaining = 0.0
                self._state = PetState.IDLE
                self._idle_elapsed = 0.0
            return self._state

        if self._state is PetState.IDLE:
            self._idle_elapsed += dt
            if not self._calm_mode and self._idle_elapsed >= 5.0:
                self._state = PetState.WALK
                self._idle_elapsed = 0.0
                self._walk_elapsed = 0.0
            elif self._calm_mode and self._idle_elapsed >= 20.0:
                self._state = PetState.SLEEP
                self._idle_elapsed = 0.0
        elif self._state is PetState.WALK:
            self._walk_elapsed += dt
            if self._calm_mode or self._walk_elapsed >= 6.0:
                self._state = PetState.IDLE
                self._walk_elapsed = 0.0

        return self._state


class PetPhysics:
    """2D drag, throw-velocity, gravity, and multi-monitor clamping physics."""

    def __init__(
        self,
        *,
        x: float = 100.0,
        y: float = 100.0,
        width: float = 96.0,
        height: float = 96.0,
        gravity: float = 1100.0,
        bounce: float = 0.42,
        ground_friction: float = 0.85,
        max_throw_speed: float = 1800.0,
    ) -> None:
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.vx = 0.0
        self.vy = 0.0
        self.gravity = gravity
        self.bounce = bounce
        self.ground_friction = ground_friction
        self.max_throw_speed = max_throw_speed
        self.dragging = False
        self.on_ground = False

    def start_drag(self) -> None:
        self.dragging = True
        self.on_ground = False
        self.vx = 0.0
        self.vy = 0.0

    def update_drag(self, new_x: float, new_y: float, dt: float) -> None:
        if dt > 0:
            raw_vx = (new_x - self.x) / dt
            raw_vy = (new_y - self.y) / dt
            # Smooth throw velocity and clamp extremes
            self.vx = max(-self.max_throw_speed, min(self.max_throw_speed, 0.6 * raw_vx + 0.4 * self.vx))
            self.vy = max(-self.max_throw_speed, min(self.max_throw_speed, 0.6 * raw_vy + 0.4 * self.vy))
        self.x = new_x
        self.y = new_y

    def release_drag(self) -> None:
        self.dragging = False

    def select_screen(self, screens: list[ScreenRect]) -> ScreenRect:
        """Pick the screen containing the pet center, or the nearest monitor."""
        if not screens:
            return ScreenRect(0.0, 0.0, 1920.0, 1080.0)
        cx = self.x + self.width * 0.5
        cy = self.y + self.height * 0.5
        for screen in screens:
            if screen.contains_point(cx, cy):
                return screen
        return min(screens, key=lambda s: s.distance_sq_to_point(cx, cy))

    def clamp_to_screens(self, screens: list[ScreenRect]) -> tuple[bool, bool]:
        """Clamp pet position to the active monitor bounds. Returns (hit_x, hit_y)."""
        bounds = self.select_screen(screens)
        min_x = bounds.x
        max_x = max(bounds.x, bounds.right - self.width)
        min_y = bounds.y
        max_y = max(bounds.y, bounds.bottom - self.height)

        hit_x = False
        hit_y = False

        if self.x < min_x:
            self.x = min_x
            self.vx = abs(self.vx) * self.bounce
            hit_x = True
        elif self.x > max_x:
            self.x = max_x
            self.vx = -abs(self.vx) * self.bounce
            hit_x = True

        if self.y < min_y:
            self.y = min_y
            self.vy = abs(self.vy) * self.bounce
            hit_y = True
        elif self.y >= max_y:
            self.y = max_y
            if abs(self.vy) > 90.0:
                self.vy = -abs(self.vy) * self.bounce
                self.on_ground = False
            else:
                self.vy = 0.0
                self.on_ground = True
            hit_y = True
        else:
            self.on_ground = False

        return hit_x, hit_y

    def step(self, dt: float, screens: list[ScreenRect]) -> tuple[bool, bool]:
        """Integrate velocity & gravity by `dt` seconds and clamp to monitor bounds."""
        if dt <= 0:
            return False, False
        if self.dragging:
            return self.clamp_to_screens(screens)

        if not self.on_ground:
            self.vy += self.gravity * dt
        else:
            self.vx *= self.ground_friction
            if abs(self.vx) < 4.0:
                self.vx = 0.0

        self.x += self.vx * dt
        self.y += self.vy * dt
        return self.clamp_to_screens(screens)


class DesktopPet(QWidget):
    """Frameless, transparent, always-on-top PySide6 Desktop Pet."""

    dashboard_toggle_requested = Signal()
    rps_game_requested = Signal()
    block_puzzle_requested = Signal()
    live_screen_toggle_requested = Signal(bool)
    local_only_toggle_requested = Signal(bool)
    quit_requested = Signal()

    def __init__(
        self,
        *,
        sprite_dir: Path | str = Path("assets/sprites"),
        size: int = 96,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._sprite_dir = Path(sprite_dir)
        self._pet_size = size
        self._state_machine = PetStateMachine()
        self._physics = PetPhysics(width=float(size), height=float(size))
        self._sprites: dict[PetState, QPixmap] = {}
        self._anim_phase: float = 0.0
        self._drag_offset = QPointF()
        self._press_global_pos = QPointF()
        self._last_drag_time: float = 0.0
        self._was_dragged = False
        self._voice_state: str = "sleeping"
        self._live_screen_enabled: bool = False
        self._local_only: bool = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(size, size)

        self._load_sprites()
        self._position_on_primary_screen()

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 FPS
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    @property
    def state_machine(self) -> PetStateMachine:
        return self._state_machine

    @property
    def physics(self) -> PetPhysics:
        return self._physics

    @property
    def using_vector_fallback(self) -> bool:
        return len(self._sprites) == 0

    def _load_sprites(self) -> None:
        """Load optional PNG sprites from assets/sprites/<state>.png if available."""
        self._sprites.clear()
        if not self._sprite_dir.exists():
            return
        for state in PetState:
            path = self._sprite_dir / f"{state.value}.png"
            if path.exists():
                pix = QPixmap(str(path))
                if not pix.isNull():
                    self._sprites[state] = pix.scaled(
                        self._pet_size,
                        self._pet_size,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )

    def _get_screen_rects(self) -> list[ScreenRect]:
        screens = QGuiApplication.screens()
        rects: list[ScreenRect] = []
        for scr in screens:
            geo = scr.availableGeometry()
            rects.append(
                ScreenRect(
                    x=float(geo.x()),
                    y=float(geo.y()),
                    width=float(geo.width()),
                    height=float(geo.height()),
                )
            )
        return rects or [ScreenRect(0.0, 0.0, 1920.0, 1080.0)]

    def _position_on_primary_screen(self) -> None:
        screens = self._get_screen_rects()
        primary = screens[0]
        self._physics.x = primary.right - self._pet_size - 48.0
        self._physics.y = primary.bottom - self._pet_size
        self._physics.on_ground = True
        self.move(int(self._physics.x), int(self._physics.y))

    def apply_reaction(self, reaction: str) -> PetState:
        """Trigger a pet reaction state (e.g., from a mini-game) and repaint."""
        new_state = self._state_machine.apply_reaction(reaction)
        self.update()
        return new_state

    @property
    def voice_state(self) -> str:
        return self._voice_state

    def set_voice_state(self, state: object) -> None:
        """Update visual audio halo in response to VoiceStateChangedEvent."""
        self._voice_state = getattr(state, "value", str(state)).lower()
        self.update()

    @property
    def is_live_screen_enabled(self) -> bool:
        return self._live_screen_enabled

    def set_live_screen_enabled(self, enabled: bool) -> None:
        self._live_screen_enabled = bool(enabled)

    def _toggle_live_screen_from_menu(self) -> None:
        self._live_screen_enabled = not self._live_screen_enabled
        self.live_screen_toggle_requested.emit(self._live_screen_enabled)

    @property
    def is_local_only(self) -> bool:
        return self._local_only

    def set_local_only(self, local_only: bool) -> None:
        self._local_only = bool(local_only)

    def _toggle_local_only_from_menu(self) -> None:
        self._local_only = not self._local_only
        self.local_only_toggle_requested.emit(self._local_only)

    def _on_tick(self) -> None:
        dt = 0.033
        self._anim_phase += dt * 6.0
        screens = self._get_screen_rects()

        if not self._physics.dragging:
            state = self._state_machine.tick(dt)
            if state is PetState.WALK and self._physics.on_ground:
                self._physics.vx = 75.0 * self._state_machine.walk_direction
            hit_x, _ = self._physics.step(dt, screens)
            if hit_x and self._state_machine.state is PetState.WALK:
                self._state_machine.flip_walk_direction()
            self.move(int(self._physics.x), int(self._physics.y))

        self.update()

    def build_context_menu(self) -> QMenu:
        """Construct the right-click context menu."""
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #161822; color: #E8ECF5; border: 1px solid #2E344A; "
            "border-radius: 8px; padding: 6px; }"
            "QMenu::item { padding: 6px 16px; border-radius: 4px; }"
            "QMenu::item:selected { background-color: #2A3250; color: #7CE8FF; }"
        )

        open_dash = QAction("Open Dashboard", menu)
        open_dash.triggered.connect(self.dashboard_toggle_requested.emit)
        menu.addAction(open_dash)

        calm_label = "Walk Around" if self._state_machine.calm_mode else "Sit Calm"
        toggle_calm = QAction(calm_label, menu)
        toggle_calm.triggered.connect(self._state_machine.toggle_calm_mode)
        menu.addAction(toggle_calm)

        snack_action = QAction("Eat a Snack", menu)
        snack_action.triggered.connect(self._state_machine.trigger_snack)
        menu.addAction(snack_action)

        live_label = (
            "Live Screen: On" if self._live_screen_enabled else "Live Screen: Off"
        )
        live_action = QAction(live_label, menu)
        live_action.triggered.connect(self._toggle_live_screen_from_menu)
        menu.addAction(live_action)

        local_label = (
            "Local-Only Mode: On" if self._local_only else "Local-Only Mode: Off"
        )
        local_action = QAction(local_label, menu)
        local_action.triggered.connect(self._toggle_local_only_from_menu)
        menu.addAction(local_action)

        games_menu = menu.addMenu("Games")
        rps_action = QAction("Rock Paper Scissors", games_menu)
        rps_action.triggered.connect(self.rps_game_requested.emit)
        games_menu.addAction(rps_action)

        puzzle_action = QAction("8x8 Block Puzzle", games_menu)
        puzzle_action.triggered.connect(self.block_puzzle_requested.emit)
        games_menu.addAction(puzzle_action)

        menu.addSeparator()
        quit_action = QAction("Quit", menu)
        quit_action.triggered.connect(self.quit_requested.emit)
        menu.addAction(quit_action)

        return menu

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_global_pos = event.globalPosition()
            self._drag_offset = event.globalPosition() - QPointF(self.x(), self.y())
            self._last_drag_time = time.perf_counter()
            self._was_dragged = False
            self._physics.start_drag()
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            menu = self.build_context_menu()
            menu.exec(event.globalPosition().toPoint())
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        gpos = event.globalPosition()
        if (gpos - self._press_global_pos).manhattanLength() > 6.0:
            self._was_dragged = True
            self._state_machine.set_state(PetState.SWING)

        now = time.perf_counter()
        dt = max(now - self._last_drag_time, 1e-3)
        self._last_drag_time = now

        target_x = gpos.x() - self._drag_offset.x()
        target_y = gpos.y() - self._drag_offset.y()
        self._physics.update_drag(target_x, target_y, dt)
        self.move(int(self._physics.x), int(self._physics.y))
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._physics.release_drag()
            if not self._was_dragged:
                self.dashboard_toggle_requested.emit()
            elif self._state_machine.state is PetState.SWING:
                self._state_machine.set_state(PetState.IDLE)
            event.accept()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        state = self._state_machine.state
        sprite = self._sprites.get(state)
        if sprite is not None:
            painter.drawPixmap(0, 0, sprite)
            return

        self._paint_vector_spidy(painter, state)

    def _paint_vector_spidy(self, painter: QPainter, state: PetState) -> None:
        """Crisp QPainter vector fallback representing Spidy in every animation state."""
        w = self.width()
        h = self.height()
        cx = w * 0.5
        bob = math.sin(self._anim_phase) * (4.0 if state in {PetState.WALK, PetState.CELEBRATE} else 1.5)
        cy = h * 0.56 + bob

        # Silk web line when swinging
        if state is PetState.SWING:
            painter.setPen(QPen(QColor(220, 235, 255, 190), 2.0))
            painter.drawLine(QPointF(cx, 0), QPointF(cx, cy - 18))

        # Pulsing acoustic halo when listening or speaking
        if self._voice_state in {"listening", "speaking"}:
            halo_col = (
                QColor(60, 232, 181, 120)
                if self._voice_state == "listening"
                else QColor(255, 183, 77, 130)
            )
            radius = 27.0 + math.sin(self._anim_phase * 2.5) * 4.0
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(halo_col, 2.5))
            painter.drawEllipse(QPointF(cx, cy), radius, radius)

        # 8 animated spider legs
        leg_pen = QPen(QColor("#24293D"), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(leg_pen)
        for side in (-1, 1):
            for idx in range(4):
                spread = -14.0 + idx * 9.0
                wiggle = (
                    math.sin(self._anim_phase * 2.0 + idx * 1.1) * 5.0
                    if state in {PetState.WALK, PetState.CELEBRATE, PetState.SWING}
                    else 0.0
                )
                p0 = QPointF(cx + side * 14.0, cy + spread * 0.35)
                p1 = QPointF(cx + side * 28.0, cy + spread - 7.0 + wiggle)
                p2 = QPointF(cx + side * 36.0, cy + spread + 8.0 + wiggle * 0.5)
                painter.drawLine(p0, p1)
                painter.drawLine(p1, p2)

        # Body (dark slate with subtle violet-cyan rim)
        body_rect = QRectF(cx - 21.0, cy - 18.0, 42.0, 36.0)
        painter.setBrush(QBrush(QColor("#1A1F33")))
        painter.setPen(QPen(QColor("#6AE3FF"), 2.0))
        painter.drawEllipse(body_rect)

        # Eyes matching current state
        eye_color = QColor("#6AE3FF")
        if state is PetState.CELEBRATE:
            eye_color = QColor("#FFE066")
        elif state is PetState.SNACK:
            eye_color = QColor("#7CFFA8")
        elif state is PetState.SLEEP:
            eye_color = QColor("#8D99AE")

        painter.setBrush(QBrush(eye_color))
        painter.setPen(Qt.PenStyle.NoPen)

        if state is PetState.SLEEP:
            painter.setPen(QPen(eye_color, 2.2))
            painter.drawLine(QPointF(cx - 11, cy - 2), QPointF(cx - 4, cy - 2))
            painter.drawLine(QPointF(cx + 4, cy - 2), QPointF(cx + 11, cy - 2))
            painter.setPen(QPen(QColor("#A8DADC"), 1.6))
            painter.drawText(QRectF(cx + 14, cy - 34, 28, 20), "zZ")
        else:
            painter.drawEllipse(QPointF(cx - 8.0, cy - 3.0), 4.5, 5.0)
            painter.drawEllipse(QPointF(cx + 8.0, cy - 3.0), 4.5, 5.0)
            # Glossy pupils
            painter.setBrush(QBrush(QColor("#FFFFFF")))
            painter.drawEllipse(QPointF(cx - 9.2, cy - 4.5), 1.5, 1.5)
            painter.drawEllipse(QPointF(cx + 6.8, cy - 4.5), 1.5, 1.5)

        # State decorations
        if state is PetState.SNACK:
            painter.setBrush(QBrush(QColor("#F4A261")))
            painter.setPen(QPen(QColor("#E76F51"), 1.5))
            painter.drawEllipse(QPointF(cx, cy + 12.0), 6.5, 5.5)
        elif state is PetState.CELEBRATE:
            sparkle_colors = (QColor("#FFE066"), QColor("#FF6B9D"), QColor("#6AE3FF"))
            for i, col in enumerate(sparkle_colors):
                angle = self._anim_phase + i * 2.1
                sx = cx + math.cos(angle) * 30.0
                sy = cy - 22.0 + math.sin(angle * 1.5) * 8.0
                painter.setBrush(QBrush(col))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(sx, sy), 3.2, 3.2)
