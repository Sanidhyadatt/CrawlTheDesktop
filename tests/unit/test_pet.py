"""Headless PySide6 unit tests for DesktopPet state machine, physics clamping, and widget."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent

from spidy.ui.pet import DesktopPet, PetPhysics, PetState, PetStateMachine, ScreenRect


def test_pet_state_machine_all_six_states_and_calm_mode() -> None:
    sm = PetStateMachine(calm_mode=False)
    assert sm.state is PetState.IDLE

    # Idle -> Walk after 5s when not calm
    sm.tick(5.1)
    assert sm.state is PetState.WALK

    # Toggle calm mode forces Walk -> Idle
    assert sm.toggle_calm_mode() is True
    assert sm.state is PetState.IDLE

    # Prolonged idle in calm mode -> Sleep
    sm.tick(20.5)
    assert sm.state is PetState.SLEEP

    # Timed snack -> returns to Idle after duration
    sm.trigger_snack(duration=2.0)
    assert sm.state is PetState.SNACK
    sm.tick(2.1)
    assert sm.state is PetState.IDLE

    # Reactions cover celebrate and swing
    assert sm.apply_reaction("win") is PetState.CELEBRATE
    assert sm.apply_reaction("tie") is PetState.SWING


def test_pet_physics_gravity_throw_and_multi_monitor_clamping() -> None:
    monitors = [
        ScreenRect(0.0, 0.0, 1920.0, 1080.0),
        ScreenRect(1920.0, 0.0, 1920.0, 1080.0),
    ]
    physics = PetPhysics(x=200.0, y=100.0, width=96.0, height=96.0)

    # Drag & throw rightwards
    physics.start_drag()
    physics.update_drag(260.0, 120.0, dt=0.05)
    physics.release_drag()
    assert physics.vx > 0

    # Simulate falling under gravity until landing on floor
    for _ in range(120):
        physics.step(0.033, monitors)
    assert physics.y <= 1080.0 - 96.0
    assert physics.on_ground is True

    # Move onto second monitor and verify clamping respects second monitor bounds
    physics.x = 3900.0  # past right edge of second monitor (3840)
    physics.y = -50.0  # above top edge
    hit_x, hit_y = physics.clamp_to_screens(monitors)
    assert hit_x is True
    assert hit_y is True
    assert physics.x == 3840.0 - 96.0
    assert physics.y == 0.0


def test_desktop_pet_widget_flags_vector_fallback_click_and_menu(
    qapp: object, tmp_path: Path
) -> None:
    pet = DesktopPet(sprite_dir=tmp_path / "no_sprites")
    flags = pet.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.Tool)
    assert pet.using_vector_fallback is True

    # Render headlessly across states to ensure QPainter fallback has no errors
    for state in PetState:
        pet.state_machine.set_state(state)
        pet.repaint()

    # Left click without drag emits dashboard_toggle_requested
    toggled: list[bool] = []
    pet.dashboard_toggle_requested.connect(lambda: toggled.append(True))

    pos = QPointF(40.0, 40.0)
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    pet.mousePressEvent(press)
    pet.mouseReleaseEvent(release)
    assert toggled == [True]

    # Context menu contains all required items
    menu = pet.build_context_menu()
    texts = [a.text() for a in menu.actions() if a.text()]
    assert "Open Dashboard" in texts
    assert "Sit Calm" in texts
    assert "Eat a Snack" in texts
    assert "Games" in texts
    assert "Quit" in texts

    pet.close()


def test_desktop_pet_loads_png_sprites_when_present(qapp: object, tmp_path: Path) -> None:
    sprite_dir = tmp_path / "sprites"
    sprite_dir.mkdir()
    img = QImage(32, 32, QImage.Format.Format_ARGB32)
    img.fill(QColor("#6AE3FF"))
    img.save(str(sprite_dir / "idle.png"))

    pet = DesktopPet(sprite_dir=sprite_dir)
    assert pet.using_vector_fallback is False
    pet.repaint()
    pet.close()
