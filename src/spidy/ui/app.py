"""SpidyUIApp orchestrator launching DesktopPet, DashboardOverlay, SystemTray, and Brain."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication

from spidy.brain.brain import Brain
from spidy.core.config import ConfigManager
from spidy.core.core import SpidyCore
from spidy.core.events import (
    DashboardToggleEvent,
    LiveScreenToggledEvent,
    LocalOnlyToggledEvent,
    PetReactionEvent,
    VoiceStateChangedEvent,
)
from spidy.llm.router import LLMRouter
from spidy.memory.manager import MemoryManager
from spidy.observers.manager import ObserverManager
from spidy.skills.builtins import TimerSkill, register_builtin_skills
from spidy.skills.registry import SkillRegistry
from spidy.ui.bridge import AsyncEventBridge
from spidy.ui.dashboard import DashboardOverlay
from spidy.ui.games.block_puzzle import BlockPuzzleWindow
from spidy.ui.games.rps import RockPaperScissorsWindow
from spidy.ui.hotkey import GlobalHotkeyManager
from spidy.ui.pet import DesktopPet
from spidy.ui.tray import SystemTrayManager
from spidy.vision.manager import VisionManager
from spidy.voice.engine import VoiceEngine


class SpidyUIApp:
    """Coordinates Qt6 widgets with the background asyncio SpidyCore/Brain stack."""

    def __init__(
        self,
        *,
        config_path: Path = Path("config/spidy_config.yaml"),
        enable_hotkey: bool = True,
    ) -> None:
        self._config_path = config_path
        self._enable_hotkey = enable_hotkey

        self._core = SpidyCore(config_manager=ConfigManager(config_path=config_path))
        self._bridge = AsyncEventBridge(self._core.event_bus)
        self._observer_manager: ObserverManager | None = None
        self._memory_manager: MemoryManager | None = None
        self._vision_manager: VisionManager | None = None
        self._brain: Brain | None = None
        self._voice: VoiceEngine | None = None
        self._timer_skill: TimerSkill | None = None
        self._pet: DesktopPet | None = None
        self._dashboard: DashboardOverlay | None = None
        self._tray: SystemTrayManager | None = None
        self._hotkey: GlobalHotkeyManager | None = None
        self._rps_window: RockPaperScissorsWindow | None = None
        self._puzzle_window: BlockPuzzleWindow | None = None

    def start(self) -> None:
        """Start background core services and initialize Qt6 widgets."""
        self._bridge.start()
        self._bridge.submit_coro(self._core.start()).result(timeout=10.0)
        assert self._core.config is not None

        bus = self._core.event_bus
        cfg = self._core.config

        self._observer_manager = ObserverManager(event_bus=bus, config=cfg.observers)
        if cfg.observers.enabled:
            self._bridge.submit_coro(self._observer_manager.start())

        self._memory_manager = MemoryManager(config=cfg.memory) if cfg.memory.enabled else None
        self._vision_manager = (
            VisionManager(config=cfg.vision, event_bus=bus) if cfg.vision.enabled else None
        )

        router = LLMRouter(
            llm_config=cfg.llm,
            privacy_config=cfg.privacy,
            vision_config=cfg.vision,
            event_bus=bus,
            active_window_title_fn=lambda: (
                self._observer_manager.latest_snapshot.active_window.title
                if self._observer_manager is not None
                else ""
            ),
        )
        registry = SkillRegistry(event_bus=bus)
        registered = register_builtin_skills(
            registry,
            event_bus=bus,
            vision_manager=self._vision_manager,
            llm_router=router,
        )
        timer_skill = registered.get("timer")
        if isinstance(timer_skill, TimerSkill):
            self._timer_skill = timer_skill

        self._brain = Brain(
            event_bus=bus,
            llm_router=router,
            skill_registry=registry,
            memory=self._memory_manager,
            vision=self._vision_manager,
            observer_manager=self._observer_manager,
            live_screen_enabled=cfg.vision.live_screen_enabled,
            recall_top_k=cfg.memory.recall_top_k,
        )
        self._brain.attach()

        self._voice = VoiceEngine(event_bus=bus, config=self._core.config.voice)
        self._voice.attach()
        if self._core.config.voice.enabled:
            self._bridge.submit_coro(self._voice.start())

        self._pet = DesktopPet()
        self._pet.set_local_only(cfg.privacy.local_only)
        self._dashboard = DashboardOverlay(bridge=self._bridge, config=self._core.config)
        self._tray = SystemTrayManager(local_only=cfg.privacy.local_only)

        # Wire Pet -> Dashboard / Games / Quit
        self._pet.dashboard_toggle_requested.connect(
            lambda: self._bridge.publish(DashboardToggleEvent(source="pet"))
        )
        self._pet.rps_game_requested.connect(self._open_rps_game)
        self._pet.block_puzzle_requested.connect(self._open_block_puzzle)
        self._pet.live_screen_toggle_requested.connect(
            lambda enabled: self._bridge.publish(
                LiveScreenToggledEvent(source="pet", enabled=enabled)
            )
        )
        self._pet.local_only_toggle_requested.connect(
            lambda local_only: self._bridge.publish(
                LocalOnlyToggledEvent(source="pet", local_only=local_only)
            )
        )
        self._pet.quit_requested.connect(self.shutdown)

        # Wire Tray -> Pet / Dashboard / Privacy / Quit
        self._tray.toggle_pet_requested.connect(self._toggle_pet_visibility)
        self._tray.open_dashboard_requested.connect(
            lambda: self._bridge.publish(DashboardToggleEvent(source="tray", show=True))
        )
        self._tray.toggle_local_only_requested.connect(
            lambda local_only: self._bridge.publish(
                LocalOnlyToggledEvent(source="tray", local_only=local_only)
            )
        )
        self._tray.quit_requested.connect(self.shutdown)

        # Wire EventBus signals -> UI
        self._bridge.dashboard_toggled.connect(self._on_dashboard_toggled)
        self._bridge.pet_reaction.connect(self._on_pet_reaction)
        self._bridge.voice_state_changed.connect(self._on_voice_state_changed)
        self._bridge.live_screen_toggled.connect(
            lambda ev: self._pet.set_live_screen_enabled(ev.enabled) if self._pet else None
        )
        self._bridge.local_only_toggled.connect(self._on_local_only_toggled)
        self._dashboard.settings_updated.connect(self._on_settings_updated)

        if self._enable_hotkey:
            self._hotkey = GlobalHotkeyManager(
                callback=lambda: self._bridge.publish(DashboardToggleEvent(source="hotkey"))
            )
            self._hotkey.start()

        self._pet.show()
        self._tray.show()

    def _on_dashboard_toggled(self, event: DashboardToggleEvent) -> None:
        if self._dashboard is not None:
            self._dashboard.toggle_visibility(event.show)

    def _on_pet_reaction(self, event: PetReactionEvent) -> None:
        if self._pet is not None:
            self._pet.apply_reaction(event.reaction)

    def _on_voice_state_changed(self, event: VoiceStateChangedEvent) -> None:
        if self._pet is not None:
            self._pet.set_voice_state(event.current_state)

    def _on_local_only_toggled(self, event: LocalOnlyToggledEvent) -> None:
        if self._pet is not None:
            self._pet.set_local_only(event.local_only)
        if self._tray is not None:
            self._tray.set_local_only(event.local_only)

    def _on_settings_updated(self, payload: dict[str, Any]) -> None:
        if self._pet is not None and "calm_mode" in payload:
            desired_calm = bool(payload["calm_mode"])
            if self._pet.state_machine.calm_mode != desired_calm:
                self._pet.state_machine.toggle_calm_mode()

    def _toggle_pet_visibility(self) -> None:
        if self._pet is None or self._tray is None:
            return
        new_vis = not self._pet.isVisible()
        self._pet.setVisible(new_vis)
        self._tray.set_pet_visible(new_vis)

    def _open_rps_game(self) -> None:
        if self._rps_window is None:
            self._rps_window = RockPaperScissorsWindow(bridge=self._bridge)
        self._rps_window.show()
        self._rps_window.raise_()
        self._rps_window.activateWindow()

    def _open_block_puzzle(self) -> None:
        if self._puzzle_window is None:
            self._puzzle_window = BlockPuzzleWindow(bridge=self._bridge)
        self._puzzle_window.show()
        self._puzzle_window.raise_()
        self._puzzle_window.activateWindow()

    def shutdown(self) -> None:
        """Cleanly tear down hotkey, windows, brain, core, and Qt event loop."""
        if self._hotkey is not None:
            self._hotkey.stop()
        if self._timer_skill is not None:
            self._timer_skill.cancel_all()
        if self._voice is not None:
            if self._bridge.is_running:
                try:
                    self._bridge.submit_coro(self._voice.stop()).result(timeout=3.0)
                except Exception:  # noqa: BLE001
                    pass
            self._voice.detach()
        if self._observer_manager is not None and self._bridge.is_running:
            try:
                self._bridge.submit_coro(self._observer_manager.stop()).result(timeout=3.0)
            except Exception:  # noqa: BLE001
                pass
        if self._brain is not None:
            self._brain.detach()
        if self._bridge.is_running:
            try:
                self._bridge.submit_coro(self._core.stop()).result(timeout=5.0)
            except Exception:  # noqa: BLE001
                pass
            self._bridge.stop()
        if self._tray is not None:
            self._tray.hide()
        app = QApplication.instance()
        if app is not None:
            app.quit()


def run_ui_app(config_path: Path = Path("config/spidy_config.yaml")) -> int:
    """Create the QApplication, start SpidyUIApp, and enter the Qt6 event loop."""
    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    ui_app = SpidyUIApp(config_path=config_path)
    ui_app.start()
    return int(app.exec())
