"""Dark-mode glassmorphism Dashboard Overlay with animated status eyes, chat, and settings."""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spidy.core.config import SpidyConfig
from spidy.core.events import (
    BrainResponseReadyEvent,
    LiveScreenToggledEvent,
    LocalOnlyToggledEvent,
    PermissionDecisionEvent,
    PermissionRequestEvent,
    TimerCompletedEvent,
    TranscriptReadyEvent,
    UserInputEvent,
    VoiceControlEvent,
    VoiceState,
    VoiceStateChangedEvent,
)
from spidy.ui.bridge import AsyncEventBridge


class StatusEyesWidget(QWidget):
    """Animated expressive eyes reacting to idle, thinking, ready, and error states."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode: str = "idle"
        self._phase: float = 0.0
        self._blinking: bool = False
        self.setFixedSize(64, 28)

        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.update()

    def _tick(self) -> None:
        self._phase += 0.12
        # Periodic subtle blink when idle
        self._blinking = self._mode == "idle" and (int(self._phase * 10) % 75 in {0, 1})
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        colors = {
            "idle": QColor("#6AE3FF"),
            "detecting": QColor("#6AE3FF"),
            "listening": QColor("#3CE8B5"),
            "thinking": QColor("#B388FF"),
            "processing": QColor("#B388FF"),
            "speaking": QColor("#FFB74D"),
            "ready": QColor("#7CFFA8"),
            "error": QColor("#FF6B8B"),
        }
        col = colors.get(self._mode, QColor("#6AE3FF"))

        left_cx, right_cx, cy = 20.0, 44.0, 14.0
        if self._blinking:
            painter.setPen(QPen(col, 2.2))
            painter.drawLine(QPointF(left_cx - 6, cy), QPointF(left_cx + 6, cy))
            painter.drawLine(QPointF(right_cx - 6, cy), QPointF(right_cx + 6, cy))
            return

        pulsing = self._mode in {"thinking", "processing", "listening", "speaking"}
        pulse = 1.0 + (0.24 * math.sin(self._phase * 3.2) if pulsing else 0.0)
        rx = 6.5 * pulse
        ry = 7.2 * pulse

        # Soft glow ring
        glow = QColor(col)
        glow.setAlpha(65)
        painter.setBrush(QBrush(glow))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(left_cx, cy), rx + 3.0, ry + 3.0)
        painter.drawEllipse(QPointF(right_cx, cy), rx + 3.0, ry + 3.0)

        # Eye cores
        painter.setBrush(QBrush(col))
        painter.drawEllipse(QPointF(left_cx, cy), rx, ry)
        painter.drawEllipse(QPointF(right_cx, cy), rx, ry)

        # Pupils (shift horizontally when thinking)
        look_x = math.sin(self._phase * 2.0) * 2.2 if self._mode == "thinking" else 0.0
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        painter.drawEllipse(QPointF(left_cx - 1.5 + look_x, cy - 2.0), 2.0, 2.0)
        painter.drawEllipse(QPointF(right_cx - 1.5 + look_x, cy - 2.0), 2.0, 2.0)


class DashboardOverlay(QWidget):
    """Dark-mode glassmorphism floating overlay for chat and settings."""

    settings_updated = Signal(dict)

    def __init__(
        self,
        *,
        bridge: AsyncEventBridge | None = None,
        config: SpidyConfig | None = None,
        session_id: str = "ui-session",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._config = config or SpidyConfig()
        self._session_id = session_id
        self._messages: list[tuple[str, str]] = []
        self._pending_permission: PermissionRequestEvent | None = None
        self._drag_offset: QPointF | None = None
        self._voice_muted: bool = False
        self._mic_listening: bool = False
        self._live_screen_enabled: bool = bool(self._config.vision.live_screen_enabled)

        self.setWindowTitle("Spidy Dashboard")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(440, 560)

        self._build_ui()
        self._connect_bridge()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def status_eyes(self) -> StatusEyesWidget:
        return self._eyes

    @property
    def messages(self) -> list[tuple[str, str]]:
        return list(self._messages)

    @property
    def is_voice_muted(self) -> bool:
        return self._voice_muted

    @property
    def is_mic_listening(self) -> bool:
        return self._mic_listening

    @property
    def is_live_screen_enabled(self) -> bool:
        return self._live_screen_enabled

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)

        container = QFrame(self)
        container.setObjectName("glassContainer")
        container.setStyleSheet(
            "#glassContainer {"
            "  background-color: rgba(16, 20, 34, 236);"
            "  border: 1px solid rgba(106, 227, 255, 95);"
            "  border-radius: 16px;"
            "}"
            "QLabel { color: #E8ECF5; font-family: 'Segoe UI'; }"
            "QLineEdit {"
            "  background-color: rgba(28, 34, 56, 220); color: #F2F5FC;"
            "  border: 1px solid rgba(106, 227, 255, 70); border-radius: 10px;"
            "  padding: 8px 12px; font-size: 13px;"
            "}"
            "QPushButton {"
            "  background-color: #243054; color: #E8ECF5;"
            "  border: 1px solid #3B4E80; border-radius: 10px;"
            "  padding: 8px 14px; font-weight: 600;"
            "}"
            "QPushButton:hover { background-color: #2E3F6E; border-color: #6AE3FF; }"
            "QTabWidget::pane { border: none; background: transparent; }"
            "QTabBar::tab {"
            "  background: rgba(26, 32, 52, 180); color: #9AA6C5;"
            "  padding: 7px 16px; border-radius: 8px; margin-right: 6px;"
            "}"
            "QTabBar::tab:selected { background: rgba(106, 227, 255, 45); color: #7CE8FF; font-weight: 600; }"
        )
        outer.addWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(14, 12, 14, 14)
        root.setSpacing(10)

        # Header with animated status eyes
        header = QHBoxLayout()
        self._eyes = StatusEyesWidget(container)
        title = QLabel("Spidy")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #7CE8FF;")
        self._status_label = QLabel("Local • Ready")
        self._status_label.setStyleSheet("font-size: 11px; color: #9AA6C5;")

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_col.addWidget(title)
        title_col.addWidget(self._status_label)

        close_btn = QPushButton("×")
        close_btn.setFixedSize(30, 30)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; font-size: 18px; color: #9AA6C5; padding: 0; }"
            "QPushButton:hover { color: #FF6B8B; }"
        )
        close_btn.clicked.connect(self.hide)

        header.addWidget(self._eyes)
        header.addLayout(title_col)
        header.addStretch()
        header.addWidget(close_btn)
        root.addLayout(header)

        # Tabs: Chat + Settings
        self._tabs = QTabWidget(container)
        root.addWidget(self._tabs)

        self._tabs.addTab(self._build_chat_tab(), "Chat")
        self._tabs.addTab(self._build_settings_tab(), "Settings")

    def _build_chat_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setStyleSheet("background: transparent;")

        self._bubble_host = QWidget()
        self._bubble_host.setStyleSheet("background: transparent;")
        self._bubble_layout = QVBoxLayout(self._bubble_host)
        self._bubble_layout.setContentsMargins(2, 4, 2, 4)
        self._bubble_layout.setSpacing(8)
        self._bubble_layout.addStretch()

        self._scroll.setWidget(self._bubble_host)
        layout.addWidget(self._scroll, stretch=1)

        # Inline permission confirmation bar (hidden unless a Tier 1+ skill asks)
        self._perm_frame = QFrame()
        self._perm_frame.setStyleSheet(
            "QFrame { background-color: rgba(45, 36, 72, 220); "
            "border: 1px solid #B388FF; border-radius: 10px; padding: 6px; }"
        )
        perm_layout = QHBoxLayout(self._perm_frame)
        self._perm_label = QLabel("")
        self._perm_label.setWordWrap(True)
        allow_btn = QPushButton("Allow")
        allow_btn.clicked.connect(lambda: self._resolve_permission(True))
        deny_btn = QPushButton("Deny")
        deny_btn.clicked.connect(lambda: self._resolve_permission(False))
        perm_layout.addWidget(self._perm_label, stretch=1)
        perm_layout.addWidget(allow_btn)
        perm_layout.addWidget(deny_btn)
        self._perm_frame.hide()
        layout.addWidget(self._perm_frame)

        # Input row with Mic / Push-to-Talk and Voice Mute toggles
        input_row = QHBoxLayout()
        self._mic_btn = QPushButton("Mic")
        self._mic_btn.setToolTip("Push-to-Talk / Toggle Listening")
        self._mic_btn.clicked.connect(self.toggle_mic)

        self._mute_btn = QPushButton("Voice")
        self._mute_btn.setToolTip("Mute / Unmute Spoken Replies")
        self._mute_btn.clicked.connect(self.toggle_mute)

        self._live_screen_btn = QPushButton(
            "Screen: Live" if self._live_screen_enabled else "Screen: Off"
        )
        self._live_screen_btn.setToolTip("Toggle Live Screen context for Spidy")
        self._live_screen_btn.clicked.connect(self.toggle_live_screen)

        self._input = QLineEdit()
        self._input.setPlaceholderText("Ask Spidy anything or run a skill (e.g. 'help')...")
        self._input.returnPressed.connect(self.send_current_input)
        self._send_btn = QPushButton("Send")
        self._send_btn.clicked.connect(self.send_current_input)

        input_row.addWidget(self._mic_btn)
        input_row.addWidget(self._mute_btn)
        input_row.addWidget(self._live_screen_btn)
        input_row.addWidget(self._input, stretch=1)
        input_row.addWidget(self._send_btn)
        layout.addLayout(input_row)

        return tab

    def _build_settings_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 12, 6, 6)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self._url_input = QLineEdit(self._config.llm.ollama_base_url)
        self._model_input = QLineEdit(self._config.llm.ollama_model)
        self._local_only_chk = QCheckBox("Local-only privacy mode")
        self._local_only_chk.setChecked(self._config.privacy.local_only)
        self._local_only_chk.setStyleSheet("color: #E8ECF5;")

        self._gpu_chk = QCheckBox("Prefer GPU acceleration when available")
        self._gpu_chk.setChecked(self._config.device.prefer_gpu)
        self._gpu_chk.setStyleSheet("color: #E8ECF5;")

        self._calm_chk = QCheckBox("Pet sits calm (disable wandering)")
        self._calm_chk.setChecked(False)
        self._calm_chk.setStyleSheet("color: #E8ECF5;")

        form.addRow("Ollama URL:", self._url_input)
        form.addRow("Ollama Model:", self._model_input)
        form.addRow("", self._local_only_chk)
        form.addRow("", self._gpu_chk)
        form.addRow("", self._calm_chk)
        layout.addLayout(form)

        self._settings_status = QLabel("")
        self._settings_status.setStyleSheet("color: #7CFFA8; font-size: 12px;")
        layout.addWidget(self._settings_status)

        apply_btn = QPushButton("Apply Settings")
        apply_btn.clicked.connect(self.apply_settings)
        layout.addWidget(apply_btn)
        layout.addStretch()

        return tab

    def _connect_bridge(self) -> None:
        if self._bridge is None:
            return
        self._bridge.brain_response_ready.connect(self._on_brain_response)
        self._bridge.brain_thinking.connect(self._on_brain_thinking)
        self._bridge.permission_requested.connect(self._on_permission_requested)
        self._bridge.timer_completed.connect(self._on_timer_completed)
        self._bridge.voice_state_changed.connect(self._on_voice_state_changed)
        self._bridge.transcript_ready.connect(self._on_transcript_ready)
        self._bridge.live_screen_toggled.connect(self._on_live_screen_toggled)
        self._bridge.local_only_toggled.connect(self._on_local_only_toggled)

    def add_message(self, role: str, text: str) -> None:
        """Append a styled chat bubble to the scrollable conversation area."""
        self._messages.append((role, text))

        row = QHBoxLayout()
        bubble = QLabel(text)
        bubble.setWordWrap(True)
        bubble.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bubble.setMaximumWidth(320)

        if role == "user":
            bubble.setStyleSheet(
                "background-color: rgba(54, 96, 178, 220); color: #FFFFFF; "
                "border-radius: 12px; padding: 8px 12px; font-size: 13px;"
            )
            row.addStretch()
            row.addWidget(bubble)
        else:
            bubble.setStyleSheet(
                "background-color: rgba(32, 38, 62, 230); color: #E8ECF5; "
                "border: 1px solid rgba(106, 227, 255, 50); "
                "border-radius: 12px; padding: 8px 12px; font-size: 13px;"
            )
            row.addWidget(bubble)
            row.addStretch()

        # Insert before trailing stretch
        insert_idx = max(0, self._bubble_layout.count() - 1)
        self._bubble_layout.insertLayout(insert_idx, row)

        bar = self._scroll.verticalScrollBar()
        QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    def send_text(self, text: str) -> bool:
        """Submit `text` to Brain asynchronously via EventBus."""
        cleaned = text.strip()
        if not cleaned:
            return False

        self.add_message("user", cleaned)
        self._eyes.set_mode("thinking")
        self._status_label.setText("Thinking...")

        if self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(
                UserInputEvent(
                    source="dashboard",
                    text=cleaned,
                    session_id=self._session_id,
                )
            )
        return True

    def send_current_input(self) -> None:
        text = self._input.text()
        if self.send_text(text):
            self._input.clear()

    def _on_brain_thinking(self, thinking: bool) -> None:
        if thinking:
            self._eyes.set_mode("thinking")
            self._status_label.setText("Thinking...")

    def _on_brain_response(self, event: BrainResponseReadyEvent) -> None:
        if event.session_id != self._session_id:
            return
        self.add_message("assistant", event.text)
        has_error = bool(event.metadata.get("llm_error") or event.metadata.get("permission_denied"))
        self._eyes.set_mode("error" if has_error else "ready")
        self._status_label.setText("Local • Ready")

    def _on_permission_requested(self, event: PermissionRequestEvent) -> None:
        self._pending_permission = event
        self._perm_label.setText(
            f"[{event.tier}] Allow '{event.skill_name}'? ({event.description})"
        )
        self._perm_frame.show()

    def _resolve_permission(self, approved: bool) -> None:
        req = self._pending_permission
        self._pending_permission = None
        self._perm_frame.hide()
        if req is not None and self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(
                PermissionDecisionEvent(
                    source="dashboard",
                    request_id=req.request_id,
                    approved=approved,
                    remember_for_session=True,
                )
            )

    def _on_timer_completed(self, event: TimerCompletedEvent) -> None:
        self.add_message("assistant", f"[Timer Complete] '{event.label}' finished!")

    def toggle_mic(self) -> bool:
        """Toggle Push-to-Talk microphone listening via EventBus."""
        self._mic_listening = not self._mic_listening
        self._mic_btn.setText("Stop" if self._mic_listening else "Mic")
        if self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(
                VoiceControlEvent(
                    source="dashboard",
                    action="toggle_ptt",
                    session_id=self._session_id,
                )
            )
        return self._mic_listening

    def toggle_mute(self) -> bool:
        """Toggle spoken TTS mute state via EventBus."""
        self._voice_muted = not self._voice_muted
        self._mute_btn.setText("Muted" if self._voice_muted else "Voice")
        if self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(
                VoiceControlEvent(
                    source="dashboard",
                    action="toggle_mute",
                    muted=self._voice_muted,
                    session_id=self._session_id,
                )
            )
        return self._voice_muted

    def _on_voice_state_changed(self, event: VoiceStateChangedEvent) -> None:
        state = event.current_state
        self._mic_listening = state is VoiceState.LISTENING
        self._mic_btn.setText("Stop" if self._mic_listening else "Mic")

        mode_map = {
            VoiceState.SLEEPING: ("idle", "Local • Ready"),
            VoiceState.DETECTING: ("detecting", "Voice • Wake Word Active"),
            VoiceState.LISTENING: ("listening", "Voice • Listening..."),
            VoiceState.PROCESSING: ("processing", "Voice • Transcribing..."),
            VoiceState.SPEAKING: ("speaking", "Voice • Speaking..."),
        }
        eye_mode, label = mode_map.get(state, ("idle", "Local • Ready"))
        self._eyes.set_mode(eye_mode)
        self._status_label.setText(label)

    def _on_transcript_ready(self, event: TranscriptReadyEvent) -> None:
        if event.session_id == self._session_id and event.text.strip():
            self.add_message("user", event.text)

    def toggle_live_screen(self) -> bool:
        """Toggle Live Screen understanding on/off and publish LiveScreenToggledEvent."""
        self._live_screen_enabled = not self._live_screen_enabled
        self._live_screen_btn.setText(
            "Screen: Live" if self._live_screen_enabled else "Screen: Off"
        )
        if self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(
                LiveScreenToggledEvent(
                    source="dashboard",
                    enabled=self._live_screen_enabled,
                )
            )
        return self._live_screen_enabled

    def _on_live_screen_toggled(self, event: LiveScreenToggledEvent) -> None:
        self._live_screen_enabled = bool(event.enabled)
        self._live_screen_btn.setText(
            "Screen: Live" if self._live_screen_enabled else "Screen: Off"
        )

    def _on_local_only_toggled(self, event: LocalOnlyToggledEvent) -> None:
        self._local_only_chk.setChecked(bool(event.local_only))

    def toggle_local_only(self) -> bool:
        """Toggle runtime local_only privacy mode and publish LocalOnlyToggledEvent."""
        new_val = not self._local_only_chk.isChecked()
        self._local_only_chk.setChecked(new_val)
        if self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(LocalOnlyToggledEvent(source="dashboard", local_only=new_val))
        return new_val

    def apply_settings(self) -> dict[str, Any]:
        """Collect settings from the Settings tab and emit settings_updated."""
        payload = {
            "ollama_base_url": self._url_input.text().strip(),
            "ollama_model": self._model_input.text().strip(),
            "local_only": self._local_only_chk.isChecked(),
            "prefer_gpu": self._gpu_chk.isChecked(),
            "calm_mode": self._calm_chk.isChecked(),
        }
        self._settings_status.setText("Settings applied.")
        self.settings_updated.emit(payload)
        if self._bridge is not None and self._bridge.is_running:
            self._bridge.publish(
                LocalOnlyToggledEvent(source="dashboard", local_only=bool(payload["local_only"]))
            )
        return payload

    def toggle_visibility(self, show: bool | None = None) -> bool:
        """Show, hide, or toggle the Dashboard overlay. Returns new visibility."""
        target = (not self.isVisible()) if show is None else show
        if target:
            self.show()
            self.raise_()
            self.activateWindow()
            self._input.setFocus()
        else:
            self.hide()
        return target

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= 54:
            self._drag_offset = event.globalPosition() - QPointF(self.x(), self.y())
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            pos = event.globalPosition() - self._drag_offset
            self.move(int(pos.x()), int(pos.y()))
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)
