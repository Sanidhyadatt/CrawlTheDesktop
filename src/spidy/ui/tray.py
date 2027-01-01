"""System tray icon and menu for Spidy (Show/Hide Pet, Open Dashboard, Quit)."""

from __future__ import annotations

from PySide6.QtCore import QObject, QPointF, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def create_spidy_icon(size: int = 64) -> QIcon:
    """Programmatically paint a crisp spider icon for the system tray."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    cx = size * 0.5
    cy = size * 0.52

    painter.setPen(QPen(QColor("#6AE3FF"), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for side in (-1, 1):
        for idx in range(4):
            y_off = -10.0 + idx * 7.0
            painter.drawLine(
                QPointF(cx + side * 10, cy + y_off * 0.4),
                QPointF(cx + side * 24, cy + y_off),
            )

    painter.setBrush(QBrush(QColor("#1A1F33")))
    painter.setPen(QPen(QColor("#6AE3FF"), 2.5))
    painter.drawEllipse(QPointF(cx, cy), 15.0, 13.0)

    painter.setBrush(QBrush(QColor("#6AE3FF")))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QPointF(cx - 5.5, cy - 2.0), 3.0, 3.0)
    painter.drawEllipse(QPointF(cx + 5.5, cy - 2.0), 3.0, 3.0)
    painter.end()

    return QIcon(pixmap)


class SystemTrayManager(QObject):
    """Manages Spidy's QSystemTrayIcon with Show/Hide Pet, Open Dashboard, and Quit."""

    toggle_pet_requested = Signal()
    open_dashboard_requested = Signal()
    toggle_local_only_requested = Signal(bool)
    quit_requested = Signal()

    def __init__(self, *, local_only: bool = False, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._local_only = local_only
        self._tray = QSystemTrayIcon(create_spidy_icon(), self)
        self._tray.setToolTip("Spidy Desktop Assistant")

        self._menu = QMenu()
        self._toggle_pet_action = QAction("Hide Pet", self._menu)
        self._toggle_pet_action.triggered.connect(self.toggle_pet_requested.emit)
        self._menu.addAction(self._toggle_pet_action)

        self._open_dashboard_action = QAction("Open Dashboard", self._menu)
        self._open_dashboard_action.triggered.connect(self.open_dashboard_requested.emit)
        self._menu.addAction(self._open_dashboard_action)

        self._local_only_action = QAction(
            "Local-Only Mode: On" if local_only else "Local-Only Mode: Off",
            self._menu,
        )
        self._local_only_action.triggered.connect(self._on_toggle_local_only)
        self._menu.addAction(self._local_only_action)

        self._menu.addSeparator()
        self._quit_action = QAction("Quit", self._menu)
        self._quit_action.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(self._quit_action)

        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(self._on_activated)

    @property
    def tray_icon(self) -> QSystemTrayIcon:
        return self._tray

    @property
    def menu(self) -> QMenu:
        return self._menu

    def set_pet_visible(self, visible: bool) -> None:
        self._toggle_pet_action.setText("Hide Pet" if visible else "Show Pet")

    def set_local_only(self, local_only: bool) -> None:
        self._local_only = bool(local_only)
        self._local_only_action.setText(
            "Local-Only Mode: On" if self._local_only else "Local-Only Mode: Off"
        )

    def _on_toggle_local_only(self) -> None:
        self.set_local_only(not self._local_only)
        self.toggle_local_only_requested.emit(self._local_only)

    def show(self) -> bool:
        """Show the system tray icon if supported by the current platform."""
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()
            return True
        return False

    def hide(self) -> None:
        self._tray.hide()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in {
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        }:
            self.open_dashboard_requested.emit()
