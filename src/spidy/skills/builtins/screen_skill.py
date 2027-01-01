"""Tier 0 ScreenSkill — describes the current screen via Gemini Vision or local OCR fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from spidy.skills.permissions import BaseSkill, PermissionTier, SkillResult
from spidy.vision.manager import VisionManager

if TYPE_CHECKING:
    from spidy.llm.router import LLMRouter


class ScreenSkill(BaseSkill):
    """Reads and describes what is currently visible on the user's screen (Tier 0).

    Only captures and sends a screenshot when the user explicitly asks about the
    screen (never during background polling). Uses Gemini Vision (1280px JPEG,
    skipping EasyOCR) when cloud routing is allowed, and falls back to local
    EasyOCR + Ollama when offline, `local_only`, or on sensitive windows.
    """

    def __init__(
        self,
        vision_manager: VisionManager | None = None,
        llm_router: LLMRouter | None = None,
    ) -> None:
        self._vision = vision_manager or VisionManager()
        self._llm_router = llm_router

    @property
    def name(self) -> str:
        return "screen"

    @property
    def description(self) -> str:
        return "Describe the active window and visible text on your screen."

    @property
    def permission_tier(self) -> PermissionTier:
        return PermissionTier.T0

    async def execute(self, **kwargs: Any) -> SkillResult:
        active_window_only = bool(kwargs.get("active_window_only", False))
        prompt = str(kwargs.get("prompt") or "What is on my screen right now?").strip()
        session_id = str(kwargs.get("session_id") or "default")

        if self._llm_router is not None:
            info = await self._vision.describe_screen_with_llm(
                self._llm_router,
                prompt=prompt,
                active_window_only=active_window_only,
                session_id=session_id,
            )
        else:
            info = await self._vision.describe_screen(active_window_only=active_window_only)

        return SkillResult(
            success=True,
            output=str(info["summary"]),
            data=info,
        )
