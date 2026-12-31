"""CLI entrypoint for Spidy (`python -m spidy.main --text-mode`)."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path

from spidy.brain.brain import Brain
from spidy.core.config import ConfigManager
from spidy.core.core import SpidyCore
from spidy.core.events import (
    AssistantResponseEvent,
    PermissionDecisionEvent,
    PermissionRequestEvent,
    TimerCompletedEvent,
    UserInputEvent,
)
from spidy.llm.router import LLMRouter
from spidy.skills.builtins import TimerSkill, register_builtin_skills
from spidy.skills.registry import SkillRegistry


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Spidy."""
    parser = argparse.ArgumentParser(
        prog="spidy",
        description="Spidy — local-first, event-driven desktop assistant.",
    )
    parser.add_argument(
        "--text-mode",
        action="store_true",
        help="Run Spidy in interactive terminal text chat mode.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/spidy_config.yaml"),
        help="Path to YAML configuration file.",
    )
    return parser.parse_args(argv)


async def run_text_mode(
    *,
    config_path: Path = Path("config/spidy_config.yaml"),
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    llm_router: LLMRouter | None = None,
) -> None:
    """Boot SpidyCore, attach Brain & Skills via EventBus, and run interactive chat."""
    core = SpidyCore(config_manager=ConfigManager(config_path=config_path))
    await core.start()
    assert core.config is not None

    bus = core.event_bus
    router = llm_router or LLMRouter(
        llm_config=core.config.llm,
        privacy_config=core.config.privacy,
        event_bus=bus,
    )
    registry = SkillRegistry(event_bus=bus)
    registered = register_builtin_skills(registry, event_bus=bus)
    brain = Brain(event_bus=bus, llm_router=router, skill_registry=registry)
    brain.attach()

    session_id = brain.conversation_manager.start_session()

    def _on_response(event: AssistantResponseEvent) -> None:
        if event.session_id == session_id:
            output_fn(f"Spidy> {event.text}")

    def _on_timer_done(event: TimerCompletedEvent) -> None:
        output_fn(f"\n[Timer Complete] '{event.label}' finished!")

    async def _on_permission_request(event: PermissionRequestEvent) -> None:
        prompt = (
            f"[Permission {event.tier}] Allow '{event.skill_name}' "
            f"({event.description})? [y/N]: "
        )
        try:
            answer = await asyncio.to_thread(input_fn, prompt)
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        approved = answer.strip().lower() in {"y", "yes"}
        await bus.publish(
            PermissionDecisionEvent(
                source="cli",
                request_id=event.request_id,
                approved=approved,
                remember_for_session=True,
            )
        )

    bus.subscribe(AssistantResponseEvent, _on_response)
    bus.subscribe(TimerCompletedEvent, _on_timer_done)
    bus.subscribe(PermissionRequestEvent, _on_permission_request)

    output_fn(
        f"Spidy text mode ready (model={core.config.llm.ollama_model}). "
        "Type 'help' for skills or 'exit' to quit."
    )

    try:
        while True:
            try:
                user_text = await asyncio.to_thread(input_fn, "You> ")
            except (EOFError, KeyboardInterrupt):
                output_fn("\nGoodbye!")
                break

            stripped = user_text.strip()
            if stripped.lower() in {"exit", "quit"}:
                output_fn("Goodbye!")
                break

            await bus.publish(
                UserInputEvent(
                    source="cli",
                    text=stripped,
                    session_id=session_id,
                )
            )
    finally:
        timer_skill = registered.get("timer")
        if isinstance(timer_skill, TimerSkill):
            timer_skill.cancel_all()
        brain.conversation_manager.end_session(session_id)
        brain.detach()
        await core.stop()


def main(argv: Sequence[str] | None = None) -> int:
    """Synchronous CLI/UI entrypoint.

    - `--text-mode`: runs interactive terminal chat over EventBus.
    - default (no `--text-mode`): launches the PySide6 Desktop Pet, Dashboard, and System Tray,
      degrading gracefully if PySide6 is not installed.
    """
    args = parse_args(argv)
    if args.text_mode:
        asyncio.run(run_text_mode(config_path=args.config))
        return 0

    try:
        from spidy.ui.app import run_ui_app
    except ImportError as exc:
        print(
            f"PySide6 UI dependencies are unavailable ({exc}). "
            "Install PySide6 or run with `python -m spidy.main --text-mode`."
        )
        return 1

    return run_ui_app(config_path=args.config)


if __name__ == "__main__":
    raise SystemExit(main())
