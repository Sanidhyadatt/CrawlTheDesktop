"""Planner and ToolRouter converting Decisions into ordered execution steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from spidy.brain.decision import Decision, DecisionRoute
from spidy.llm.base import LLMMessage, LLMProviderError
from spidy.llm.router import LLMRouter
from spidy.skills.permissions import PermissionDeniedError
from spidy.skills.registry import SkillRegistry


class StepAction(str, Enum):
    """Atomic action kinds inside an ExecutionPlan."""

    INVOKE_SKILL = "INVOKE_SKILL"
    INVOKE_LLM = "INVOKE_LLM"
    RESPOND_DIRECT = "RESPOND_DIRECT"


@dataclass(frozen=True)
class ExecutionStep:
    """Single ordered step in an ExecutionPlan."""

    action: StepAction
    target: str
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class ExecutionPlan:
    """Ordered sequence of ExecutionSteps produced by Planner."""

    decision: Decision
    steps: tuple[ExecutionStep, ...]


@dataclass(frozen=True)
class ToolExecutionResult:
    """Aggregated outcome from executing an ExecutionPlan via ToolRouter."""

    text: str
    route: DecisionRoute
    skill_used: str | None = None
    success: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


class Planner:
    """Converts a Decision into an ordered ExecutionPlan."""

    def create_plan(self, decision: Decision) -> ExecutionPlan:
        """Build an ordered ExecutionPlan for the given Decision."""
        if decision.route is DecisionRoute.SKILL and decision.skill_name:
            step = ExecutionStep(
                action=StepAction.INVOKE_SKILL,
                target=decision.skill_name,
                params=dict(decision.params),
                description=f"Invoke skill '{decision.skill_name}'",
            )
            return ExecutionPlan(decision=decision, steps=(step,))

        if decision.route is DecisionRoute.LLM_DIRECT:
            step = ExecutionStep(
                action=StepAction.INVOKE_LLM,
                target="llm_router",
                description="Generate completion via LLMRouter",
            )
            return ExecutionPlan(decision=decision, steps=(step,))

        # CLARIFY or REJECT -> direct response step
        fallback_msg = (
            decision.message
            or (
                "I cannot fulfill that request."
                if decision.route is DecisionRoute.REJECT
                else "Could you clarify what you'd like me to do?"
            )
        )
        step = ExecutionStep(
            action=StepAction.RESPOND_DIRECT,
            target=decision.route.value.lower(),
            params={"message": fallback_msg},
            description=f"Direct response ({decision.route.value})",
        )
        return ExecutionPlan(decision=decision, steps=(step,))


class ToolRouter:
    """Executes an ExecutionPlan against SkillRegistry and LLMRouter."""

    def __init__(
        self,
        *,
        skill_registry: SkillRegistry,
        llm_router: LLMRouter,
    ) -> None:
        self._skill_registry = skill_registry
        self._llm_router = llm_router

    async def execute_plan(
        self,
        plan: ExecutionPlan,
        *,
        session_id: str,
        messages: list[LLMMessage],
    ) -> ToolExecutionResult:
        """Execute each step in order and return the final ToolExecutionResult."""
        outputs: list[str] = []
        skill_used: str | None = None
        success = True
        metadata: dict[str, Any] = {}

        for step in plan.steps:
            if step.action is StepAction.RESPOND_DIRECT:
                outputs.append(str(step.params.get("message", "")))

            elif step.action is StepAction.INVOKE_SKILL:
                skill_used = step.target
                try:
                    result = await self._skill_registry.execute(
                        step.target,
                        session_id=session_id,
                        **step.params,
                    )
                    outputs.append(result.output)
                    success = success and result.success
                    if result.data:
                        metadata["skill_data"] = result.data
                except PermissionDeniedError as exc:
                    outputs.append(str(exc))
                    success = False
                    metadata["permission_denied"] = True

            elif step.action is StepAction.INVOKE_LLM:
                try:
                    response = await self._llm_router.chat(
                        messages,
                        session_id=session_id,
                    )
                    outputs.append(response.content)
                    metadata["provider"] = response.provider
                    metadata["model"] = response.model
                    metadata["latency_ms"] = response.latency_ms
                except LLMProviderError as exc:
                    outputs.append(
                        f"I couldn't reach the local LLM right now ({exc}). "
                        "Built-in local skills (like 'time', 'note', 'timer', 'help') still work!"
                    )
                    success = False
                    metadata["llm_error"] = str(exc)

        return ToolExecutionResult(
            text="\n".join(o for o in outputs if o),
            route=plan.decision.route,
            skill_used=skill_used,
            success=success,
            metadata=metadata,
        )
