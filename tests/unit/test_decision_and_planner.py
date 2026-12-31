"""Unit tests for DecisionEngine, Planner, and ToolRouter."""

from __future__ import annotations

from spidy.brain.decision import DecisionEngine, DecisionRoute
from spidy.brain.intent import IntentClassifier
from spidy.brain.planner import Planner, StepAction, ToolRouter
from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from spidy.llm.router import LLMRouter
from spidy.skills.builtins import GreetSkill, TimeSkill
from spidy.skills.permissions import PermissionGate
from spidy.skills.registry import SkillRegistry


class FakeLLMProvider(LLMProvider):
    def __init__(self, reply: str = "Mock LLM reply", fail: bool = False) -> None:
        self._reply = reply
        self._fail = fail

    @property
    def name(self) -> str:
        return "fake_local"

    @property
    def is_local(self) -> bool:
        return True

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        if self._fail:
            raise LLMProviderError("Ollama offline")
        return LLMResponse(content=self._reply, model="mock-model", provider=self.name)

    async def health_check(self) -> bool:
        return not self._fail


def test_decision_routes_all_four_outcomes() -> None:
    classifier = IntentClassifier()
    engine = DecisionEngine()

    # SKILL
    d_skill = engine.decide(classifier.classify("what time is it?"))
    assert d_skill.route is DecisionRoute.SKILL
    assert d_skill.skill_name == "time"

    # LLM_DIRECT
    d_llm = engine.decide(classifier.classify("Tell me a fun fact about spiders"))
    assert d_llm.route is DecisionRoute.LLM_DIRECT

    # CLARIFY (missing required entity)
    d_clarify = engine.decide(classifier.classify("set a timer"))
    assert d_clarify.route is DecisionRoute.CLARIFY
    assert d_clarify.message is not None

    # REJECT
    d_reject = engine.decide(classifier.classify("format c:"))
    assert d_reject.route is DecisionRoute.REJECT
    assert d_reject.message is not None


async def test_planner_and_tool_router_execute_skill_and_llm() -> None:
    registry = SkillRegistry(permission_gate=PermissionGate())
    registry.register(GreetSkill())
    registry.register(TimeSkill())

    llm_router = LLMRouter(providers=[FakeLLMProvider("42 is the answer.")])
    planner = Planner()
    tool_router = ToolRouter(skill_registry=registry, llm_router=llm_router)
    engine = DecisionEngine()
    classifier = IntentClassifier()

    # Skill plan
    plan_skill = planner.create_plan(engine.decide(classifier.classify("hello")))
    assert len(plan_skill.steps) == 1
    assert plan_skill.steps[0].action is StepAction.INVOKE_SKILL
    res_skill = await tool_router.execute_plan(plan_skill, session_id="s1", messages=[])
    assert res_skill.success is True
    assert res_skill.skill_used == "greet"
    assert "Spidy" in res_skill.text

    # LLM plan
    plan_llm = planner.create_plan(engine.decide(classifier.classify("what is the answer?")))
    assert plan_llm.steps[0].action is StepAction.INVOKE_LLM
    res_llm = await tool_router.execute_plan(
        plan_llm,
        session_id="s1",
        messages=[LLMMessage(role="user", content="what is the answer?")],
    )
    assert res_llm.success is True
    assert res_llm.text == "42 is the answer."


async def test_tool_router_gracefully_handles_offline_llm() -> None:
    registry = SkillRegistry()
    llm_router = LLMRouter(providers=[FakeLLMProvider(fail=True)])
    planner = Planner()
    tool_router = ToolRouter(skill_registry=registry, llm_router=llm_router)

    decision = DecisionEngine().decide(IntentClassifier().classify("tell me a joke"))
    plan = planner.create_plan(decision)
    res = await tool_router.execute_plan(
        plan,
        session_id="s1",
        messages=[LLMMessage(role="user", content="tell me a joke")],
    )

    assert res.success is False
    assert "Ollama offline" in res.text
