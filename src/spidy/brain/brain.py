"""Brain orchestrator connecting EventBus, cognitive pipeline, skills, LLM, and optional ABC slots."""

from __future__ import annotations

from spidy.brain.conversation import ConversationManager
from spidy.brain.decision import DecisionEngine
from spidy.brain.intent import IntentClassifier
from spidy.brain.interfaces import (
    KnowledgeInterface,
    LearningInterface,
    MemoryInterface,
    VisionInterface,
)
from spidy.brain.planner import Planner, ToolRouter
from spidy.core.event_bus import EventBus
from spidy.core.events import (
    AssistantResponseEvent,
    BrainResponseReadyEvent,
    DecisionMadeEvent,
    IntentClassifiedEvent,
    UserInputEvent,
)
from spidy.llm.router import LLMRouter
from spidy.skills.registry import SkillRegistry


class Brain:
    """Central cognitive coordinator wired exclusively through EventBus.

    Optional companion slots (`memory`, `vision`, `knowledge`, `learning`) are
    typed against the ABCs in `spidy.brain.interfaces` and default to `None`.
    """

    def __init__(
        self,
        *,
        event_bus: EventBus,
        llm_router: LLMRouter,
        skill_registry: SkillRegistry,
        intent_classifier: IntentClassifier | None = None,
        conversation_manager: ConversationManager | None = None,
        decision_engine: DecisionEngine | None = None,
        planner: Planner | None = None,
        tool_router: ToolRouter | None = None,
        memory: MemoryInterface | None = None,
        vision: VisionInterface | None = None,
        knowledge: KnowledgeInterface | None = None,
        learning: LearningInterface | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._llm_router = llm_router
        self._skill_registry = skill_registry
        self._intent_classifier = intent_classifier or IntentClassifier()
        self._conversation_manager = conversation_manager or ConversationManager()
        self._decision_engine = decision_engine or DecisionEngine()
        self._planner = planner or Planner()
        self._tool_router = tool_router or ToolRouter(
            skill_registry=skill_registry,
            llm_router=llm_router,
        )

        # Optional companion slots typed against brain ABCs (Rule 3)
        self.memory: MemoryInterface | None = memory
        self.vision: VisionInterface | None = vision
        self.knowledge: KnowledgeInterface | None = knowledge
        self.learning: LearningInterface | None = learning

        self._attached = False

    @property
    def conversation_manager(self) -> ConversationManager:
        return self._conversation_manager

    @property
    def is_attached(self) -> bool:
        return self._attached

    def attach(self) -> None:
        """Subscribe Brain to UserInputEvent on EventBus."""
        if not self._attached:
            self._event_bus.subscribe(UserInputEvent, self.handle_user_input)
            self._attached = True

    def detach(self) -> None:
        """Unsubscribe Brain from EventBus."""
        if self._attached:
            self._event_bus.unsubscribe(UserInputEvent, self.handle_user_input)
            self._attached = False

    async def handle_user_input(self, event: UserInputEvent) -> AssistantResponseEvent:
        """Process a single UserInputEvent and publish AssistantResponseEvent."""
        session_id = event.session_id
        intent_result = self._intent_classifier.classify(event.text)

        await self._event_bus.publish(
            IntentClassifiedEvent(
                source="brain",
                session_id=session_id,
                intent=intent_result.intent,
                confidence=intent_result.confidence,
                entities=dict(intent_result.entities),
            )
        )

        # Handle session-reset intent locally
        if intent_result.intent == "clear_context":
            self._conversation_manager.clear_session(session_id)
            response_event = AssistantResponseEvent(
                source="brain",
                text="Conversation context cleared.",
                session_id=session_id,
                route="DIRECT",
                intent=intent_result.intent,
            )
            await self._event_bus.publish(response_event)
            await self._event_bus.publish(
                BrainResponseReadyEvent(
                    source="brain",
                    text=response_event.text,
                    session_id=session_id,
                    route=response_event.route,
                    intent=response_event.intent,
                )
            )
            return response_event

        self._conversation_manager.add_turn(session_id, "user", event.text)

        decision = self._decision_engine.decide(intent_result)
        await self._event_bus.publish(
            DecisionMadeEvent(
                source="brain",
                session_id=session_id,
                route=decision.route.value,
                intent=decision.intent,
                reason=decision.reason,
            )
        )

        plan = self._planner.create_plan(decision)
        messages = self._conversation_manager.get_llm_messages(session_id)
        exec_result = await self._tool_router.execute_plan(
            plan,
            session_id=session_id,
            messages=messages,
        )

        self._conversation_manager.add_turn(session_id, "assistant", exec_result.text)

        response_event = AssistantResponseEvent(
            source="brain",
            text=exec_result.text,
            session_id=session_id,
            route=exec_result.route.value,
            intent=intent_result.intent,
            skill_used=exec_result.skill_used,
            metadata=dict(exec_result.metadata),
        )
        await self._event_bus.publish(response_event)
        await self._event_bus.publish(
            BrainResponseReadyEvent(
                source="brain",
                text=exec_result.text,
                session_id=session_id,
                route=exec_result.route.value,
                intent=intent_result.intent,
                skill_used=exec_result.skill_used,
                metadata=dict(exec_result.metadata),
            )
        )
        return response_event
