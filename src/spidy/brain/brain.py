"""Brain orchestrator connecting EventBus, cognitive pipeline, skills, LLM, and optional ABC slots."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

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
    LiveScreenToggledEvent,
    LocalOnlyToggledEvent,
    MemoryRecalledEvent,
    UserInputEvent,
)
from spidy.llm.base import LLMMessage
from spidy.llm.router import LLMRouter
from spidy.skills.registry import SkillRegistry

if TYPE_CHECKING:
    from spidy.observers.manager import ObserverManager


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
        observer_manager: ObserverManager | None = None,
        live_screen_enabled: bool = False,
        recall_top_k: int = 5,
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
        self._observer_manager = observer_manager
        self._recall_top_k = recall_top_k
        self.live_screen_enabled: bool = live_screen_enabled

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
        """Subscribe Brain to UserInputEvent, LiveScreenToggledEvent, and LocalOnlyToggledEvent."""
        if not self._attached:
            self._event_bus.subscribe(UserInputEvent, self.handle_user_input)
            self._event_bus.subscribe(LiveScreenToggledEvent, self._on_live_screen_toggled)
            self._event_bus.subscribe(LocalOnlyToggledEvent, self._on_local_only_toggled)
            self._attached = True

    def detach(self) -> None:
        """Unsubscribe Brain from EventBus."""
        if self._attached:
            self._event_bus.unsubscribe(UserInputEvent, self.handle_user_input)
            self._event_bus.unsubscribe(LiveScreenToggledEvent, self._on_live_screen_toggled)
            self._event_bus.unsubscribe(LocalOnlyToggledEvent, self._on_local_only_toggled)
            self._attached = False

    def _on_live_screen_toggled(self, event: LiveScreenToggledEvent) -> None:
        self.live_screen_enabled = bool(event.enabled)

    def _on_local_only_toggled(self, event: LocalOnlyToggledEvent) -> None:
        self._llm_router.set_local_only(bool(event.local_only))

    async def _build_enriched_messages(self, session_id: str, user_text: str) -> list[LLMMessage]:
        """Inject recalled memories, DesktopStateSnapshot, and optional Live Screen into LLM context."""
        messages = self._conversation_manager.get_llm_messages(session_id)
        context_blocks: list[str] = []

        if self.memory is not None:
            if hasattr(self.memory, "recall"):
                recalled = await self.memory.recall(user_text, top_k=self._recall_top_k)
            else:
                recalled = await self.memory.retrieve(user_text, limit=self._recall_top_k)
            if recalled:
                await self._event_bus.publish(
                    MemoryRecalledEvent(
                        source="brain",
                        session_id=session_id,
                        query=user_text,
                        result_count=len(recalled),
                    )
                )
                lines = [f"- {item.get('content', '')}" for item in recalled if item.get("content")]
                if lines:
                    context_blocks.append("Relevant memories & user preferences:\n" + "\n".join(lines))

        if self._observer_manager is not None:
            summary = self._observer_manager.latest_snapshot.to_context_summary()
            if summary:
                context_blocks.append(f"Current desktop context: {summary}")

        if self.live_screen_enabled and self.vision is not None and hasattr(self.vision, "describe_screen"):
            screen_info = await self.vision.describe_screen(live_mode=True)
            screen_block = str(
                screen_info.get("llm_block") or screen_info.get("summary", "")
            ).strip()
            if screen_block:
                context_blocks.append(screen_block)

        if context_blocks and messages:
            enriched_system = messages[0].content + "\n\n" + "\n\n".join(context_blocks)
            messages[0] = LLMMessage(role="system", content=enriched_system)
        return messages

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

        # Persist explicit user preferences/facts immediately into MemoryInterface
        if intent_result.intent == "remember" and self.memory is not None:
            fact = str(intent_result.entities.get("fact", "")).strip()
            if fact:
                await self.memory.store(
                    f"pref:{uuid4().hex[:8]}",
                    fact,
                    metadata={"session_id": session_id, "kind": "preference"},
                )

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
        messages = await self._build_enriched_messages(session_id, event.text)
        exec_result = await self._tool_router.execute_plan(
            plan,
            session_id=session_id,
            messages=messages,
        )

        self._conversation_manager.add_turn(session_id, "assistant", exec_result.text)

        if self.memory is not None and hasattr(self.memory, "record_episode"):
            await self.memory.record_episode(
                session_id=session_id,
                user_utterance=event.text,
                intent=intent_result.intent,
                entities=dict(intent_result.entities),
                response=exec_result.text,
            )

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
