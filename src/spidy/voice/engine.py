"""VoiceEngine state machine orchestrating local wake-word, STT, TTS, and EventBus."""

from __future__ import annotations

import asyncio

from spidy.core.config import VoiceConfig
from spidy.core.device import DeviceManager
from spidy.core.event_bus import EventBus
from spidy.core.events import (
    BrainResponseReadyEvent,
    TranscriptReadyEvent,
    UserInputEvent,
    VoiceControlEvent,
    VoiceState,
    VoiceStateChangedEvent,
    WakeWordDetectedEvent,
)
from spidy.voice.audio_capture import AudioCaptureEngine
from spidy.voice.stt import STTEngine
from spidy.voice.tts import TTSEngine
from spidy.voice.wake_word import WakeWordDetector


class VoiceEngine:
    """Local voice pipeline state machine wired exclusively through EventBus.

    State flow:
        sleeping -> detecting -> listening -> processing -> speaking -> (detecting | sleeping)
    """

    def __init__(
        self,
        *,
        event_bus: EventBus,
        config: VoiceConfig | None = None,
        audio_capture: AudioCaptureEngine | None = None,
        wake_word: WakeWordDetector | None = None,
        stt: STTEngine | None = None,
        tts: TTSEngine | None = None,
        device_manager: DeviceManager | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._config = config or VoiceConfig()
        models_dir = self._config.resolved_models_dir()

        self._audio = audio_capture or AudioCaptureEngine(sample_rate=self._config.sample_rate)
        self._wake_word = wake_word or WakeWordDetector(
            models_dir=models_dir,
            sensitivity=self._config.wake_sensitivity,
        )
        self._stt = stt or STTEngine(
            model_name=self._config.stt_model,
            models_dir=models_dir,
            device_manager=device_manager,
        )
        self._tts = tts or TTSEngine(
            voice_name=self._config.tts_voice,
            models_dir=models_dir,
        )

        self._state: VoiceState = VoiceState.SLEEPING
        self._muted: bool = False
        self._voice_active: bool = bool(self._config.enabled)
        self._attached: bool = False
        self._audio_buffer = bytearray()
        self._active_session_id: str = "ui-session"
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def is_voice_active(self) -> bool:
        return self._voice_active

    @property
    def is_attached(self) -> bool:
        return self._attached

    async def _transition(self, new_state: VoiceState, reason: str = "") -> None:
        if self._state is new_state:
            return
        prev = self._state
        self._state = new_state
        await self._event_bus.publish(
            VoiceStateChangedEvent(
                source="voice_engine",
                previous_state=prev,
                current_state=new_state,
                reason=reason,
            )
        )

    def attach(self) -> None:
        """Subscribe VoiceEngine to BrainResponseReadyEvent and VoiceControlEvent."""
        if self._attached:
            return
        self._event_bus.subscribe(BrainResponseReadyEvent, self._on_brain_response)
        self._event_bus.subscribe(VoiceControlEvent, self._on_voice_control)
        self._audio.add_callback(self._on_audio_frame)
        self._attached = True

    def detach(self) -> None:
        """Unsubscribe VoiceEngine from EventBus and audio capture."""
        if not self._attached:
            return
        self._event_bus.unsubscribe(BrainResponseReadyEvent, self._on_brain_response)
        self._event_bus.unsubscribe(VoiceControlEvent, self._on_voice_control)
        self._audio.remove_callback(self._on_audio_frame)
        self._attached = False

    async def start(self) -> bool:
        """Start wake-word detection if microphone and model are available."""
        self._loop = asyncio.get_running_loop()
        self.attach()
        self._voice_active = True

        ww_ready = self._wake_word.load()
        mic_ready = self._audio.start()
        if ww_ready and mic_ready:
            await self._transition(VoiceState.DETECTING, reason="wake_word_ready")
            return True

        # Graceful degradation: remain in SLEEPING, ready for Push-to-Talk / hotkey
        await self._transition(VoiceState.SLEEPING, reason="ptt_fallback_mode")
        return False

    async def stop(self) -> None:
        """Stop microphone capture, cancel TTS, and return to SLEEPING."""
        self._voice_active = False
        self._tts.stop()
        self._audio.stop()
        self._audio_buffer.clear()
        await self._transition(VoiceState.SLEEPING, reason="stopped")

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self._tts.stop()

    def _on_audio_frame(self, pcm_bytes: bytes) -> None:
        """Audio capture callback (may run on an audio worker thread)."""
        if self._state is VoiceState.LISTENING:
            self._audio_buffer.extend(pcm_bytes)
            return

        if self._state is VoiceState.DETECTING:
            result = self._wake_word.process_frame(pcm_bytes)
            if result.detected and self._loop is not None and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    self._handle_wake_trigger(result.wake_word, result.confidence),
                    self._loop,
                )

    async def _handle_wake_trigger(self, wake_word: str, confidence: float) -> None:
        await self._event_bus.publish(
            WakeWordDetectedEvent(
                source="voice_engine",
                wake_word=wake_word,
                confidence=confidence,
            )
        )
        await self.begin_listening(session_id=self._active_session_id, reason="wake_word")

    async def begin_listening(
        self,
        *,
        session_id: str = "ui-session",
        reason: str = "push_to_talk",
    ) -> bool:
        """Transition into LISTENING (interrupting speech if allow_interruptions is True)."""
        self._active_session_id = session_id
        self._voice_active = True

        if self._state is VoiceState.SPEAKING:
            if not self._config.allow_interruptions:
                return False
            self._tts.stop()

        self._audio_buffer.clear()
        await self._transition(VoiceState.LISTENING, reason=reason)
        return True

    async def finish_listening(
        self,
        audio_pcm: bytes | None = None,
        *,
        session_id: str | None = None,
    ) -> str:
        """Transcribe captured PCM audio and dispatch TranscriptReadyEvent + UserInputEvent."""
        target_session = session_id or self._active_session_id
        pcm = bytes(audio_pcm) if audio_pcm is not None else bytes(self._audio_buffer)
        self._audio_buffer.clear()

        await self._transition(VoiceState.PROCESSING, reason="transcribing")
        result = await self._stt.transcribe(pcm, sample_rate=self._config.sample_rate)

        if not result.text:
            next_state = (
                VoiceState.DETECTING
                if (self._audio.is_running and self._wake_word.is_available)
                else VoiceState.SLEEPING
            )
            await self._transition(next_state, reason="empty_transcript")
            return ""

        await self._event_bus.publish(
            TranscriptReadyEvent(
                source="voice_engine",
                text=result.text,
                session_id=target_session,
                language=result.language,
                confidence=result.confidence,
            )
        )
        await self._event_bus.publish(
            UserInputEvent(
                source="voice_engine",
                text=result.text,
                session_id=target_session,
                metadata={"via_voice": True},
            )
        )
        return result.text

    async def _on_brain_response(self, event: BrainResponseReadyEvent) -> None:
        """Speak Brain responses aloud when voice mode is active and not muted."""
        if not self._voice_active or self._muted or not event.text.strip():
            return

        await self._transition(VoiceState.SPEAKING, reason="speaking_response")
        await self._tts.speak(event.text)

        # Only transition back if we weren't interrupted into LISTENING
        if self._state is VoiceState.SPEAKING:
            next_state = (
                VoiceState.DETECTING
                if (self._audio.is_running and self._wake_word.is_available)
                else VoiceState.SLEEPING
            )
            await self._transition(next_state, reason="speech_complete")

    async def _on_voice_control(self, event: VoiceControlEvent) -> None:
        """Handle UI voice control events (PTT toggle, mute, interrupt)."""
        action = event.action.lower()
        if action == "toggle_mute":
            new_muted = (not self._muted) if event.muted is None else bool(event.muted)
            self.set_muted(new_muted)
        elif action == "interrupt":
            if self._state is VoiceState.SPEAKING:
                self._tts.stop()
                next_state = (
                    VoiceState.DETECTING
                    if (self._audio.is_running and self._wake_word.is_available)
                    else VoiceState.SLEEPING
                )
                await self._transition(next_state, reason="interrupted")
        elif action == "start_listening":
            await self.begin_listening(session_id=event.session_id, reason="ui_ptt")
        elif action == "stop_listening":
            if self._state is VoiceState.LISTENING:
                await self.finish_listening(session_id=event.session_id)
        elif action == "toggle_ptt":
            if self._state is VoiceState.LISTENING:
                await self.finish_listening(session_id=event.session_id)
            else:
                await self.begin_listening(session_id=event.session_id, reason="ui_ptt")
