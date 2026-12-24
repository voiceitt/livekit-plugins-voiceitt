"""Voiceitt STT plugin against a local fake of the Voiceitt API (no credentials, no network)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import pytest
from voiceitt import ReconnectPolicy, SessionConfig
from voiceitt.testing import FakeVoiceittServer, ScriptStep

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIConnectionError,
    StopResponse,
    TurnHandlingOptions,
    llm,
    utils,
)
from livekit.agents.stt import SpeechEvent, SpeechEventType, STTError
from livekit.agents.voice.io import AudioInput
from livekit.plugins.voiceitt import STT, SpeechStream

pytestmark = pytest.mark.plugin("voiceitt")

FAST = ReconnectPolicy(base_delay=0.01, max_delay=0.02, max_attempts=2)
TRANSCRIPT_TYPES = {
    SpeechEventType.START_OF_SPEECH,
    SpeechEventType.INTERIM_TRANSCRIPT,
    SpeechEventType.FINAL_TRANSCRIPT,
    SpeechEventType.END_OF_SPEECH,
}


@pytest.fixture
async def server() -> AsyncIterator[FakeVoiceittServer]:
    async with FakeVoiceittServer() as fake:
        yield fake


@pytest.fixture
async def make_stt(server: FakeVoiceittServer) -> AsyncIterator[Callable[..., STT]]:
    created: list[STT] = []

    def factory(**kwargs: object) -> STT:
        instance = STT(
            app_id=server.app_id,
            api_key=server.api_key,
            api_url=server.api_url,
            socket_url=server.socket_url,
            session_config=SessionConfig(
                connect_timeout=2.0, ready_timeout=2.0, connect_policy=FAST, reconnect_policy=FAST
            ),
            **kwargs,  # type: ignore[arg-type]
        )
        created.append(instance)
        return instance

    yield factory
    for instance in created:
        await instance.aclose()


def frames(seconds: float, sample_rate: int = 48000) -> list[rtc.AudioFrame]:
    """20 ms frames of silence at ``sample_rate``."""
    samples = sample_rate // 50
    return [
        rtc.AudioFrame(bytes(samples * 2), sample_rate, 1, samples)
        for _ in range(round(seconds * 50))
    ]


async def push(stream: SpeechStream, seconds: float, sample_rate: int = 48000) -> None:
    for frame in frames(seconds, sample_rate):
        stream.push_frame(frame)
        await asyncio.sleep(0)


async def collect(
    stream: SpeechStream, until: Callable[[list[SpeechEvent]], bool], timeout: float = 5.0
) -> list[SpeechEvent]:
    events: list[SpeechEvent] = []

    async def run() -> None:
        async for event in stream:
            events.append(event)
            if until(events):
                return

    await asyncio.wait_for(run(), timeout)
    return events


def has(kind: SpeechEventType) -> Callable[[list[SpeechEvent]], bool]:
    return lambda events: any(e.type == kind for e in events)


def transcript_events(events: list[SpeechEvent]) -> list[SpeechEventType]:
    return [e.type for e in events if e.type in TRANSCRIPT_TYPES]


async def test_capabilities_support_stt_turn_detection(make_stt: Callable[..., STT]) -> None:
    caps = make_stt().capabilities
    assert caps.streaming and caps.interim_results
    assert caps.aligned_transcript == "chunk"
    assert not caps.manual_flush
    assert not caps.offline_recognize


async def test_streams_16khz_audio_and_maps_segment_events(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    server.script = (
        ScriptStep(0.2, "start_of_speech", {"segment_id": 0}),
        ScriptStep(
            0.2, "partial_recognition", {"text": "HELLO", "unstable_text": "WORLD", "segment_id": 0}
        ),
        ScriptStep(
            0.4,
            "recognition",
            {"text": "Hello world.", "segment_id": 0, "start_time": 0.1, "end_time": 0.35},
        ),
    )
    stream = make_stt().stream()
    await push(stream, 0.6)
    events = await collect(stream, has(SpeechEventType.END_OF_SPEECH))

    assert transcript_events(events) == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    interim = next(e for e in events if e.type == SpeechEventType.INTERIM_TRANSCRIPT)
    assert interim.alternatives[0].text == "HELLO WORLD"
    final = next(e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT)
    data = final.alternatives[0]
    assert (data.text, data.language, data.confidence) == ("Hello world.", "en", 1.0)
    assert 0.35 <= data.end_time < 1.35
    assert data.end_time - data.start_time == pytest.approx(0.25)
    end = next(e for e in events if e.type == SpeechEventType.END_OF_SPEECH)
    assert end.alternatives[0].end_time == data.end_time

    client = server.last
    assert set(client.audio_types) == {"int16"}
    assert client.audio_seconds >= 0.4
    assert client.options[0]["save_audio"] is False
    await stream.aclose()


async def test_segment_without_speech_ends_without_a_final(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    server.script = (
        ScriptStep(0.2, "start_of_speech", {"segment_id": 0}),
        ScriptStep(0.4, "recognition", {"text": "", "segment_id": 0}),
    )
    stream = make_stt().stream()
    await push(stream, 0.6)
    events = await collect(stream, has(SpeechEventType.END_OF_SPEECH))
    assert transcript_events(events) == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert events[-1].alternatives == []
    await stream.aclose()


async def test_end_of_input_waits_for_the_open_segment(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    # The final needs more audio than the caller sends: the plugin sends silence at the end so
    # the server's own silence detection closes the segment.
    server.script = (
        ScriptStep(0.2, "start_of_speech", {"segment_id": 0}),
        ScriptStep(1.0, "recognition", {"text": "Last words.", "segment_id": 0}),
    )
    stream = make_stt().stream()
    await push(stream, 0.4)
    await collect(stream, has(SpeechEventType.START_OF_SPEECH))
    stream.end_input()
    events = await collect(stream, lambda _: False)

    assert transcript_events(events) == [
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert events[0].alternatives[0].text == "Last words."
    assert "disconnect_request" in server.last.received


async def test_end_of_input_waits_for_speech_the_server_has_not_reported_yet(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    # The server reports a short word only after the caller has stopped sending.
    server.script = (
        ScriptStep(0.8, "start_of_speech", {"segment_id": 0}),
        ScriptStep(1.2, "recognition", {"text": "Yes.", "segment_id": 0}),
    )
    stream = make_stt().stream()
    await push(stream, 0.4)
    stream.end_input()
    events = await collect(stream, lambda _: False)

    assert transcript_events(events) == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]


async def test_end_of_input_sends_silence_for_the_whole_silence_window(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    server.script = (
        ScriptStep(0.2, "start_of_speech", {"segment_id": 0}),
        ScriptStep(0.4 + 2.0, "recognition", {"text": "Last words.", "segment_id": 0}),
    )
    stream = make_stt(streaming_vad_min_silence_length=2.0).stream()
    await push(stream, 0.4)
    stream.end_input()
    events = await collect(stream, lambda _: False)

    assert SpeechEventType.FINAL_TRANSCRIPT in transcript_events(events)


async def test_end_of_input_without_speech_ends_the_stream(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    stream = make_stt().stream()
    await push(stream, 0.4)
    stream.end_input()
    assert transcript_events(await collect(stream, lambda _: False)) == []


async def test_end_of_input_without_audio_sends_nothing(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    stream = make_stt().stream()
    stream.end_input()
    assert transcript_events(await collect(stream, lambda _: False, timeout=1.5)) == []
    assert server.last.audio_seconds == 0


async def test_flush_does_not_end_the_server_stream(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    # `stop_stream_processing` drops the open segment's text, so a flush must not send it.
    stream = make_stt().stream()
    await push(stream, 0.4)
    stream.flush()
    await push(stream, 0.4)
    await server.wait_for(lambda: bool(server.clients) and server.last.audio_seconds >= 0.6)
    assert "stop_stream_processing" not in server.last.received
    await stream.aclose()


async def test_options_change_on_an_open_stream(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    stt = make_stt(streaming_vad_min_silence_length=1.2)
    stream = stt.stream()
    await push(stream, 0.2)
    await server.wait_for(lambda: bool(server.clients) and len(server.last.options) == 1)
    assert server.last.options[0]["streaming_vad_min_silence_length"] == 1.2

    stt.update_options(run_itn=True, streaming_vad_min_silence_length=1.5)
    await server.wait_for(lambda: len(server.last.options) == 2)
    assert server.last.options[1]["run_itn"] is True
    assert server.last.options[1]["streaming_vad_min_silence_length"] == 1.5
    assert server.last.options[1]["save_audio"] is False
    await stream.aclose()


async def test_closing_the_stream_frees_the_server_slot(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    stream = make_stt().stream()
    await push(stream, 0.4)
    await server.wait_for(lambda: bool(server.clients) and server.last.audio_seconds > 0)
    await stream.aclose()
    await server.wait_for(lambda: "disconnect_request" in server.last.received)


async def test_capacity_error_is_permanent_and_says_what_to_do(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    server.refuse_connections.extend(["Capacity exceeded"] * 10)
    stt = make_stt()
    errors: list[STTError] = []
    stt.on("error", errors.append)
    stream = stt.stream()
    await push(stream, 0.2)

    with pytest.raises(APIConnectionError) as raised:
        await collect(stream, lambda _: False)

    assert raised.value.retryable is False
    assert "capacity_exceeded" in str(raised.value)
    assert "Each open session holds one slot" in str(raised.value)
    assert errors and not errors[-1].recoverable


async def test_non_english_is_rejected(make_stt: Callable[..., STT]) -> None:
    with pytest.raises(ValueError, match="English only"):
        make_stt(language="fr")
    stt = make_stt()
    with pytest.raises(ValueError, match="English only"):
        stt.stream(language="de-DE")


async def test_missing_credentials_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICEITT_APP_ID", raising=False)
    monkeypatch.delenv("VOICEITT_API_KEY", raising=False)
    with pytest.raises(ValueError):
        STT()


class _AudioInput(AudioInput):
    def __init__(self) -> None:
        super().__init__(label="test")
        self.frames = utils.aio.Chan[rtc.AudioFrame]()

    async def __anext__(self) -> rtc.AudioFrame:
        return await self.frames.__anext__()


class _TurnRecorder(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="not-needed")
        self.turns: asyncio.Queue[str] = asyncio.Queue()

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        self.turns.put_nowait(new_message.text_content or "")
        raise StopResponse()


async def test_agent_session_ends_the_turn_on_voiceitt_end_of_speech(
    server: FakeVoiceittServer, make_stt: Callable[..., STT]
) -> None:
    # turn_detection="stt" with no VAD: only the plugin's END_OF_SPEECH can end the turn.
    server.script = (
        ScriptStep(0.2, "start_of_speech", {"segment_id": 0}),
        ScriptStep(0.4, "partial_recognition", {"text": "TURN IT", "segment_id": 0}),
        ScriptStep(
            0.8,
            "recognition",
            {"text": "Turn it off.", "segment_id": 0, "start_time": 0.2, "end_time": 0.6},
        ),
    )
    session = AgentSession[None](
        stt=make_stt(),
        turn_handling=TurnHandlingOptions(turn_detection="stt", endpointing={"min_delay": 0.3}),
        aec_warmup_duration=None,
    )
    audio = _AudioInput()
    session.input.audio = audio
    agent = _TurnRecorder()
    transcripts: list[tuple[str, bool]] = []
    session.on(
        "user_input_transcribed",
        lambda ev: transcripts.append((ev.transcript, ev.is_final)),
    )
    await session.start(agent)
    try:
        for frame in frames(1.2, sample_rate=16000):
            audio.frames.send_nowait(frame)
            await asyncio.sleep(0.005)
        turn = await asyncio.wait_for(agent.turns.get(), 5.0)
    finally:
        await session.aclose()

    assert turn == "Turn it off."
    assert ("TURN IT", False) in transcripts
    assert ("Turn it off.", True) in transcripts
