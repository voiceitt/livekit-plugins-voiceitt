# Copyright 2026 Voiceitt
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import weakref
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.stt import SpeechData, SpeechEventType
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from voiceitt import (
    AppCredentials,
    AuthClient,
    Final,
    Interim,
    Ready,
    RecognitionOptions,
    RecognitionSession,
    Reconnecting,
    SegmentClosed,
    SegmentId,
    SessionConfig,
    SessionError,
    SpeechStarted,
    TokenProvider,
    Usage,
    VoiceittError,
)

from .log import logger

SAMPLE_RATE = 16000
"""The only sample rate the Voiceitt API accepts. Other input rates are resampled to it."""

_LANGUAGE = LanguageCode("en")
_DEFAULT_SILENCE_WINDOW = 0.75
"""The server's default ``streaming_vad_min_silence_length``, in seconds."""
_DRAIN_MARGIN = 0.5
"""Seconds of silence sent after the last audio on top of the silence window."""
_SPEECH_START_TIMEOUT = 2.0
"""Seconds to wait, after the last audio, for the server to report speech it has not reported yet.

Measured on the production API: 0.5 to 0.8 s.
"""


@dataclass
class STTOptions:
    """Recognition options. ``None`` leaves the Voiceitt server default in place."""

    run_itn: bool | None = None
    run_capitalization: bool | None = None
    run_spoken_command_conversion: bool | None = None
    filter_profanities: bool | None = None
    streaming_vad_min_silence_length: float | None = None
    save_audio: bool = False

    def recognition_options(self) -> RecognitionOptions:
        return RecognitionOptions(
            run_itn=self.run_itn,
            run_capitalization=self.run_capitalization,
            run_spoken_command_conversion=self.run_spoken_command_conversion,
            filter_profanities=self.filter_profanities,
            streaming_vad_min_silence_length=self.streaming_vad_min_silence_length,
            save_audio=self.save_audio,
        )


class STT(stt.STT):
    """Speech-to-Text with Voiceitt, built for atypical speech.

    Streams audio to the Voiceitt Speech API and returns interim and final transcripts.
    Voiceitt detects the end of each speech segment on the server, after
    ``streaming_vad_min_silence_length`` seconds of silence, and the plugin reports it as
    ``END_OF_SPEECH``, so ``turn_detection="stt"`` works. English only; input at any sample
    rate is resampled to 16 kHz.

    Each stream holds one Voiceitt recognition slot until it closes, including silence.
    Voiceitt bills every second of audio streamed.
    """

    def __init__(
        self,
        *,
        app_id: str | None = None,
        api_key: str | None = None,
        user_id: str | None = None,
        language: str = "en",
        run_itn: bool | None = None,
        run_capitalization: bool | None = None,
        run_spoken_command_conversion: bool | None = None,
        filter_profanities: bool | None = None,
        streaming_vad_min_silence_length: float | None = None,
        save_audio: bool = False,
        api_url: str | None = None,
        socket_url: str | None = None,
        session_config: SessionConfig | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a Voiceitt STT.

        Args:
            app_id: Voiceitt App ID. Defaults to the ``VOICEITT_APP_ID`` environment variable.
            api_key: Voiceitt API key. Defaults to the ``VOICEITT_API_KEY`` environment variable.
                Keep it on the server.
            user_id: Optional ID of the end user in your app (at most 36 characters), passed to
                Voiceitt at sign-in. Defaults to ``VOICEITT_USER_ID`` if set.
            language: Recognition language. Voiceitt supports English only.
            run_itn: Inverse text normalization ("one hundred twenty one" becomes "121").
            run_capitalization: Capitalize the transcript.
            run_spoken_command_conversion: Convert spoken punctuation ("comma" becomes ",").
            filter_profanities: Mask profanities.
            streaming_vad_min_silence_length: Seconds of silence that end a speech segment on
                the server (server default 0.75). Raise it for speakers with long pauses.
            save_audio: Let Voiceitt store the streamed audio. Off by default. Enable it only if
                your users consented and your data agreement allows it.
            api_url: Voiceitt HTTP API base URL. Defaults to production.
            socket_url: Voiceitt recognition server URL. Defaults to production.
            session_config: Connection tuning (timeouts, retries, audio buffer).
            http_session: HTTP session for sign-in and token refresh. Defaults to the agent
                job's shared session.

        Raises:
            ValueError: If the credentials are missing or the language is not English.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript="chunk",
                offline_recognize=False,
                # Voiceitt has no "finalize now" request that keeps the text: ending the stream
                # drops the open segment. The server's silence detection ends segments instead.
                manual_flush=False,
            )
        )
        _check_language(language)
        self._credentials = AppCredentials.from_env(app_id, api_key, user_id)
        self._api_url = api_url
        config = session_config or SessionConfig()
        self._session_config = replace(config, socket_url=socket_url) if socket_url else config
        self._opts = STTOptions(
            run_itn=run_itn,
            run_capitalization=run_capitalization,
            run_spoken_command_conversion=run_spoken_command_conversion,
            filter_profanities=filter_profanities,
            streaming_vad_min_silence_length=streaming_vad_min_silence_length,
            save_audio=save_audio,
        )
        # Validates the options now rather than when the first stream connects.
        self._opts.recognition_options()
        self._http_session = http_session
        self._auth_client: AuthClient | None = None
        self._tokens: TokenProvider | None = None
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return "dictation"

    @property
    def provider(self) -> str:
        return "Voiceitt"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError(
            "Voiceitt STT supports streaming only; use stream() or an AgentSession"
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Open a streaming recognition session."""
        if is_given(language):
            _check_language(language)
        stream = SpeechStream(stt=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        run_itn: NotGivenOr[bool | None] = NOT_GIVEN,
        run_capitalization: NotGivenOr[bool | None] = NOT_GIVEN,
        run_spoken_command_conversion: NotGivenOr[bool | None] = NOT_GIVEN,
        filter_profanities: NotGivenOr[bool | None] = NOT_GIVEN,
        streaming_vad_min_silence_length: NotGivenOr[float | None] = NOT_GIVEN,
        save_audio: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Change recognition options, also on open streams.

        Args:
            run_itn: Inverse text normalization.
            run_capitalization: Capitalize the transcript.
            run_spoken_command_conversion: Convert spoken punctuation.
            filter_profanities: Mask profanities.
            streaming_vad_min_silence_length: Seconds of silence that end a speech segment.
            save_audio: Let Voiceitt store the streamed audio.
        """
        changes: dict[str, Any] = {
            name: value
            for name, value in (
                ("run_itn", run_itn),
                ("run_capitalization", run_capitalization),
                ("run_spoken_command_conversion", run_spoken_command_conversion),
                ("filter_profanities", filter_profanities),
                ("streaming_vad_min_silence_length", streaming_vad_min_silence_length),
                ("save_audio", save_audio),
            )
            if is_given(value)
        }
        if not changes:
            return
        opts = replace(self._opts, **changes)
        opts.recognition_options()
        self._opts = opts
        for stream in self._streams:
            stream._apply_options(opts)

    def _token_provider(self) -> TokenProvider:
        if self._tokens is None:
            session = self._http_session
            if session is None:
                try:
                    session = utils.http_context.http_session()
                except RuntimeError:
                    # Outside an agent job (scripts, tests) the auth client opens its own.
                    session = None
            self._auth_client = AuthClient(api_url=self._api_url, http_session=session)
            self._tokens = TokenProvider(self._credentials, auth_client=self._auth_client)
        return self._tokens

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        if self._tokens is not None:
            await self._tokens.aclose()
            self._tokens = None
        if self._auth_client is not None:
            await self._auth_client.aclose()
            self._auth_client = None


class SpeechStream(stt.SpeechStream):
    def __init__(self, *, stt: STT, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._stt: STT = stt
        self._session: RecognitionSession | None = None
        self._open_segments: set[SegmentId] = set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._speaking = asyncio.Event()
        self._last_final: SpeechData | None = None
        self._option_tasks: set[asyncio.Task[None]] = set()

    async def _run(self) -> None:
        session = RecognitionSession(
            token_provider=self._stt._token_provider(),
            options=self._stt._opts.recognition_options(),
            config=self._stt._session_config,
        )
        self._session = session
        self._input_ch.restart_provider_clock()
        self._open_segments.clear()
        self._idle.set()
        self._speaking.clear()
        self._last_final = None
        drain_started = asyncio.Event()
        try:
            try:
                await session.start()
            except VoiceittError as e:
                raise _api_error(e) from None
            await self._run_connection_tasks(
                asyncio.create_task(self._send_task(session, drain_started)),
                asyncio.create_task(self._recv_task(session)),
                drain_started=drain_started,
                sender_waits_for_completion=True,
            )
        finally:
            self._session = None
            # Sends `disconnect_request`, which frees the server's model slot at once.
            await session.aclose()

    async def _send_task(self, session: RecognitionSession, drain_started: asyncio.Event) -> None:
        sent_audio = False
        async for data in self._input_ch:
            # Flush requests are not forwarded: Voiceitt ends segments on server-side silence.
            if isinstance(data, rtc.AudioFrame):
                sent_audio = True
                await session.send_audio(
                    data.data.tobytes(), sample_rate=SAMPLE_RATE, channels=data.num_channels
                )
        drain_started.set()
        if not sent_audio:
            return
        # Silence lets the server end the open segment and send its final transcript.
        window = self._stt._opts.streaming_vad_min_silence_length
        if window is None:
            window = _DEFAULT_SILENCE_WINDOW
        await session.send_audio(bytes(int((window + _DRAIN_MARGIN) * SAMPLE_RATE) * 2))
        # The server reports speech with a delay, so the last words may not have a segment yet.
        try:
            await asyncio.wait_for(self._speaking.wait(), _SPEECH_START_TIMEOUT)
        except asyncio.TimeoutError:
            return  # Nothing was said after the last segment.
        await self._idle.wait()

    async def _recv_task(self, session: RecognitionSession) -> None:
        async for event in session.events():
            if isinstance(event, SpeechStarted):
                if not self._open_segments:
                    self._last_final = None
                    self._idle.clear()
                    self._speaking.set()
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(type=SpeechEventType.START_OF_SPEECH)
                    )
                self._open_segments.add(event.segment)
            elif isinstance(event, Interim):
                self._mark_provider_progress()
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=SpeechEventType.INTERIM_TRANSCRIPT,
                        alternatives=[SpeechData(language=_LANGUAGE, text=event.text)],
                    )
                )
            elif isinstance(event, Final):
                self._mark_provider_progress()
                data = self._speech_data(event)
                self._last_final = data
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=SpeechEventType.FINAL_TRANSCRIPT, alternatives=[data])
                )
            elif isinstance(event, SegmentClosed):
                self._on_segment_closed(event.segment)
            elif isinstance(event, Usage):
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=SpeechEventType.RECOGNITION_USAGE,
                        recognition_usage=stt.RecognitionUsage(audio_duration=event.audio_seconds),
                    )
                )
            elif isinstance(event, Ready):
                self._report_connection_acquired(event.connect_seconds, connection_reused=False)
            elif isinstance(event, Reconnecting):
                logger.warning(
                    "Voiceitt connection lost; reconnecting without losing audio",
                    extra={"reason": event.error.reason.value},
                )
            elif isinstance(event, SessionError):
                if event.fatal:
                    raise _api_error(event.error)
                logger.warning(
                    "Voiceitt connection failed; retrying",
                    extra={"reason": event.error.root_reason.value, "hint": event.error.hint},
                )

    def _on_segment_closed(self, segment: SegmentId) -> None:
        if segment not in self._open_segments:
            return
        self._open_segments.discard(segment)
        if self._open_segments:
            return
        last_final = self._last_final
        self._last_final = None
        # The segment end time lets the framework measure end-of-turn delays from the real end
        # of speech, which the server reports only after its silence window.
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=SpeechEventType.END_OF_SPEECH,
                alternatives=[last_final] if last_final is not None else [],
            )
        )
        self._speaking.clear()
        self._idle.set()

    def _speech_data(self, final: Final) -> SpeechData:
        # Server times are seconds from the start of the stream on their connection.
        base = self.start_time_offset + final.stream_offset
        start = max(final.start_time, 0.0) if final.start_time is not None else None
        end = max(final.end_time, start or 0.0) if final.end_time is not None else None
        return SpeechData(
            language=_LANGUAGE,
            text=final.text,
            start_time=base + start if start is not None else 0.0,
            end_time=base + end if end is not None else 0.0,
            # Voiceitt returns no confidence. 1.0 keeps LiveKit's average from reading as 0.
            confidence=1.0,
        )

    def _apply_options(self, opts: STTOptions) -> None:
        session = self._session
        if session is None:
            return
        task = asyncio.create_task(self._update_session_options(session, opts))
        self._option_tasks.add(task)
        task.add_done_callback(self._option_tasks.discard)

    async def _update_session_options(self, session: RecognitionSession, opts: STTOptions) -> None:
        recognition = opts.recognition_options()
        try:
            await session.update_options(
                run_itn=recognition.run_itn,
                run_capitalization=recognition.run_capitalization,
                run_spoken_command_conversion=recognition.run_spoken_command_conversion,
                filter_profanities=recognition.filter_profanities,
                streaming_vad_min_silence_length=recognition.streaming_vad_min_silence_length,
                save_audio=recognition.save_audio,
            )
        except VoiceittError as e:
            logger.warning("failed to update Voiceitt options; keeping the old ones", exc_info=e)

    async def aclose(self) -> None:
        for task in list(self._option_tasks):
            task.cancel()
        await super().aclose()


def _check_language(language: str) -> None:
    if LanguageCode(language).language != "en":
        raise ValueError(f"Voiceitt supports English only, got {language!r}")


def _api_error(error: VoiceittError) -> APIConnectionError:
    """Map a session error. The session already retried transient failures, so do not retry."""
    message = f"Voiceitt {error.root_reason.value}: {error.message}"
    if error.hint:
        message = f"{message}. {error.hint}"
    return APIConnectionError(message, retryable=False)
