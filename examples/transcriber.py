"""Live transcription with Voiceitt in LiveKit Agents. Needs only Voiceitt keys.

Prints interim and final transcripts, and the user's turn each time Voiceitt detects the end of
speech. There is no LLM or TTS: the agent never answers.

Run it in console mode. It uses your computer's microphone and needs no LiveKit server::

    uv run --extra examples examples/transcriber.py console

To join a LiveKit room instead, set LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET and run
``examples/transcriber.py dev``.
"""

import logging

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    StopResponse,
    TurnHandlingOptions,
    UserInputTranscribedEvent,
    cli,
    llm,
)
from livekit.plugins import voiceitt

load_dotenv()

logger = logging.getLogger("voiceitt-transcriber")


class Transcriber(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="not-needed")

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        print(f"Turn:    {new_message.text_content}")
        # No LLM: do not generate a reply.
        raise StopResponse()


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session: AgentSession = AgentSession(
        # Reads VOICEITT_APP_ID and VOICEITT_API_KEY from the environment.
        stt=voiceitt.STT(
            # Seconds of silence that end a phrase. Raise it for speakers with long pauses.
            streaming_vad_min_silence_length=0.75,
        ),
        # Voiceitt's server-side end of speech ends the user's turn.
        turn_handling=TurnHandlingOptions(turn_detection="stt"),
    )

    @session.on("user_input_transcribed")
    def _on_transcript(ev: UserInputTranscribedEvent) -> None:
        print(f"{'Final:  ' if ev.is_final else 'Interim:'} {ev.transcript}")

    await session.start(agent=Transcriber(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
