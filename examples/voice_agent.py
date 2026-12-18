"""A voice agent that uses Voiceitt for speech-to-text.

Voiceitt only does the speech-to-text step. The agent's LLM (which writes the replies) and TTS
(which speaks them) come from LiveKit Inference, which needs a LiveKit Cloud project: set
LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET. You can swap them for any LLM and TTS plugin
you already use. Those keys are your own; Voiceitt does not issue them.

Run it in console mode, with your computer's microphone and speakers::

    uv run --extra examples examples/voice_agent.py console

Or join a LiveKit room and talk from the LiveKit Agents Playground::

    uv run --extra examples examples/voice_agent.py dev
"""

import logging

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.plugins import silero, voiceitt

load_dotenv()

logger = logging.getLogger("voiceitt-voice-agent")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a patient, friendly voice assistant. Some users have atypical speech "
                "and may pause in the middle of a sentence. Keep replies short, plain and free "
                "of emojis or markdown. If a request is unclear, ask one short question."
            ),
        )

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions="Greet the user and offer your help.")


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session: AgentSession = AgentSession(
        # Reads VOICEITT_APP_ID and VOICEITT_API_KEY from the environment.
        stt=voiceitt.STT(
            # Seconds of silence that end the user's turn. Raise it for long pauses.
            streaming_vad_min_silence_length=0.75,
        ),
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=inference.TTS("cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
        # The VAD detects the user talking over the agent (interruptions).
        vad=ctx.proc.userdata["vad"],
        turn_handling=TurnHandlingOptions(
            # Voiceitt's server-side end of speech ends the user's turn.
            turn_detection="stt",
            interruption={
                # Long enough that a breath or a short sound does not cut the agent off.
                "min_duration": 0.6,
                "resume_false_interruption": True,
            },
        ),
    )
    await session.start(agent=Assistant(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
