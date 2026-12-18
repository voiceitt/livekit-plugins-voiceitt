# Voiceitt plugin for LiveKit Agents

Support for speech-to-text with [Voiceitt](https://voiceitt.com/) in
[LiveKit Agents](https://github.com/livekit/agents).

Voiceitt recognizes atypical speech: speech affected by dysarthria, ALS, cerebral palsy,
Parkinson's, stroke and similar conditions. Use it as the STT (speech-to-text) of a voice agent
when your callers may not speak the way general-purpose models expect, for example in
healthcare, telehealth, banking or customer support.

The plugin streams audio to the Voiceitt Speech API with your own API key. It returns interim and
final transcripts and reports the end of each phrase, so `turn_detection="stt"` works.

Maintained by Voiceitt. Tested with livekit-agents 1.9.2.

## Installation

Until LiveKit publishes the plugin on PyPI, install it from GitHub:

```bash
pip install "livekit-plugins-voiceitt @ git+https://github.com/voiceitt/livekit-plugins-voiceitt"
```

The `voiceitt` SDK it depends on comes from PyPI.

## Pre-requisites

You need a Voiceitt App ID and API key. Get them at
[developer.voiceitt.com](https://developer.voiceitt.com/). Voiceitt reviews new accounts before the keys work, so register before you need them. Set them as environment
variables:

```bash
export VOICEITT_APP_ID=...
export VOICEITT_API_KEY=...
```

Keep the API key on the server. The plugin runs in your agent process, never in the browser.

## Usage

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import silero, voiceitt

session = AgentSession(
    stt=voiceitt.STT(
        # Seconds of silence that end a phrase. Raise it for speakers with long pauses.
        streaming_vad_min_silence_length=0.75,
    ),
    llm=...,
    tts=...,
    # The VAD detects the user talking over the agent (interruptions).
    vad=silero.VAD.load(),
    # Voiceitt's end of speech ends the user's turn.
    turn_handling=TurnHandlingOptions(turn_detection="stt"),
)
```

### Turn detection

Voiceitt detects the end of each phrase on its server. It closes a phrase after
`streaming_vad_min_silence_length` seconds of silence (server default 0.75), sends the final
transcript, and the plugin reports `END_OF_SPEECH`. With `turn_detection="stt"` that ends the
user's turn.

This is the main setting for atypical speech. In our benchmark a pause ended the turn whenever it
was longer than the window, and each second of window added about a second to every reply.
Choose it by the longest pause your users make mid-sentence:

| Preset | Pauses up to | `streaming_vad_min_silence_length` | Wait before reply (p50) |
|---|---|---|---|
| Default | short | 0.75 | 1.3 s |
| Mild | 1 s, or word by word | 1.25 | 1.9 s |
| Moderate | 2 s | 2.0 | 2.8 s |
| Severe | 3 s | 3.0 | 3.8 s |

A longer window also recognizes halting speech more accurately, because the whole phrase is one
segment. You can change it during a call with
`stt.update_options(streaming_vad_min_silence_length=...)`. Tested on synthetic speech with
inserted pauses, not yet on atypical speakers. Full guide and numbers:
[turn detection for atypical speech](https://github.com/voiceitt/voiceitt-python/blob/main/docs/turn-detection-guide.md).

**How `min_delay` combines with it.** LiveKit's `endpointing.min_delay` is measured from the end
of speech. The plugin reports the real end of speech, taken from Voiceitt's timestamps, not the
time the event arrives. The event arrives after the silence window plus the time Voiceitt needs
for the final transcript, about 1.3 s in total with the defaults. So:

- A `min_delay` below that time adds no extra wait. The default (0.5) is fine. Tune the silence
  window instead.
- A larger `min_delay` adds the difference. Use it only to give extra grace after Voiceitt has
  already ended the phrase.
- If a final transcript arrives without timestamps, LiveKit falls back to the arrival time and
  adds the full `min_delay` on top.

Keep a VAD in the session anyway. In STT mode it still detects interruptions while the agent
speaks.

## Configuration

| Argument | Default | Description |
|---|---|---|
| `app_id` | `VOICEITT_APP_ID` | Voiceitt App ID. |
| `api_key` | `VOICEITT_API_KEY` | Voiceitt API key. |
| `user_id` | `VOICEITT_USER_ID` | Optional ID of the end user in your app (at most 36 characters). |
| `language` | `"en"` | Voiceitt supports English only. Other languages raise `ValueError`. |
| `streaming_vad_min_silence_length` | server default (0.75) | Seconds of silence that end a phrase. |
| `run_itn` | server default | Inverse text normalization ("one hundred twenty one" becomes "121"). |
| `run_capitalization` | server default | Capitalize the transcript. |
| `run_spoken_command_conversion` | server default | Convert spoken punctuation ("comma" becomes ","). |
| `filter_profanities` | server default | Mask profanities. |
| `save_audio` | `False` | Let Voiceitt store the streamed audio. See [Privacy](#privacy). |
| `api_url`, `socket_url` | production | Voiceitt endpoints. |
| `session_config` | `SessionConfig()` | Timeouts, reconnect policy and audio buffer of the connection. |
| `http_session` | job's shared session | HTTP session for sign-in and token refresh. |

All recognition options can be changed on open streams with `stt.update_options(...)`.

## Examples

Both examples run in console mode: they use your computer's microphone and need no LiveKit
server. Copy `.env.example` to `.env` and fill it in first.

**Live transcription.** Needs only Voiceitt keys. Prints interim and final transcripts and each
completed turn:

```bash
uv run --extra examples examples/transcriber.py console
```

**Voice agent.** A full agent that answers by voice. Voiceitt does the speech-to-text. The LLM
and TTS come from [LiveKit Inference](https://docs.livekit.io/agents/models/), which needs a
LiveKit Cloud project (`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`). You can swap them
for any LLM and TTS plugin you already use. Voiceitt does not issue those keys.

```bash
uv run --extra examples examples/voice_agent.py console
```

To join a LiveKit room instead of console mode, run the same file with `dev`.

## Things to know

- **One recognition slot per stream.** Each open stream holds one Voiceitt recognition slot for
  the whole call, including silence. When Voiceitt has no free capacity, the stream fails with a
  non-retryable `APIConnectionError` that says so. The plugin frees the slot as soon as the
  stream closes.
- **Billing.** Voiceitt bills every second of audio streamed, including silence and the time the
  agent speaks.
- **Audio.** Voiceitt accepts 16 kHz mono. Input at other rates is resampled, including 8 kHz
  telephony audio. Accuracy on upsampled 8 kHz audio has not been measured yet.
- **No confidence scores.** Voiceitt does not return them. Final transcripts carry
  `confidence=1.0`.
- **No manual flush.** Voiceitt has no request that finishes a phrase early and keeps its text.
  The plugin reports `manual_flush=False` and ignores flush requests. Phrases end on the server's
  silence detection.
- **Streaming only.** `recognize()` (one-shot recognition of a buffer) is not supported.
- **Reconnects.** When Voiceitt asks a client to move to another server, the plugin opens the new
  connection first and switches over without losing audio.

## Privacy

`save_audio` is `False` by default: Voiceitt does not store the audio you stream. Turn it on only
if your users consented and your data agreement with Voiceitt allows it. Transcripts are not
written to the plugin's logs.

## Development

```bash
uv sync --extra examples
uv run ruff check . && uv run ruff format --check .
uv run mypy livekit tests
uv run pytest
```

The tests run against a local fake of the Voiceitt API (`voiceitt.testing.FakeVoiceittServer`).
They need no credentials and no network.

## License

Apache-2.0. See [LICENSE](LICENSE).
