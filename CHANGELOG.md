# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

### Added

- `voiceitt.STT`: streaming speech-to-text with interim and final transcripts.
- `START_OF_SPEECH` and `END_OF_SPEECH` from Voiceitt's server-side phrase detection, so
  `turn_detection="stt"` works.
- Final transcripts carry the phrase's start and end time.
- Recognition options that can be changed on open streams with `update_options()`.
- `save_audio` defaults to `False`.
- Clear, non-retryable errors for missing capacity, the account's stream limit and missing
  credits.
- `end_input()` waits for the last phrase, including a short word the server has not reported yet
  and a silence window longer than the default.
- Examples: `examples/transcriber.py` (Voiceitt keys only) and `examples/voice_agent.py`.

Tested with livekit-agents 1.9.2. Requires `livekit-agents>=1.9.2,<2`: 2.0 is not tested yet.
