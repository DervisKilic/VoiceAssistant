# Voice

`Voice` is a Swedish voice assistant built in Python. It listens for a wake word, transcribes speech with Whisper, classifies the spoken command, and then routes the request to weather, Sveriges Radio, Spotify, Västtrafik, or text-to-speech output.

The repository also contains the model assets needed to run the assistant locally, so the code stays small and the runtime stays simple.

## What the project does

- Listens continuously for a configurable wake word.
- Supports a text-only mode for development without a microphone.
- Transcribes Swedish speech with `KBLab/kb-whisper-medium` (default).
- Handles weather questions with Open-Meteo geocoding and SMHI forecast data.
- Plays Sveriges Radio P1-P4 and the latest Ekot news broadcast.
- Controls Spotify playback through the Spotify Web API.
- Answers next-departure questions via Västtrafik Reseplaneraren v4.
- Speaks replies with Piper using a bundled ONNX voice model.

## Runtime flow

1. [`main.py`](/Users/dervis/Voice/main.py) is a thin compatibility wrapper around the package entry point.
2. [`voice/cli.py`](/Users/dervis/Voice/voice/cli.py) parses CLI flags and starts the assistant.
3. [`voice/assistant.py`](/Users/dervis/Voice/voice/assistant.py) runs the microphone loop or text loop.
4. [`voice/recognizer.py`](/Users/dervis/Voice/voice/recognizer.py) loads Whisper and turns PCM audio into text.
5. [`voice/intents.py`](/Users/dervis/Voice/voice/intents.py) classifies wake phrases and spoken commands.
6. Service modules do the actual work:
   - [`voice/weather.py`](/Users/dervis/Voice/voice/weather.py)
   - [`voice/radio.py`](/Users/dervis/Voice/voice/radio.py)
   - [`voice/spotify_control.py`](/Users/dervis/Voice/voice/spotify_control.py)
   - [`voice/vasttrafik.py`](/Users/dervis/Voice/voice/vasttrafik.py)
   - [`voice/speech.py`](/Users/dervis/Voice/voice/speech.py)
   - [`voice/status.py`](/Users/dervis/Voice/voice/status.py)

## Repository layout

### Root files

- [`main.py`](/Users/dervis/Voice/main.py): compatibility wrapper for the assistant CLI.
- [`pyproject.toml`](/Users/dervis/Voice/pyproject.toml): package metadata for the new layout.
- [`requirements.txt`](/Users/dervis/Voice/requirements.txt): pinned dependencies.

### Application package

- [`voice/cli.py`](/Users/dervis/Voice/voice/cli.py): package entry point.
- [`voice/assistant.py`](/Users/dervis/Voice/voice/assistant.py): assistant runtime loop and command dispatch.
- [`voice/settings.py`](/Users/dervis/Voice/voice/settings.py): central runtime configuration and asset paths.
- [`voice/intents.py`](/Users/dervis/Voice/voice/intents.py): wake-word detection and command parsing.
- [`voice/recognizer.py`](/Users/dervis/Voice/voice/recognizer.py): Whisper model loading and transcription.
- [`voice/speech.py`](/Users/dervis/Voice/voice/speech.py): Piper TTS loading and audio playback.
- [`voice/weather.py`](/Users/dervis/Voice/voice/weather.py): location lookup and SMHI forecast summarization.
- [`voice/radio.py`](/Users/dervis/Voice/voice/radio.py): Sveriges Radio playback through `mpg123`.
- [`voice/spotify_control.py`](/Users/dervis/Voice/voice/spotify_control.py): Spotify Web API helpers.
- [`voice/vasttrafik.py`](/Users/dervis/Voice/voice/vasttrafik.py): Västtrafik token + next departure lookups.
- [`voice/status.py`](/Users/dervis/Voice/voice/status.py): assistant status state helpers.
- [`voice/wake_responses.py`](/Users/dervis/Voice/voice/wake_responses.py): randomized spoken responses.

### Utility modules

- [`voice/tools/spotify_auth_helper.py`](/Users/dervis/Voice/voice/tools/spotify_auth_helper.py): obtains Spotify refresh tokens.
- [`voice/tools/phoneme_frontend.py`](/Users/dervis/Voice/voice/tools/phoneme_frontend.py): lexicon-based phoneme frontend.
- [`voice/tools/generate_lexicons.py`](/Users/dervis/Voice/voice/tools/generate_lexicons.py): generates Swedish and English lexicons.

### Bundled assets

- [`assets/voices/`](/Users/dervis/Voice/assets/voices): Piper voice models and config.
- [`assets/models/`](/Users/dervis/Voice/assets/models): local Vosk assets and custom grammar files (large; kept outside Git by default).
- [`assets/vendor/piper_phonemize/`](/Users/dervis/Voice/assets/vendor/piper_phonemize): bundled vendor/runtime assets.
- [`assets/lexicons/`](/Users/dervis/Voice/assets/lexicons): generated pronunciation lexicons.
- [`assets/state/`](/Users/dervis/Voice/assets/state): local runtime state files.

## Requirements

- Python 3.11
- A working microphone for live voice mode
- An audio output device
- Internet access for:
  - first-time Whisper model download
  - weather lookups
  - Sveriges Radio playback
  - Spotify control
  - Västtrafik lookups

Optional:

- `mpg123` for radio playback
- Spotify developer credentials for Spotify control

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

The first Whisper run downloads the configured model (see `WHISPER_MODEL_ID` below), which can be large and may create a multi-gigabyte cache under `~/.cache/huggingface`.

### 3. Confirm voice model files exist

The assistant looks for these files in [`assets/voices/`](/Users/dervis/Voice/assets/voices) by default:

- `dervis.onnx` / `dervis.onnx.json`
- `bamse.onnx` / `bamse.onnx.json`

You can override them with:

- `VOICE_MODEL_PATH`
- `VOICE_CONFIG_PATH`

### 4. Install `mpg123` if you want radio playback

macOS:

```bash
brew install mpg123
```

Debian/Ubuntu:

```bash
sudo apt install mpg123
```

### 5. Configure API credentials (Spotify + Västtrafik)

Copy the template and fill in your local credentials:

```bash
cp .env.example .env
```

Set these variables in `.env` (or your shell environment):

- `SPOTIFY_CLIENT_ID`
- `SPOTIFY_CLIENT_SECRET`
- `SPOTIFY_REFRESH_TOKEN`
- `SPOTIFY_DEVICE_ID` (optional)
- `SPOTIFY_MARKET` (optional, defaults to `SE`)
- `VASTTRAFIK_CLIENT_ID`
- `VASTTRAFIK_CLIENT_SECRET`
- `VASTTRAFIK_DEVICE_ID` (optional, defaults to `voice`)
- `VASTTRAFIK_USE_CURRENT_LOCATION` (optional, defaults to `true`)
- `VASTTRAFIK_CURRENT_LOCATION_URL` (optional, defaults to `https://ipapi.co/json/`)
- `VASTTRAFIK_LOCATION_CACHE_SECONDS` (optional, defaults to `300`)
- `VASTTRAFIK_CURRENT_LAT` (optional explicit latitude for current position)
- `VASTTRAFIK_CURRENT_LON` (optional explicit longitude for current position)
- `VASTTRAFIK_DEFAULT_ORIGIN` (optional fallback if current location fails)

Use [`voice/tools/spotify_auth_helper.py`](/Users/dervis/Voice/voice/tools/spotify_auth_helper.py) to generate a refresh token if needed:

```bash
python3 -m voice.tools.spotify_auth_helper
```

### 6. Install Ollama model for intent routing + fallback chat

The assistant now routes commands with an LLM and only executes intents when confidence is high enough.

```bash
ollama pull qwen3:14b
```

Make sure Ollama is running locally on `http://localhost:11434` (default).

## Running the project

### Voice assistant

Standard entry point:

```bash
python3 -m voice
```

Compatibility wrapper:

```bash
python3 main.py
```

Change the wake word:

```bash
python3 -m voice --wake-word "hej robot"
```

Run without a microphone:

```bash
python3 -m voice --text-input
```

In text mode, type the wake word first, then the command. Exit with `exit`, `quit`, or `sluta`.

### React web UI

Install the frontend once:

```bash
cd web
npm install
npm run build
```

Start the bundled backend + web server:

```bash
python3 -m voice --web
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

For frontend-only development with hot reload, run this in a second terminal:

```bash
cd web
npm run dev
```

The Vite dev server proxies `/api` to `http://127.0.0.1:8000`.

## Example commands

- `Hej bamse` -> `Hur blir vädret i Göteborg imorgon?`
- `Hej bamse` -> `Vad är vädret i Prag idag?`
- `Hej bamse` -> `Radio P3`
- `Hej bamse` -> `Nyheter`
- `Hej bamse` -> `Spela Spotify`
- `Hej bamse` -> `Spela Kent`
- `Hej bamse` -> `Pausa Spotify`
- `Hej bamse` -> `Nästa låt`
- `Hej bamse` -> `När går nästa spårvagn till Kungsten?`
- `Hej bamse` -> `När går nästa buss från Kungsten?`

## Important configuration

The most relevant settings live in [`voice/settings.py`](/Users/dervis/Voice/voice/settings.py).

### Audio and wake-word tuning

- `INPUT_DEVICE` (optional microphone device id/name override)
- `WAKE_WORD_THRESHOLD`
- `WAKE_RMS_THRESHOLD`
- `WAKE_MIN_SECONDS`
- `WAKE_MAX_SECONDS`
- `COMMAND_RMS_THRESHOLD`
- `COMMAND_SILENCE_SECONDS`
- `COMMAND_MIN_SECONDS`
- `COMMAND_TIMEOUT_SECONDS` is defined in code

### Whisper model tuning

- `WHISPER_MODEL_ID`
- `WHISPER_BEAM_SIZE`

### Playback ducking

- `WAKE_DUCK_RMS_THRESHOLD`
- `WAKE_DUCK_DURATION_SECONDS`
- `WAKE_DUCK_COOLDOWN_SECONDS`

### LLM intent routing (Ollama)

- `INTENT_ROUTER_ENABLED` (default: `true`)
- `INTENT_CONFIDENCE_THRESHOLD` (default: `0.75`)
- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OLLAMA_INTENT_MODEL` (default: `qwen3:14b`)
- `OLLAMA_FALLBACK_MODEL` (default: same as intent model)
- `OLLAMA_REQUEST_TIMEOUT_SECONDS` (default: `20`)
- `OLLAMA_INTENT_TIMEOUT_SECONDS` (default: `12`)
- `OLLAMA_FALLBACK_TIMEOUT_SECONDS` (default: `45`)

### Voice model selection

- `VOICE_MODEL_PATH`
- `VOICE_CONFIG_PATH`

### Västtrafik

- `VASTTRAFIK_CLIENT_ID`
- `VASTTRAFIK_CLIENT_SECRET`
- `VASTTRAFIK_DEVICE_ID` (default: `voice`)
- `VASTTRAFIK_USE_CURRENT_LOCATION` (default: `true`)
- `VASTTRAFIK_CURRENT_LOCATION_URL` (default: `https://ipapi.co/json/`)
- `VASTTRAFIK_LOCATION_CACHE_SECONDS` (default: `300`)
- `VASTTRAFIK_CURRENT_LAT` (optional explicit latitude)
- `VASTTRAFIK_CURRENT_LON` (optional explicit longitude)
- `VASTTRAFIK_DEFAULT_ORIGIN` (fallback default: `Brunnsparken, Göteborg`)

## Notes for developers

- The project now uses a standard package layout under [`voice/`](/Users/dervis/Voice/voice).
- Most user-visible behavior is concentrated in [`voice/assistant.py`](/Users/dervis/Voice/voice/assistant.py) and [`voice/intents.py`](/Users/dervis/Voice/voice/intents.py).
- The bundled models and vendor assets live under [`assets/`](/Users/dervis/Voice/assets); they are data, not core application logic.
- [`voice/speech.py`](/Users/dervis/Voice/voice/speech.py) is runtime TTS. The modules under [`voice/tools/`](/Users/dervis/Voice/voice/tools) are developer utilities and are not required for normal assistant usage.
- The Spotify token cache, if kept locally, now lives under [`assets/state/`](/Users/dervis/Voice/assets/state).

## Troubleshooting

- No transcription: verify that the microphone is available to `sounddevice`.
- Slow first run: Whisper model download and load time are expected.
- No speech output: verify the selected voice model files and your output device.
- Radio does not play: install `mpg123`.
- Wake word misses while audio is already playing: adjust the wake-word RMS and ducking settings.
- Spotify commands fail: confirm that the refresh token is valid and the configured device is available.
- Västtrafik commands fail: confirm `VASTTRAFIK_CLIENT_ID` and `VASTTRAFIK_CLIENT_SECRET`.
