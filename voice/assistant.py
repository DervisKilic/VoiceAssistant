"""
Körlogik för assistenten i mikrofon- och textläge.
"""

from __future__ import annotations

import audioop
import queue
import re
import threading
import sys
import time
from typing import Callable, Optional

import numpy as np
import requests
import sounddevice as sd

from voice.intents import (
    classify_command_text,
    is_wake_phrase,
    normalize_text,
    parse_radio_command,
    parse_vasttrafik_command,
    parse_weather_command,
    parse_spotify_command,
)
from voice.llm_router import generate_fallback_reply_stream
from voice.recognizer import load_whisper_model, transcribe_audio_array
from voice.settings import (
    BLOCK_SIZE,
    COMMAND_MIN_SECONDS,
    COMMAND_TIMEOUT_SECONDS,
    INTENT_ROUTER_ENABLED,
    COMMAND_MAX_SECONDS,
    COMMAND_RMS_THRESHOLD,
    COMMAND_SILENCE_SECONDS,
    INPUT_DEVICE,
    SAMPLE_RATE,
    WAKE_DUCK_COOLDOWN_SECONDS,
    WAKE_DUCK_DURATION_SECONDS,
    WAKE_DUCK_RMS_THRESHOLD,
    WAKE_INFERENCE_COOLDOWN_SECONDS,
    WAKE_MAX_SECONDS,
    WAKE_MIN_SECONDS,
    WAKE_RMS_THRESHOLD,
)
from voice.status import (
    mark_error,
    mark_idle,
    mark_listening,
    mark_speaking,
    mark_thinking,
)
from voice.speech import speak, stop_speaking
from voice.radio import (
    RadioError,
    is_radio_playing,
    pause_radio_temporarily,
    play_channel,
    play_latest_news,
    stop_radio,
)
from voice.weather import WeatherError, WeatherResponse, get_weather_summary
from voice.spotify_control import SpotifyError, SpotifyCommand, execute_spotify_command
from voice.vasttrafik import VasttrafikError, VasttrafikResponse, get_next_departure_summary
from voice.wake_responses import (
    get_random_stop_response,
    get_random_unknown_response,
    get_random_wake_response,
)


# Used to prevent auto-resume after a wake-word pause if the user explicitly
# issues a stop command in the meantime.
_SPOTIFY_NO_RESUME_EVENT = threading.Event()
# Tracks whether Spotify playback is currently active (best-effort).
_SPOTIFY_PLAYING_EVENT = threading.Event()
# When the assistant is speaking, ignore microphone input to avoid
# triggering on its own playback. Cleared shortly after speech ends.
SELF_AUDIO_SUPPRESSION_TAIL = 0.35
_SELF_AUDIO_SUPPRESSION_EVENT = threading.Event()
_LAST_WAKE_DUCK: float = 0.0
WAKE_REPEAT_DEDUP_SECONDS = 1.8
ResponseSink = Callable[[str], None]
_LOOPBACK_INPUT_KEYWORDS = (
    "blackhole",
    "loopback",
    "soundflower",
    "stereo mix",
    "monitor of",
    "what u hear",
    "vb-audio",
)
_TIME_TOKEN_PATTERN = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")

_SWEDISH_UNITS = {
    0: "noll",
    1: "ett",
    2: "två",
    3: "tre",
    4: "fyra",
    5: "fem",
    6: "sex",
    7: "sju",
    8: "åtta",
    9: "nio",
}
_SWEDISH_TEENS = {
    10: "tio",
    11: "elva",
    12: "tolv",
    13: "tretton",
    14: "fjorton",
    15: "femton",
    16: "sexton",
    17: "sjutton",
    18: "arton",
    19: "nitton",
}
_SWEDISH_TENS = {
    20: "tjugo",
    30: "trettio",
    40: "fyrtio",
    50: "femtio",
}


def _swedish_number_under_sixty(value: int, *, keep_leading_zero: bool = False) -> str:
    if value < 0 or value >= 60:
        return str(value)

    if keep_leading_zero and value < 10:
        return f"noll {_SWEDISH_UNITS[value]}"

    if value < 10:
        return _SWEDISH_UNITS[value]
    if value < 20:
        return _SWEDISH_TEENS[value]
    if value in _SWEDISH_TENS:
        return _SWEDISH_TENS[value]

    tens = (value // 10) * 10
    units = value % 10
    return f"{_SWEDISH_TENS[tens]}{_SWEDISH_UNITS[units]}"


def _time_token_to_swedish(match: re.Match[str]) -> str:
    hour_raw = match.group(1)
    hour = int(hour_raw)
    minute = int(match.group(2))
    hour_text = _swedish_number_under_sixty(
        hour,
        keep_leading_zero=(len(hour_raw) == 2 and hour_raw.startswith("0")),
    )
    minute_text = _swedish_number_under_sixty(minute, keep_leading_zero=True)
    return f"klockan {hour_text} {minute_text}"


def _prepare_message_for_speech(message: str) -> str:
    # Replace 24-hour clock tokens (HH:MM) with Swedish words for clearer TTS.
    return _TIME_TOKEN_PATTERN.sub(_time_token_to_swedish, message)


def _wait_for_speaker_idle(speaker: Optional[SpeechDispatcher]) -> None:
    """Block until the speech dispatcher has finished queued playback."""
    if not speaker:
        return
    while speaker.is_busy():
        time.sleep(0.05)


def _temporarily_pause_spotify(duration: float = 10.0) -> None:
    """Pause Spotify for a short time, then resume.

    If the user issues a "stop" command during the pause, auto-resume is
    suppressed. Best-effort only; failures are swallowed.
    """

    # New wake-word pause: allow future auto-resume unless explicitly disabled.
    _SPOTIFY_NO_RESUME_EVENT.clear()

    def worker() -> None:
        try:
            execute_spotify_command(SpotifyCommand(action="pause"))
            time.sleep(duration)
            if _SPOTIFY_NO_RESUME_EVENT.is_set():
                return
            execute_spotify_command(SpotifyCommand(action="play"))
        except SpotifyError:
            pass

    threading.Thread(target=worker, daemon=True).start()


class SpeechDispatcher:
    """Background worker that serializes TTS playback without blocking the main loop."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._speaking = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get()
            except Exception:
                continue

            if item is None:
                self._speaking.clear()
                mark_idle()
                self._queue.task_done()
                break

            message = item.strip()
            if not message:
                self._queue.task_done()
                continue

            try:
                self._speaking.set()
                _SELF_AUDIO_SUPPRESSION_EVENT.set()
                mark_speaking()
                speak(item)
            finally:
                self._speaking.clear()
                # Let playback finish leaking through speakers before listening again.
                time.sleep(SELF_AUDIO_SUPPRESSION_TAIL)
                _SELF_AUDIO_SUPPRESSION_EVENT.clear()
                mark_idle()
                self._queue.task_done()

    def enqueue(self, message: str) -> None:
        if not message.strip():
            return
        stop_radio()
        self._queue.put(message)

    def close(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        self._queue.put(None)
        self._thread.join()

    def is_busy(self) -> bool:
        return self._speaking.is_set() or not self._queue.empty()


def _deliver_message(message: str, speaker: Optional[SpeechDispatcher]) -> None:
    """Speak a message immediately or queue it for the background speaker."""
    cleaned = message.strip()
    if not cleaned:
        return
    speech_text = _prepare_message_for_speech(cleaned)
    if speaker:
        speaker.enqueue(speech_text)
        return
    try:
        mark_speaking()
        speak(speech_text)
    finally:
        mark_idle()


def _emit_response(message: str, response_sink: Optional[ResponseSink]) -> None:
    """Send a text response to an optional UI sink."""
    if not response_sink:
        return
    cleaned = message.strip()
    if cleaned:
        response_sink(cleaned)


def _extract_completed_sentences(text: str) -> tuple[list[str], str]:
    """Split completed sentence fragments from a streaming text buffer."""
    completed: list[str] = []
    start = 0

    for index, char in enumerate(text):
        if char not in ".!?":
            continue
        sentence = text[start : index + 1].strip()
        if sentence:
            completed.append(sentence)
        start = index + 1

    return completed, text[start:].lstrip()


def _extract_trailing_command_after_wake(text: str, wake_word: str) -> str:
    """Return any command content that follows the wake phrase in one utterance."""
    lowered = text.lower()
    target = wake_word.lower()
    index = lowered.find(target)
    if index == -1:
        return ""
    return text[index + len(wake_word) :].strip(" ,.!?:;-")


def _set_spotify_playing(active: bool) -> None:
    if active:
        _SPOTIFY_PLAYING_EVENT.set()
    else:
        _SPOTIFY_PLAYING_EVENT.clear()


def _playback_active() -> bool:
    return _SPOTIFY_PLAYING_EVENT.is_set() or is_radio_playing()


def _maybe_duck_playback(chunk: bytes) -> None:
    """Pause/duck external audio briefly when loud input is detected so the wake word can cut through."""
    global _LAST_WAKE_DUCK

    if not chunk or not _playback_active():
        return

    now = time.time()
    if now - _LAST_WAKE_DUCK < WAKE_DUCK_COOLDOWN_SECONDS:
        return

    try:
        rms = audioop.rms(chunk, 2)
    except Exception:
        return

    if rms < WAKE_DUCK_RMS_THRESHOLD:
        return

    _LAST_WAKE_DUCK = now
    pause_radio_temporarily(WAKE_DUCK_DURATION_SECONDS)
    _temporarily_pause_spotify(WAKE_DUCK_DURATION_SECONDS)


def _is_likely_loopback_input(device_info: dict) -> bool:
    name = str(device_info.get("name", "")).lower()
    return any(keyword in name for keyword in _LOOPBACK_INPUT_KEYWORDS)


def _set_sounddevice_default_input(device: int | str) -> None:
    try:
        current_output = None
        if isinstance(sd.default.device, (list, tuple)) and len(sd.default.device) == 2:
            current_output = sd.default.device[1]
        sd.default.device = (device, current_output)
    except Exception:
        pass


def _resolve_input_device() -> tuple[Optional[int | str], Optional[dict], bool]:
    """Pick a working microphone while preferring non-loopback devices."""
    preferred = INPUT_DEVICE
    if preferred is not None:
        try:
            sd.check_input_settings(
                device=preferred,
                channels=1,
                dtype="int16",
                samplerate=SAMPLE_RATE,
            )
            info = sd.query_devices(preferred, "input")
            _set_sounddevice_default_input(preferred)
            return preferred, info, False
        except Exception:
            pass

    default_in = None
    if isinstance(sd.default.device, (list, tuple)) and len(sd.default.device) == 2:
        default_in = sd.default.device[0]
    try:
        info = sd.query_devices(default_in, "input")
        if info and _is_likely_loopback_input(info):
            raise ValueError("default input is likely loopback")
        sd.check_input_settings(
            device=default_in,
            channels=1,
            dtype="int16",
            samplerate=SAMPLE_RATE,
        )
        if default_in is not None:
            _set_sounddevice_default_input(default_in)
        return default_in, info, False
    except Exception:
        pass

    for index, info in enumerate(sd.query_devices()):
        if info.get("max_input_channels", 0) < 1 or _is_likely_loopback_input(info):
            continue
        try:
            sd.check_input_settings(
                device=index,
                channels=1,
                dtype="int16",
                samplerate=SAMPLE_RATE,
            )
            _set_sounddevice_default_input(index)
            return index, info, True
        except Exception:
            continue

    for index, info in enumerate(sd.query_devices()):
        if info.get("max_input_channels", 0) < 1:
            continue
        try:
            sd.check_input_settings(
                device=index,
                channels=1,
                dtype="int16",
                samplerate=SAMPLE_RATE,
            )
            _set_sounddevice_default_input(index)
            return index, info, True
        except Exception:
            continue

    return None, None, False


def _handle_weather_command(
    text: str,
    speaker: Optional[SpeechDispatcher],
    *,
    speak_responses: bool = True,
    response_sink: Optional[ResponseSink] = None,
) -> None:
    stop_radio()
    instruction = parse_weather_command(text)

    try:
        response: WeatherResponse = get_weather_summary(
            instruction.location,
            instruction.target_date,
            instruction.descriptor,
        )
    except WeatherError as err:
        mark_error()
        message = str(err)
        print(message)
        _emit_response(message, response_sink)
        return
    except requests.RequestException as err:
        mark_error()
        message = f"Jag lyckades inte hämta väderdata: {err}"
        print(message)
        _emit_response(message, response_sink)
        return

    print(response.message)
    _emit_response(response.message, response_sink)
    if speak_responses:
        _deliver_message(
            f"Farmor på höga berget, som är hög som ett höghus, säger att, {response.message}",
            speaker,
        )


def _handle_radio_command(
    text: str,
    speaker: Optional[SpeechDispatcher],
    *,
    speak_responses: bool = True,
    response_sink: Optional[ResponseSink] = None,
) -> None:
    instruction = parse_radio_command(text)
    if not instruction:
        message = "Jag kunde inte tolka radiokommandot."
        print(message)
        _emit_response(message, response_sink)
        return

    try:
        if instruction.action == "news":
            message = "Spelar senaste nyheterna från Sveriges Radio."
            print(message)
            _emit_response(message, response_sink)
            if speak_responses:
                _deliver_message("Här har du dina nyheter din apa!", speaker)
                _wait_for_speaker_idle(speaker)
            play_latest_news()
            return

        if instruction.action == "channel" and instruction.channel:
            channel_name = instruction.channel.upper()
            message = f"Spelar Sveriges Radio {channel_name}."
            print(message)
            _emit_response(message, response_sink)
            if speak_responses:
                _deliver_message(
                    (
                        "Du menade väl radio för Intellektuellt funktionsnedsatta?? "
                        f"men visst. Här kommer Sveriges Radio {channel_name}"
                    ),
                    speaker,
                )
                _wait_for_speaker_idle(speaker)
            play_channel(instruction.channel)
            return

        message = "Jag kunde inte tolka radiokanalen."
        print(message)
        _emit_response(message, response_sink)
    except RadioError as err:
        mark_error()
        message = str(err)
        print(message)
        _emit_response(message, response_sink)
    except requests.RequestException as err:
        mark_error()
        message = f"Jag lyckades inte starta radion: {err}"
        print(message)
        _emit_response(message, response_sink)


def _build_spotify_feedback(command: SpotifyCommand) -> Optional[str]:
    if command.action == "playlist" and command.playlist:
        return f"Spelar spellistan {command.playlist} i Spotify."
    if command.action == "search" and command.query:
        return f"Röker lite brajj och spelar {command.query} i Spotify."
    if command.action in {"play", "resume"}:
        return "Jag drar igång musiken i Spotify."
    if command.action == "pause":
        return "Jag pausar musiken i Spotify."
    if command.action == "next":
        return "Jag hoppar till nästa låt."
    if command.action == "previous":
        return "Jag går tillbaka till förra låten."
    if command.action == "shuffle_on":
        return "Shuffle är påslaget i Spotify."
    if command.action == "shuffle_off":
        return "Shuffle är avstängt i Spotify."
    if command.action == "quit":
        return "Jag stänger ner Spotify."
    return None


def _handle_spotify_command(
    text: str,
    speaker: Optional[SpeechDispatcher],
    *,
    speak_responses: bool = True,
    response_sink: Optional[ResponseSink] = None,
) -> None:
    instruction = parse_spotify_command(text)
    if not instruction:
        message = "Jag kunde inte tolka Spotify-kommandot."
        print(message)
        _emit_response(message, response_sink)
        return

    command = SpotifyCommand(
        action=instruction.action,
        playlist=instruction.playlist,
        query=getattr(instruction, "query", None),
    )

    try:
        if command.action in {"play", "resume", "playlist", "search"}:
            spoken_feedback = _build_spotify_feedback(command)
            if spoken_feedback:
                _emit_response(spoken_feedback, response_sink)
                if speak_responses:
                    _deliver_message(spoken_feedback, speaker)

            if speak_responses:
                _wait_for_speaker_idle(speaker)
            execute_spotify_command(command)
            _set_spotify_playing(True)
            return

        execute_spotify_command(command)
        if command.action in {"pause", "quit", "stop"}:
            _set_spotify_playing(False)
    except SpotifyError as err:
        mark_error()
        message = str(err)
        print(message)
        _emit_response("Jag kunde inte styra Spotify just nu.", response_sink)
        if speak_responses:
            _deliver_message("Jag kunde inte styra Spotify just nu.", speaker)
        return

    spoken_feedback = _build_spotify_feedback(command)
    if spoken_feedback:
        _emit_response(spoken_feedback, response_sink)
        if speak_responses:
            _deliver_message(spoken_feedback, speaker)


def _handle_vasttrafik_command(
    text: str,
    speaker: Optional[SpeechDispatcher],
    *,
    speak_responses: bool = True,
    response_sink: Optional[ResponseSink] = None,
) -> None:
    instruction = parse_vasttrafik_command(text)
    if not instruction:
        message = "Jag kunde inte tolka Västtrafik-frågan."
        print(message)
        _emit_response(message, response_sink)
        return

    try:
        response: VasttrafikResponse = get_next_departure_summary(
            destination_name=instruction.destination,
            origin_name=instruction.origin,
            transport_mode=instruction.transport_mode,
        )
    except VasttrafikError as err:
        mark_error()
        message = str(err)
        print(message)
        _emit_response(message, response_sink)
        return
    except requests.RequestException as err:
        mark_error()
        message = f"Jag lyckades inte hämta avgångar från Västtrafik: {err}"
        print(message)
        _emit_response(message, response_sink)
        return

    print(response.message)
    _emit_response(response.message, response_sink)
    if speak_responses:
        _deliver_message(response.message, speaker)


def _handle_stop_command(
    *,
    speak_responses: bool = True,
    response_sink: Optional[ResponseSink] = None,
) -> None:
    stop_speaking()
    stop_radio()
    _SPOTIFY_NO_RESUME_EVENT.set()
    _set_spotify_playing(False)

    try:
        execute_spotify_command(SpotifyCommand(action="pause"))
    except SpotifyError:
        pass

    message = "Okej, jag slutar nu."
    print(message)
    _emit_response(message, response_sink)
    if speak_responses:
        speak(get_random_stop_response())


def acknowledge_wake(
    speaker: Optional[SpeechDispatcher] = None,
    *,
    speak_responses: bool = True,
    response_sink: Optional[ResponseSink] = None,
) -> None:
    """Apply the normal wake-word side effects and respond to the user."""
    stop_radio()
    _temporarily_pause_spotify(10.0)
    wake_message = get_random_wake_response()
    print(wake_message)
    _emit_response(wake_message, response_sink)
    if speak_responses:
        _deliver_message(wake_message, speaker)


def _slot_as_text(slots: dict[str, object], key: str) -> str:
    value = slots.get(key)
    if value is None:
        return ""
    return str(value).strip()


def _build_command_text_from_slots(
    original_text: str,
    *,
    intent: str,
    slots: dict[str, object],
) -> str:
    if intent == "weather":
        location = _slot_as_text(slots, "location")
        day = _slot_as_text(slots, "day").lower()
        day = day if day in {"idag", "imorgon"} else ""
        if location and day:
            return f"väder {day} i {location}"
        if location:
            return f"väder i {location}"
        if day:
            return f"väder {day}"
        return original_text

    if intent == "radio":
        action = _slot_as_text(slots, "action").lower()
        channel = _slot_as_text(slots, "channel").lower()
        if action == "news":
            return "spela nyheter"
        if channel in {"p1", "p2", "p3", "p4"}:
            return f"spela radio {channel}"
        return original_text

    if intent == "spotify":
        action = _slot_as_text(slots, "action").lower()
        playlist = _slot_as_text(slots, "playlist")
        query = _slot_as_text(slots, "query")
        action_to_text = {
            "play": "spela spotify",
            "pause": "pausa spotify",
            "resume": "spela spotify",
            "stop": "pausa spotify",
            "next": "nästa låt",
            "previous": "förra låt",
            "shuffle_on": "sätt shuffle på",
            "shuffle_off": "stäng av shuffle",
            "quit": "avsluta spotify",
        }
        if action == "playlist" and playlist:
            return f"spela spellista {playlist}"
        if action == "search" and query:
            return f"spela {query}"
        return action_to_text.get(action, original_text)

    if intent == "vasttrafik":
        destination = _slot_as_text(slots, "destination")
        origin = _slot_as_text(slots, "origin")
        mode = _slot_as_text(slots, "transport_mode").lower()
        mode_text = "spårvagn" if mode == "tram" else "buss" if mode == "bus" else "avgång"
        if destination and origin:
            return f"när går nästa {mode_text} från {origin} till {destination}"
        if origin:
            return f"när går nästa {mode_text} från {origin}"
        if destination:
            return f"när går nästa {mode_text} till {destination}"
        return original_text

    return original_text


def handle_command_text(
    text: str,
    speaker: Optional[SpeechDispatcher] = None,
    *,
    speak_responses: bool = True,
    response_sink: Optional[ResponseSink] = None,
) -> None:
    """Parse and execute a Swedish command expressed as text."""
    command_text = text
    command_kind: Optional[str] = classify_command_text(text)

    if command_kind is None and INTENT_ROUTER_ENABLED:
        streamed_fallback = False
        speech_buffer = ""

        def _handle_fallback_chunk(chunk: str) -> None:
            nonlocal streamed_fallback, speech_buffer
            if not chunk:
                return

            print(chunk, end="", flush=True)
            streamed_fallback = True

            if not speak_responses:
                return

            speech_buffer += chunk
            ready_sentences, remainder = _extract_completed_sentences(speech_buffer)
            speech_buffer = remainder
            for sentence in ready_sentences:
                _deliver_message(sentence, speaker)

        fallback_message = generate_fallback_reply_stream(
            text,
            chunk_sink=_handle_fallback_chunk,
        )
        if fallback_message:
            if streamed_fallback:
                print()
            else:
                print(fallback_message)
            _emit_response(fallback_message, response_sink)
            if speak_responses:
                tail = speech_buffer.strip()
                if tail:
                    _deliver_message(tail, speaker)
            return

    if command_kind == "weather":
        _handle_weather_command(
            command_text,
            speaker,
            speak_responses=speak_responses,
            response_sink=response_sink,
        )
        return

    if command_kind == "radio":
        _handle_radio_command(
            command_text,
            speaker,
            speak_responses=speak_responses,
            response_sink=response_sink,
        )
        return

    if command_kind == "spotify":
        _handle_spotify_command(
            command_text,
            speaker,
            speak_responses=speak_responses,
            response_sink=response_sink,
        )
        return

    if command_kind == "vasttrafik":
        _handle_vasttrafik_command(
            command_text,
            speaker,
            speak_responses=speak_responses,
            response_sink=response_sink,
        )
        return

    if command_kind == "stop":
        _handle_stop_command(
            speak_responses=speak_responses,
            response_sink=response_sink,
        )
        return

    message = "Jag förstod tyvärr inte kommandot."
    print(message)
    _emit_response(message, response_sink)
    if speak_responses:
        speak(get_random_unknown_response())


def run_audio_assistant(wake_word: str, speaker: SpeechDispatcher) -> None:
    """Run the microphone-based assistant loop powered by Whisper."""
    load_whisper_model()

    audio_queue: queue.Queue[bytes] = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"Ljudstatus: {status}", file=sys.stderr)
        audio_queue.put(bytes(indata))

    try:
        input_device, input_info, selected_fallback = _resolve_input_device()
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="int16",
            channels=1,
            device=input_device,
            callback=audio_callback,
        ) as stream:
            stream_sample_rate = int(round(getattr(stream, "samplerate", SAMPLE_RATE)))

            def _transcribe_stream_pcm(audio_bytes: bytes) -> str:
                if not audio_bytes:
                    return ""
                pcm = np.frombuffer(audio_bytes, np.int16)
                if pcm.size == 0:
                    return ""
                audio = (pcm.astype(np.float32) / 32768.0).astype(np.float32)
                return transcribe_audio_array(audio, stream_sample_rate)

            print("Assistenten lyssnar efter väckningsordet... (Ctrl+C för att avsluta)")
            try:
                info = input_info or sd.query_devices(input_device, "input")
                input_name = info.get("name") if info else "okänd"
                selected = input_device if input_device is not None else "default"
                print(f"(Mikrofon: {selected} - {input_name})")
                print(f"(Mikrofon samplingsfrekvens: {stream_sample_rate} Hz)")
                if selected_fallback:
                    print("(Valde en fysisk mikrofon istället för en loopback/systemenhet.)")
            except Exception:
                pass
            mark_idle()

            mode = "idle"  # idle | command
            wake_buffer = bytearray()
            last_wake_inference = 0.0
            command_audio = bytearray()
            last_voice_time: Optional[float] = None
            first_voice_time: Optional[float] = None
            command_started_at: Optional[float] = None
            command_noise_floor = 0.0

            wake_min_bytes = int(WAKE_MIN_SECONDS * SAMPLE_RATE * 2)
            wake_max_bytes = int(WAKE_MAX_SECONDS * SAMPLE_RATE * 2)
            command_max_bytes = int(COMMAND_MAX_SECONDS * SAMPLE_RATE * 2)
            wake_rms_window_bytes = int(1.25 * SAMPLE_RATE * 2)
            wake_rms_threshold = max(25, int(WAKE_RMS_THRESHOLD * 0.35))
            wake_noise_floor = 0.0
            last_wake_ack_at = 0.0
            last_idle_transcript = ""
            last_idle_transcript_at = 0.0
            last_idle_unrecognized_at = 0.0

            while True:
                # Bail out of command mode if the overall timeout expires.
                if (
                    mode == "command"
                    and command_started_at
                    and (time.time() - command_started_at) > COMMAND_TIMEOUT_SECONDS
                ):
                    print("Ingen instruktion hördes. Jag återgår till att lyssna efter väckningsordet.")
                    mode = "idle"
                    command_audio.clear()
                    last_voice_time = None
                    first_voice_time = None
                    command_started_at = None
                    command_noise_floor = 0.0
                    mark_idle()

                data = audio_queue.get()

                if _SELF_AUDIO_SUPPRESSION_EVENT.is_set() or speaker.is_busy():
                    # Drop frames produced by our own playback.
                    wake_buffer.clear()
                    command_audio.clear()
                    last_voice_time = None
                    first_voice_time = None
                    command_noise_floor = 0.0
                    continue

                if mode == "idle":
                    _maybe_duck_playback(data)
                    wake_buffer.extend(data)
                    if len(wake_buffer) > wake_max_bytes:
                        del wake_buffer[: len(wake_buffer) - wake_max_bytes]

                    now = time.time()
                    recent_window = bytes(wake_buffer[-wake_rms_window_bytes:])
                    recent_rms = audioop.rms(recent_window, 2) if recent_window else 0
                    if wake_noise_floor <= 0:
                        wake_noise_floor = float(recent_rms)
                    elif recent_rms <= (wake_noise_floor * 3.0 + 4.0):
                        wake_noise_floor = (wake_noise_floor * 0.92) + (recent_rms * 0.08)

                    adaptive_wake_rms_threshold = max(
                        8,
                        min(wake_rms_threshold, int(wake_noise_floor * 4.0 + 12.0)),
                    )
                    if (
                        len(wake_buffer) >= wake_min_bytes
                        and (now - last_wake_inference) >= WAKE_INFERENCE_COOLDOWN_SECONDS
                        and recent_rms >= adaptive_wake_rms_threshold
                    ):
                        transcript = _transcribe_stream_pcm(bytes(wake_buffer))
                        last_wake_inference = now
                        if transcript:
                            if transcript != last_idle_transcript or (
                                now - last_idle_transcript_at
                            ) >= 2.0:
                                print(f"Hörde: \"{transcript}\"")
                            last_idle_transcript = transcript
                            last_idle_transcript_at = now
                        elif (now - last_idle_unrecognized_at) >= 4.0:
                            print("Hörde tal men kunde inte tolka det.")
                            last_idle_unrecognized_at = now
                        if transcript and is_wake_phrase(transcript, wake_word):
                            ack_now = time.time()
                            if (ack_now - last_wake_ack_at) >= WAKE_REPEAT_DEDUP_SECONDS:
                                acknowledge_wake(speaker)
                                _wait_for_speaker_idle(speaker)
                                last_wake_ack_at = ack_now
                            trailing_command = _extract_trailing_command_after_wake(
                                transcript,
                                wake_word,
                            )
                            while True:
                                try:
                                    audio_queue.get_nowait()
                                except queue.Empty:
                                    break
                            wake_buffer.clear()
                            if trailing_command:
                                print(f"Hörde: \"{trailing_command}\"")
                                mark_thinking()
                                handle_command_text(trailing_command, speaker)
                                mode = "idle"
                                mark_idle()
                            else:
                                mode = "command"
                                command_started_at = time.time()
                                command_audio.clear()
                                last_voice_time = None
                                first_voice_time = None
                                command_noise_floor = 0.0
                                mark_listening()
                            continue

                        if transcript and classify_command_text(transcript) == "stop":
                            print(f"Hörde: \"{transcript}\"")
                            mark_thinking()
                            handle_command_text(transcript, speaker)
                            while True:
                                try:
                                    audio_queue.get_nowait()
                                except queue.Empty:
                                    break
                            mode = "idle"
                            wake_buffer.clear()
                            mark_idle()
                else:
                    command_audio.extend(data)
                    if len(command_audio) > command_max_bytes:
                        del command_audio[: len(command_audio) - command_max_bytes]

                    now = time.time()
                    rms = audioop.rms(data, 2)
                    if command_noise_floor <= 0:
                        command_noise_floor = float(rms)
                    elif rms <= (command_noise_floor * 3.0 + 4.0):
                        command_noise_floor = (command_noise_floor * 0.92) + (rms * 0.08)

                    adaptive_command_rms_threshold = max(
                        12,
                        min(COMMAND_RMS_THRESHOLD, int(command_noise_floor * 3.5 + 10.0)),
                    )
                    if rms >= adaptive_command_rms_threshold:
                        last_voice_time = now
                        if first_voice_time is None:
                            first_voice_time = now

                    silence_elapsed = (now - last_voice_time) if last_voice_time else 0.0
                    voice_elapsed = (now - first_voice_time) if first_voice_time else 0.0
                    timed_out = (
                        command_started_at
                        and (now - command_started_at) > COMMAND_TIMEOUT_SECONDS
                    )
                    ready = (
                        first_voice_time is not None
                        and silence_elapsed >= COMMAND_SILENCE_SECONDS
                        and voice_elapsed >= COMMAND_MIN_SECONDS
                        and len(command_audio) >= int(0.8 * SAMPLE_RATE * 2)
                    ) or timed_out

                    if ready:
                        audio_bytes = bytes(command_audio)
                        command_audio.clear()
                        last_voice_time = None
                        first_voice_time = None
                        command_started_at = None
                        command_noise_floor = 0.0

                        if not audio_bytes:
                            print("Jag kunde inte uppfatta kommandot.")
                            mode = "idle"
                            mark_idle()
                            continue

                        transcript = _transcribe_stream_pcm(audio_bytes)
                        if not transcript:
                            print("Jag kunde inte uppfatta kommandot.")
                            mode = "idle"
                            mark_idle()
                            continue

                        if normalize_text(transcript) == normalize_text(wake_word):
                            ack_now = time.time()
                            if (ack_now - last_wake_ack_at) >= WAKE_REPEAT_DEDUP_SECONDS:
                                acknowledge_wake(speaker)
                                _wait_for_speaker_idle(speaker)
                                last_wake_ack_at = ack_now
                            while True:
                                try:
                                    audio_queue.get_nowait()
                                except queue.Empty:
                                    break
                            mode = "command"
                            command_started_at = time.time()
                            command_audio.clear()
                            last_voice_time = None
                            first_voice_time = None
                            command_noise_floor = 0.0
                            mark_listening()
                            continue

                        print(f"Hörde: \"{transcript}\"")
                        mark_thinking()
                        handle_command_text(transcript, speaker)
                        mode = "idle"
                        mark_idle()

    except KeyboardInterrupt:
        mark_idle()
        print("\nAvslutar assistenten. Hej då!")


def run_text_assistant(wake_word: str, speaker: Optional[SpeechDispatcher] = None) -> None:
    """Run the assistant in text-only mode."""
    print("Textläge aktiverat. Skriv det du vill att assistenten ska höra.")
    print("Avsluta genom att skriva 'exit', 'quit' eller 'sluta'.")
    mode = "idle"
    mark_idle()

    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            mark_idle()
            print("\nAvslutar assistenten. Hej då!")
            break

        if not line:
            continue

        if line.lower() in {"exit", "quit", "sluta"}:
            mark_idle()
            print("Avslutar assistenten. Hej då!")
            break

        print(f"Hörde: \"{line}\"")

        if mode == "idle":
            if classify_command_text(line) == "stop":
                mark_thinking()
                handle_command_text(line, speaker)
                mode = "idle"
                mark_idle()
            elif is_wake_phrase(line, wake_word):
                acknowledge_wake(speaker)
                trailing_command = _extract_trailing_command_after_wake(line, wake_word)
                if trailing_command:
                    mark_thinking()
                    handle_command_text(trailing_command, speaker)
                    mode = "idle"
                    mark_idle()
                else:
                    mode = "command"
                    mark_listening()
        elif mode == "command":
            mark_thinking()
            handle_command_text(line, speaker)
            mode = "idle"
            mark_idle()


def run_assistant(wake_word: str, text_mode: bool) -> None:
    """Run the assistant in either audio or text mode."""
    speaker = SpeechDispatcher()
    try:
        if text_mode:
            run_text_assistant(wake_word, speaker)
        else:
            run_audio_assistant(wake_word, speaker)
    finally:
        speaker.close()
        stop_radio()
