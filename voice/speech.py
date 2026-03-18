"""
Text-to-speech helpers backed by Piper's Python runtime.
"""

from __future__ import annotations

import atexit
import queue
import re
import threading
from pathlib import Path
from typing import Any, Iterator, List, Optional

import numpy as np
import piper
import sounddevice as sd

from voice.settings import OUTPUT_DEVICE, VOICE_ASSETS_DIR, VOICE_CONFIG_PATH, VOICE_MODEL_PATH

_SEGMENT_SPLIT_REGEX = re.compile(r"([.!?]+)")
_SEGMENT_SILENCE_SECONDS = 0.12
_SHORT_UTTERANCE_WORD_LIMIT = 3
_BASE_LENGTH_SCALE = 1.4
_SHORT_UTTERANCE_SCALE = 1.5


class PiperTtsEngine:
    """Owns Piper voice loading, synthesis, and audio playback."""

    def __init__(self) -> None:
        self._voice_lock = threading.Lock()
        self._voice: Optional[piper.PiperVoice] = None
        self._sample_rate = 22_050
        self._output_device = OUTPUT_DEVICE
        self._model_path = _normalize_path(VOICE_MODEL_PATH)
        self._config_path = _normalize_path(VOICE_CONFIG_PATH)
        self._stop_event = threading.Event()
        self._warned = False
        self._warmup_started = False
        self._warmup_warning_emitted = False
        self._device_notice_emitted = False

    def _load_voice(self) -> piper.PiperVoice:
        with self._voice_lock:
            if self._voice is not None:
                return self._voice

            if not self._model_path.exists():
                raise FileNotFoundError(f"TTS model missing: {self._model_path}")
            if not self._config_path.exists():
                raise FileNotFoundError(f"TTS config missing: {self._config_path}")

            self._voice = piper.PiperVoice.load(
                model_path=str(self._model_path),
                config_path=str(self._config_path),
            )
            self._sample_rate = int(getattr(self._voice.config, "sample_rate", 22_050))
            return self._voice

    def set_voice_files(self, model_path: Path, config_path: Path) -> None:
        model = _normalize_path(model_path)
        config = _normalize_path(config_path)
        if not model.exists():
            raise FileNotFoundError(f"TTS model missing: {model}")
        if not config.exists():
            raise FileNotFoundError(f"TTS config missing: {config}")

        with self._voice_lock:
            if self._model_path == model and self._config_path == config:
                return
            self._model_path = model
            self._config_path = config
            self._voice = None
            self._sample_rate = 22_050
            self._warned = False
            self._warmup_started = False

        self.stop()

    def get_voice_files(self) -> tuple[Path, Path]:
        with self._voice_lock:
            return self._model_path, self._config_path

    def _announce_device(self, device: Optional[int | str], info: Optional[dict]) -> None:
        if self._device_notice_emitted:
            return
        if info:
            name = info.get("name") or "unknown"
        elif device is not None:
            name = str(device)
        else:
            name = "default"
        print(f"(TTS output device: {device if device is not None else 'default'} - {name})")
        self._device_notice_emitted = True

    def _resolve_output_device(self) -> tuple[Optional[int | str], Optional[dict]]:
        """Pick a working output device, preferring the configured/default one."""
        device = self._output_device

        if device is not None:
            try:
                sd.check_output_settings(device=device, channels=1, dtype="int16")
                self._set_sounddevice_default_output(device)
                info = sd.query_devices(device, "output")
                self._announce_device(device, info)
                return device, info
            except Exception:
                pass

        try:
            default_out = None
            if isinstance(sd.default.device, (list, tuple)) and len(sd.default.device) == 2:
                default_out = sd.default.device[1]

            info = sd.query_devices(default_out, "output")
            if info and "default" in info.get("name", "").lower():
                raise ValueError("default device is a plug; prefer physical device")

            sd.check_output_settings(device=default_out, channels=1, dtype="int16")
            if default_out is not None:
                self._set_sounddevice_default_output(default_out)
            self._announce_device(default_out, info)
            return default_out, info
        except Exception:
            pass

        for index, info in enumerate(sd.query_devices()):
            if info.get("max_output_channels", 0) < 1:
                continue
            try:
                sd.check_output_settings(device=index, channels=1, dtype="int16")
                self._set_sounddevice_default_output(index)
                self._announce_device(index, info)
                return index, info
            except Exception:
                continue

        return None, None

    @staticmethod
    def _set_sounddevice_default_output(device: int | str) -> None:
        try:
            current_input = None
            if isinstance(sd.default.device, (list, tuple)) and len(sd.default.device) == 2:
                current_input = sd.default.device[0]
            sd.default.device = (current_input, device)
        except Exception:
            pass

    @staticmethod
    def _resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
        if src_rate == dst_rate or audio.size == 0:
            return audio

        audio_float = audio.astype(np.float32)
        duration = audio_float.shape[0] / float(src_rate)
        new_frames = max(1, int(round(duration * dst_rate)))
        if new_frames == audio_float.shape[0]:
            return audio

        src_times = np.linspace(0.0, duration, num=audio_float.shape[0], endpoint=False)
        dst_times = np.linspace(0.0, duration, num=new_frames, endpoint=False)
        resampled = np.interp(dst_times, src_times, audio_float)
        return np.clip(resampled, -32768.0, 32767.0).astype(np.int16)

    @staticmethod
    def _split_text_segments(text: str) -> List[str]:
        parts = _SEGMENT_SPLIT_REGEX.split(text)
        segments: List[str] = []
        buffer: List[str] = []

        for part in parts:
            if not part:
                continue
            buffer.append(part)
            if _SEGMENT_SPLIT_REGEX.fullmatch(part):
                segment = "".join(buffer).strip()
                buffer.clear()
                if segment:
                    segments.append(segment)

        if buffer:
            segment = "".join(buffer).strip()
            if segment:
                segments.append(segment)

        return segments or [text]

    def _queue_iterator(
        self,
        audio_queue: "queue.Queue[Optional[np.ndarray]]",
    ) -> Iterator[np.ndarray]:
        while True:
            try:
                item = audio_queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue

            if item is None:
                audio_queue.task_done()
                break

            yield item
            audio_queue.task_done()

    def _play_audio_stream(self, audio_iter: Iterator[np.ndarray]) -> None:
        device, device_info = self._resolve_output_device()
        preferred_rates: List[int] = []

        if device_info:
            rate = device_info.get("default_samplerate")
            if rate and rate > 0:
                preferred_rates.append(int(rate))
        preferred_rates.append(self._sample_rate)

        last_error: Optional[sd.PortAudioError] = None

        for playback_rate in dict.fromkeys(preferred_rates):
            try:
                with sd.OutputStream(
                    samplerate=playback_rate,
                    dtype="int16",
                    channels=1,
                    device=device,
                ) as stream:
                    for audio in audio_iter:
                        if self._stop_event.is_set():
                            break

                        output = (
                            audio
                            if playback_rate == self._sample_rate
                            else self._resample_audio(audio, self._sample_rate, playback_rate)
                        )
                        if output.size == 0:
                            continue
                        stream.write(output)

                    try:
                        stream.stop()
                    except Exception:
                        pass
                return
            except sd.PortAudioError as err:
                last_error = err
                continue

        if last_error:
            raise last_error
        raise RuntimeError("failed to play Piper audio stream")

    def speak(self, text: str) -> None:
        message = text.strip()
        if not message:
            return

        try:
            voice = self._load_voice()
            self._stop_event.clear()

            segments = self._split_text_segments(message)
            audio_queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue()
            producer_errors: List[Exception] = []

            silence: Optional[np.ndarray] = None
            if _SEGMENT_SILENCE_SECONDS > 0:
                silence_frames = int(round(self._sample_rate * _SEGMENT_SILENCE_SECONDS))
                if silence_frames > 0:
                    silence = np.zeros(silence_frames, dtype=np.int16)

            def producer() -> None:
                try:
                    for segment in segments:
                        if self._stop_event.is_set():
                            return

                        word_count = len(segment.split())
                        length_scale = (
                            _SHORT_UTTERANCE_SCALE
                            if 0 < word_count <= _SHORT_UTTERANCE_WORD_LIMIT
                            else _BASE_LENGTH_SCALE
                        )
                        synthesis_config = piper.SynthesisConfig(length_scale=length_scale)

                        for chunk in voice.synthesize(segment, syn_config=synthesis_config):
                            if self._stop_event.is_set():
                                return

                            audio_float = np.asarray(chunk.audio_float_array, dtype=np.float32)
                            if audio_float.size == 0:
                                continue

                            audio_int16 = np.clip(audio_float, -1.0, 1.0)
                            audio_int16 = (audio_int16 * 32767.0).astype(np.int16)
                            audio_queue.put(audio_int16)

                            if silence is not None and not self._stop_event.is_set():
                                audio_queue.put(silence)
                except Exception as exc:  # pragma: no cover - propagate best-effort audio errors
                    producer_errors.append(exc)
                finally:
                    audio_queue.put(None)

            producer_thread = threading.Thread(target=producer, daemon=True)
            producer_thread.start()

            try:
                self._play_audio_stream(self._queue_iterator(audio_queue))
            finally:
                producer_thread.join(timeout=1.0)

            if producer_errors:
                raise producer_errors[0]
        except Exception as exc:  # pragma: no cover - audio pipeline is best-effort
            if not self._warned:
                print(f"(TTS inactive: {exc})")
                self._warned = True
        finally:
            self._stop_event.clear()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            sd.stop()
        except Exception:
            pass

    def warm_up(self) -> None:
        if self._warmup_started:
            return

        self._warmup_started = True
        try:
            voice = self._load_voice()
            try:
                for _ in voice.synthesize("hej"):
                    break
            except Exception as exc:
                if not self._warmup_warning_emitted:
                    print(f"(TTS warmup failed: {exc})")
                    self._warmup_warning_emitted = True
        except Exception as exc:
            if not self._warmup_warning_emitted:
                print(f"(TTS warmup failed: {exc})")
                self._warmup_warning_emitted = True
            self._warmup_started = False

def _normalize_path(path: Path) -> Path:
    try:
        return path.expanduser().resolve()
    except FileNotFoundError:
        return path.expanduser()


def _config_for_model(model_path: Path) -> Path:
    return model_path.with_name(f"{model_path.name}.json")


def _to_model_entry(model_path: Path, config_path: Path) -> dict[str, str]:
    normalized_model = _normalize_path(model_path)
    normalized_config = _normalize_path(config_path)
    return {
        "id": str(normalized_model),
        "name": normalized_model.stem,
        "modelPath": str(normalized_model),
        "configPath": str(normalized_config),
    }


def list_tts_models() -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    if VOICE_ASSETS_DIR.exists():
        for model_path in sorted(VOICE_ASSETS_DIR.glob("*.onnx")):
            config_path = _config_for_model(model_path)
            if not config_path.exists():
                continue
            entry = _to_model_entry(model_path, config_path)
            if entry["id"] in seen_ids:
                continue
            seen_ids.add(entry["id"])
            entries.append(entry)

    current_model, current_config = _ENGINE.get_voice_files()
    if current_model.exists() and current_config.exists():
        current_entry = _to_model_entry(current_model, current_config)
        if current_entry["id"] not in seen_ids:
            entries.append(current_entry)

    return entries


def get_tts_state() -> dict[str, Any]:
    current_model, _ = _ENGINE.get_voice_files()
    return {
        "selectedModel": str(_normalize_path(current_model)),
        "models": list_tts_models(),
    }


def set_tts_model(model_id: str) -> dict[str, Any]:
    target_id = model_id.strip()
    if not target_id:
        raise ValueError("Ingen TTS-modell angavs.")

    model_map = {entry["id"]: entry for entry in list_tts_models()}
    selected = model_map.get(target_id)
    if not selected:
        raise ValueError("Okänd TTS-modell.")

    _ENGINE.set_voice_files(
        Path(selected["modelPath"]),
        Path(selected["configPath"]),
    )
    return get_tts_state()


_ENGINE = PiperTtsEngine()


def speak(text: str) -> None:
    _ENGINE.speak(text)


def stop_speaking() -> None:
    _ENGINE.stop()


def warm_up_tts() -> None:
    _ENGINE.warm_up()


def shutdown_tts() -> None:
    _ENGINE.stop()


atexit.register(shutdown_tts)
