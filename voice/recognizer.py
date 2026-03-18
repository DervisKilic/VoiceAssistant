"""Whisper-based speech recognition helpers."""

from __future__ import annotations

import io
import wave
from typing import Optional

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from voice.settings import SAMPLE_RATE, WHISPER_BEAM_SIZE, WHISPER_MODEL_ID


_PROCESSOR: Optional[WhisperProcessor] = None
_MODEL: Optional[WhisperForConditionalGeneration] = None
_DEVICE: Optional[torch.device] = None


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_whisper_model(model_id: str = WHISPER_MODEL_ID) -> None:
    """Load the Whisper model and processor once, on CUDA, MPS, or CPU."""
    global _PROCESSOR, _MODEL, _DEVICE
    if _MODEL is not None and _PROCESSOR is not None:
        return

    _DEVICE = _select_device()
    _PROCESSOR = WhisperProcessor.from_pretrained(model_id)
    _MODEL = WhisperForConditionalGeneration.from_pretrained(model_id)
    _MODEL.to(_DEVICE)
    _MODEL.eval()


def _ensure_model() -> None:
    if _MODEL is None or _PROCESSOR is None:
        load_whisper_model()


def _generate_transcription(
    audio: np.ndarray,
    sample_rate: int,
    *,
    language: str,
    beam_size: int,
    max_length: int,
) -> str:
    _ensure_model()
    inputs = _PROCESSOR(
        audio,
        sampling_rate=sample_rate,
        return_tensors="pt",
        return_attention_mask=True,
    )
    input_features = inputs.input_features.to(_DEVICE)
    attention_mask = inputs.attention_mask.to(_DEVICE)

    with torch.inference_mode():
        generated_ids = _MODEL.generate(
            input_features=input_features,
            attention_mask=attention_mask,
            language=language,
            task="transcribe",
            num_beams=beam_size,
            max_length=max_length,
        )

    transcription = _PROCESSOR.batch_decode(generated_ids, skip_special_tokens=True)
    if not transcription:
        return ""
    return transcription[0].strip()


def transcribe_audio(
    audio_bytes: bytes,
    *,
    language: str = "sv",
    beam_size: int = WHISPER_BEAM_SIZE,
    max_length: int = 448,
) -> str:
    """Transcribe 16 kHz mono PCM audio bytes to text using Whisper."""
    _ensure_model()
    if not audio_bytes:
        return ""

    audio = np.frombuffer(audio_bytes, np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        return ""

    return _generate_transcription(
        audio,
        SAMPLE_RATE,
        language=language,
        beam_size=beam_size,
        max_length=max_length,
    )


def _resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)

    duration = audio.shape[0] / float(src_rate)
    target_frames = max(1, int(round(duration * dst_rate)))
    if target_frames == audio.shape[0]:
        return audio.astype(np.float32, copy=False)

    src_times = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
    dst_times = np.linspace(0.0, duration, num=target_frames, endpoint=False)
    return np.interp(dst_times, src_times, audio.astype(np.float32, copy=False)).astype(
        np.float32,
        copy=False,
    )


def transcribe_audio_array(
    audio: np.ndarray,
    sample_rate: int,
    *,
    language: str = "sv",
    beam_size: int = WHISPER_BEAM_SIZE,
    max_length: int = 448,
) -> str:
    """Transcribe a mono float audio array at any sample rate."""
    _ensure_model()
    if audio.size == 0:
        return ""

    normalized = np.asarray(audio, dtype=np.float32)
    if normalized.ndim != 1:
        normalized = normalized.reshape(-1)
    if normalized.size == 0:
        return ""

    normalized = np.clip(normalized, -1.0, 1.0)
    if sample_rate != SAMPLE_RATE:
        normalized = _resample_audio(normalized, sample_rate, SAMPLE_RATE)

    if normalized.size == 0:
        return ""

    return _generate_transcription(
        normalized,
        SAMPLE_RATE,
        language=language,
        beam_size=beam_size,
        max_length=max_length,
    )


def transcribe_wav_bytes(
    wav_bytes: bytes,
    *,
    language: str = "sv",
    beam_size: int = WHISPER_BEAM_SIZE,
    max_length: int = 448,
) -> str:
    """Transcribe a WAV payload by decoding and resampling it first."""
    if not wav_bytes:
        return ""

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    if not frames or sample_width not in {1, 2, 4}:
        return ""

    dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
    audio = np.frombuffer(frames, dtype=dtype_map[sample_width])
    if audio.size == 0:
        return ""

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_width == 1:
        normalized = ((audio.astype(np.float32) - 128.0) / 128.0).astype(np.float32)
    elif sample_width == 2:
        normalized = (audio.astype(np.float32) / 32768.0).astype(np.float32)
    else:
        normalized = (audio.astype(np.float32) / 2147483648.0).astype(np.float32)

    return transcribe_audio_array(
        normalized,
        sample_rate,
        language=language,
        beam_size=beam_size,
        max_length=max_length,
    )
