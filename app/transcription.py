from __future__ import annotations

from io import BytesIO
import json
import logging
import math
import mimetypes
import wave
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, runtime_checkable

import httpx
import numpy as np

logger = logging.getLogger(__name__)
_config = import_module("app.config")

Settings = _config.Settings


class TranscriptionError(RuntimeError):
    pass


class _EmptyTranscriptError(TranscriptionError):
    """Gradium answered 200 but streamed no text."""

    def __init__(self, summary: str) -> None:
        super().__init__(f"Gradium transcription response missing text: {summary}")
        self.summary = summary


def _stream_summary(response: httpx.Response) -> str:
    """Event types and the last event of an NDJSON stream, for logs. No transcript text."""
    counts: dict[str, int] = {}
    last = ""
    for line in response.text.splitlines():
        if not line.strip():
            continue
        last = line.strip()
        try:
            event_type = str(json.loads(last).get("type"))
        except (json.JSONDecodeError, AttributeError):
            event_type = "unparsable"
        counts[event_type] = counts.get(event_type, 0) + 1
    return f"events={json.dumps(counts, sort_keys=True)} last={last[:300]}"


class TranscriptionConfigError(TranscriptionError):
    pass


@runtime_checkable
class TranscriptionClient(Protocol):
    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class _GradiumRequestConfig:
    base_url: str
    api_key: str
    path: str
    model: str | None
    language: str
    timeout_seconds: float
    max_audio_seconds: int


@dataclass(frozen=True)
class _PreparedAudioRequest:
    body: bytes
    content_type: str
    input_format: str | None


class GradiumTranscriber:
    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if settings.gradium_transcription_transport.lower() != "rest":
            raise TranscriptionConfigError("Gradium transcription transport must be rest")

        if not settings.gradium_api_base_url:
            raise TranscriptionConfigError("GRADIUM_API_BASE_URL is required")

        if not settings.gradium_api_key:
            raise TranscriptionConfigError("GRADIUM_API_KEY is required")

        self._config = _GradiumRequestConfig(
            base_url=settings.gradium_api_base_url,
            api_key=settings.gradium_api_key,
            path=_normalize_transcription_path(settings.gradium_transcription_path),
            model=settings.gradium_transcription_model,
            language=settings.gradium_language,
            timeout_seconds=float(settings.gradium_timeout_seconds),
            max_audio_seconds=settings.max_audio_seconds,
        )
        self._client = client or httpx.AsyncClient(
            base_url=self._config.base_url,
            timeout=httpx.Timeout(self._config.timeout_seconds),
        )
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> str:
        prepared_request = _prepare_audio_request(
            audio_bytes,
            filename=filename,
            content_type=content_type,
            max_seconds=self._config.max_audio_seconds,
        )
        params: dict[str, str] = {"json_config": json.dumps({"language": self._config.language})}
        if self._config.model:
            params["model_name"] = self._config.model
        if prepared_request.input_format:
            params["input_format"] = prepared_request.input_format

        try:
            return await self._post_and_parse(prepared_request, params)
        except _EmptyTranscriptError as first:
            # Gradium now and then ends a stream after "ready" with no text, for
            # audio it transcribes fine on a second try. Retry once, visibly.
            logger.warning("gradium_empty_transcript_retry %s", first.summary)
        return await self._post_and_parse(prepared_request, params)

    async def _post_and_parse(
        self, prepared_request: _PreparedAudioRequest, params: dict[str, str]
    ) -> str:
        try:
            response = await self._client.post(
                self._config.path,
                params=params,
                headers={
                    "x-api-key": self._config.api_key,
                    "Content-Type": prepared_request.content_type,
                },
                content=prepared_request.body,
            )
        except httpx.TimeoutException as exc:
            raise TranscriptionError("Gradium transcription request timed out") from exc
        except httpx.HTTPError as exc:
            raise TranscriptionError("Gradium transcription request failed") from exc

        if response.is_error:
            raise TranscriptionError(
                f"Gradium transcription failed with HTTP {response.status_code}: "
                f"{_response_excerpt(response)}"
            )

        transcript_parts: list[str] = []
        for raw_line in response.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TranscriptionError(
                    f"Gradium transcription returned invalid NDJSON: {_response_excerpt(response)}"
                ) from exc

            if not isinstance(payload, dict):
                raise TranscriptionError(
                    f"Gradium transcription returned unexpected payload: {_response_excerpt(response)}"
                )

            message_type = payload.get("type")
            if message_type == "text":
                text = payload.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise TranscriptionError(
                        "Gradium transcription text event missing text: "
                        f"{_response_excerpt(response)}"
                    )
                transcript_parts.append(text.strip())
                continue

            if message_type == "error":
                message = payload.get("message")
                if isinstance(message, str) and message.strip():
                    raise TranscriptionError(
                        f"Gradium transcription stream failed: {message.strip()}"
                    )
                raise TranscriptionError(
                    "Gradium transcription stream failed without an error message"
                )

        transcript = " ".join(part for part in transcript_parts if part)
        if not transcript.strip():
            raise _EmptyTranscriptError(_stream_summary(response))

        return transcript.strip()


def _resolve_audio_content_type(*, filename: str | None, content_type: str | None) -> str:
    if content_type and content_type.strip():
        return content_type.strip()

    if filename:
        guessed_content_type, _ = mimetypes.guess_type(filename)
        if guessed_content_type:
            return guessed_content_type

    raise TranscriptionError(
        "Gradium transcription requires an audio content type or a recognizable filename"
    )


def _normalize_transcription_path(path: str) -> str:
    """Trim the configured path, falling back to the default when it is blank.

    The value is otherwise used exactly as configured: rewriting it in code
    would make the setting a no-op and stop the service being pointed at an
    OpenAI-compatible Whisper endpoint.
    """
    return path.strip() or "/post/speech/asr"


# 16 kHz mono s16le.
_PCM_BYTES_PER_SECOND = 32_000
# 16 kbps, half the app's recording bitrate: what a file that cannot be measured
# is assumed to be, so it is charged for more audio than it likely holds.
_UNMEASURED_BYTES_PER_SECOND = 2_000


def measure_audio_seconds(audio_bytes: bytes, *, content_type: str | None) -> int:
    """How long an upload is, rounded up, from its packets and never the client's word.

    Reads packet timestamps without decoding, so it is cheap. Browser WebM has
    no duration in its header, which is why the header is not asked. A file
    that cannot be read is charged by size; transcription will then reject it.
    """
    if (content_type or "").split(";", 1)[0].strip().lower() == "audio/pcm":
        return max(1, math.ceil(len(audio_bytes) / _PCM_BYTES_PER_SECOND))

    import av  # PyAV bundles FFmpeg; imported here to keep it off the Lambda init path.

    start: float | None = None
    end = 0.0
    try:
        with av.open(BytesIO(audio_bytes)) as container:
            for packet in container.demux(audio=0) if container.streams.audio else ():
                if packet.pts is None or packet.time_base is None:
                    continue
                packet_start = float(packet.pts * packet.time_base)
                start = packet_start if start is None else min(start, packet_start)
                end = max(end, packet_start + float((packet.duration or 0) * packet.time_base))
    except av.FFmpegError:
        start = None
    if start is None or end <= start:
        return max(1, math.ceil(len(audio_bytes) / _UNMEASURED_BYTES_PER_SECOND))
    return max(1, math.ceil(end - start))


def _prepare_audio_request(
    audio_bytes: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    max_seconds: int,
) -> _PreparedAudioRequest:
    resolved_content_type = _resolve_audio_content_type(
        filename=filename,
        content_type=content_type,
    )
    if _is_gradium_native_content_type(resolved_content_type):
        return _PreparedAudioRequest(
            body=audio_bytes,
            content_type=resolved_content_type,
            input_format=None,
        )

    if not _is_wav_content_type(resolved_content_type):
        # Gradium reads only WAV, PCM and Ogg. Browsers record WebM/Opus and phones
        # M4A/AAC, so everything else is decoded to the PCM Gradium takes for WAV.
        return _PreparedAudioRequest(
            body=_decode_to_pcm_16000(audio_bytes, max_seconds=max_seconds),
            content_type="audio/pcm",
            input_format="pcm_16000",
        )

    converted_bytes = _convert_wav_to_pcm_16000(audio_bytes)
    if converted_bytes is None:
        return _PreparedAudioRequest(
            body=audio_bytes,
            content_type=resolved_content_type,
            input_format=None,
        )

    return _PreparedAudioRequest(
        body=converted_bytes,
        content_type="audio/pcm",
        input_format="pcm_16000",
    )


_GRADIUM_NATIVE_CONTENT_TYPES = frozenset({"audio/pcm", "audio/ogg"})


def _is_gradium_native_content_type(content_type: str) -> bool:
    return content_type.split(";", 1)[0].strip().lower() in _GRADIUM_NATIVE_CONTENT_TYPES


def _decode_to_pcm_16000(audio_bytes: bytes, *, max_seconds: int) -> bytes:
    """Decode any container and codec FFmpeg knows into 16 kHz mono s16le PCM.

    Stops past `max_seconds`: timestamps can lie about the length (see
    measure_audio_seconds), decoded samples cannot.
    """
    import av  # PyAV bundles FFmpeg; imported here to keep it off the Lambda init path.

    pcm = bytearray()
    try:
        with av.open(BytesIO(audio_bytes)) as container:
            if not container.streams.audio:
                raise TranscriptionError("could not decode the recording: no audio stream")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16_000)
            for frame in container.decode(container.streams.audio[0]):
                for resampled in resampler.resample(frame):
                    pcm += resampled.to_ndarray().tobytes()
                if len(pcm) > max_seconds * _PCM_BYTES_PER_SECOND:
                    raise TranscriptionError(
                        f"the recording is longer than {max_seconds} seconds"
                    )
            for resampled in resampler.resample(None):
                pcm += resampled.to_ndarray().tobytes()
    except av.FFmpegError as exc:
        raise TranscriptionError(
            f"could not decode the recording: {exc.__class__.__name__}"
        ) from exc
    if not pcm:
        raise TranscriptionError("could not decode the recording: no audio samples")
    return bytes(pcm)


def _is_wav_content_type(content_type: str) -> bool:
    normalized = content_type.strip().lower()
    return normalized in {
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/vnd.wave",
    }


def _convert_wav_to_pcm_16000(audio_bytes: bytes) -> bytes | None:
    try:
        with wave.open(BytesIO(audio_bytes), "rb") as wav_file:
            channel_count = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frame_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            raw_frames = wav_file.readframes(frame_count)
    except wave.Error:
        return None

    samples = _decode_pcm_frames(
        raw_frames,
        sample_width=sample_width,
        channel_count=channel_count,
    )
    mono_samples = _mix_to_mono(samples)
    resampled_samples = _resample_audio(mono_samples, source_rate=frame_rate, target_rate=16_000)
    clipped_samples = np.clip(np.rint(resampled_samples), -32768, 32767).astype("<i2")
    return clipped_samples.tobytes()


def _decode_pcm_frames(raw_frames: bytes, *, sample_width: int, channel_count: int) -> np.ndarray:
    if sample_width == 2:
        decoded = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32)
    elif sample_width == 3:
        frame_bytes = np.frombuffer(raw_frames, dtype=np.uint8).reshape(-1, 3)
        decoded = (
            frame_bytes[:, 0].astype(np.int32)
            | (frame_bytes[:, 1].astype(np.int32) << 8)
            | (frame_bytes[:, 2].astype(np.int32) << 16)
        )
        sign_mask = 1 << 23
        decoded = ((decoded ^ sign_mask) - sign_mask).astype(np.float32)
    elif sample_width == 4:
        decoded = np.frombuffer(raw_frames, dtype="<i4").astype(np.float32)
    else:
        raise TranscriptionError(f"unsupported WAV sample width: {sample_width}")

    if decoded.size % channel_count != 0:
        raise TranscriptionError("invalid WAV frame data")
    return decoded.reshape(-1, channel_count)


def _mix_to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.shape[1] == 1:
        return samples[:, 0]
    return samples.mean(axis=1)


def _resample_audio(samples: np.ndarray, *, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate <= 0:
        raise TranscriptionError("WAV sample rate must be positive")
    if source_rate == target_rate or samples.size == 0:
        return samples

    target_length = max(1, round(samples.size * target_rate / source_rate))
    source_positions = np.arange(samples.size, dtype=np.float64)
    target_positions = np.linspace(0, samples.size - 1, num=target_length, dtype=np.float64)
    return np.interp(target_positions, source_positions, samples)


def _response_excerpt(response: httpx.Response, limit: int = 240) -> str:
    try:
        content = response.text.strip()
    except Exception:
        content = ""

    if not content:
        return "<empty response>"

    normalized = " ".join(content.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit] + "..."
