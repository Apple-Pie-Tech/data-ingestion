from __future__ import annotations

from io import BytesIO
from importlib import import_module
import json
import wave

import httpx
import numpy as np
import pytest

_config = import_module("app.config")
_transcription = import_module("app.transcription")

Settings = _config.Settings
GradiumTranscriber = _transcription.GradiumTranscriber
TranscriptionError = _transcription.TranscriptionError


def make_settings(*, gradium_transcription_path: str = "/post/speech/asr") -> Settings:
    return Settings(
        gradium_api_base_url="https://gradium.example",
        gradium_api_key="super-secret-key",
        gradium_transcription_model="default",
        gradium_transcription_path=gradium_transcription_path,
        gradium_transcription_transport="rest",
        gradium_timeout_seconds=3,
    )


@pytest.mark.asyncio
async def test_gradium_transcriber_returns_transcript_and_sends_expected_request() -> None:
    seen_request: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_request["method"] = request.method
        seen_request["url"] = str(request.url)
        seen_request["path"] = request.url.path
        seen_request["params"] = dict(request.url.params)
        seen_request["api_key"] = request.headers.get("x-api-key", "")
        seen_request["content_type"] = request.headers.get("content-type", "")
        seen_request["body"] = request.content
        return httpx.Response(
            200,
            text='{"type":"text","text":"hello"}\n\n'
            '{"type":"text","text":"apple pie"}\n'
            '{"type":"end_text","stop_s":1.2,"stream_id":0}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    transcriber = GradiumTranscriber(make_settings(), client=client)

    try:
        transcript = await transcriber.transcribe(
            b"fake-audio-bytes",
            filename="sample.pcm",
            content_type="audio/pcm",
        )
    finally:
        await transcriber.aclose()

    assert transcript == "hello apple pie"
    body = seen_request["body"]
    assert seen_request["method"] == "POST"
    assert seen_request["path"] == "/post/speech/asr"
    assert seen_request["params"] == {
        "json_config": '{"language": "en"}',
        "model_name": "default",
    }
    assert seen_request["api_key"] == "super-secret-key"
    assert seen_request["content_type"] == "audio/pcm"
    assert isinstance(body, bytes)
    assert body == b"fake-audio-bytes"


@pytest.mark.asyncio
async def test_gradium_transcriber_normalizes_wav_and_keeps_the_configured_path() -> None:
    seen_request: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_request["url"] = str(request.url)
        seen_request["path"] = request.url.path
        seen_request["params"] = dict(request.url.params)
        seen_request["content_type"] = request.headers.get("content-type", "")
        seen_request["body"] = request.content
        return httpx.Response(
            200,
            text='{"type":"text","text":"hello"}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    transcriber = GradiumTranscriber(
        make_settings(gradium_transcription_path="/v1/whisper/transcribe"),
        client=client,
    )
    wav_bytes = build_wav_bytes(sample_rate=48_000, sample_count=4_800)

    try:
        transcript = await transcriber.transcribe(
            wav_bytes,
            filename="sample.wav",
            content_type="audio/wav",
        )
    finally:
        await transcriber.aclose()

    body = seen_request["body"]
    assert transcript == "hello"
    assert seen_request["path"] == "/v1/whisper/transcribe"
    assert seen_request["params"] == {
        "json_config": '{"language": "en"}',
        "model_name": "default",
        "input_format": "pcm_16000",
    }
    assert seen_request["content_type"] == "audio/pcm"
    assert isinstance(body, bytes)
    assert len(body) < len(wav_bytes)


@pytest.mark.asyncio
async def test_gradium_transcriber_uses_the_configured_path_verbatim() -> None:
    """A configured path must be honoured as written.

    Pointing the service at a local OpenAI-compatible Whisper endpoint is the
    whole point of the setting, so no path may be rewritten in code.
    """
    seen_request: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_request["path"] = request.url.path
        return httpx.Response(
            200,
            text='{"type":"text","text":"hello"}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    transcriber = GradiumTranscriber(
        make_settings(gradium_transcription_path="/v1/audio/transcriptions"),
        client=client,
    )

    try:
        transcript = await transcriber.transcribe(
            b"fake-audio-bytes",
            filename="sample.pcm",
            content_type="audio/pcm",
        )
    finally:
        await transcriber.aclose()

    assert transcript == "hello"
    assert seen_request["path"] == "/v1/audio/transcriptions"


@pytest.mark.asyncio
async def test_gradium_transcriber_raises_sanitized_error_for_non_2xx() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "temporary outage"})

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    transcriber = GradiumTranscriber(make_settings(), client=client)

    try:
        with pytest.raises(TranscriptionError) as exc_info:
            await transcriber.transcribe(
                build_wav_bytes(sample_rate=16_000, sample_count=1_600),
                filename="sample.wav",
                content_type="audio/wav",
            )
    finally:
        await transcriber.aclose()

    message = str(exc_info.value)
    assert "503" in message
    assert "temporary outage" in message
    assert "super-secret-key" not in message


@pytest.mark.asyncio
async def test_gradium_transcriber_raises_for_missing_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"type":"end_text","stop_s":1.2,"stream_id":0}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    transcriber = GradiumTranscriber(make_settings(), client=client)

    try:
        with pytest.raises(TranscriptionError, match="missing text"):
            await transcriber.transcribe(
                build_wav_bytes(sample_rate=16_000, sample_count=1_600),
                filename="sample.wav",
                content_type="audio/wav",
            )
    finally:
        await transcriber.aclose()


@pytest.mark.asyncio
async def test_gradium_transcriber_raises_for_stream_error_event() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='{"type":"error","message":"bad audio"}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    transcriber = GradiumTranscriber(make_settings(), client=client)

    try:
        with pytest.raises(TranscriptionError, match="bad audio"):
            await transcriber.transcribe(
                build_wav_bytes(sample_rate=16_000, sample_count=1_600),
                filename="sample.wav",
                content_type="audio/wav",
            )
    finally:
        await transcriber.aclose()


@pytest.mark.asyncio
async def test_gradium_transcriber_raises_for_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    transcriber = GradiumTranscriber(make_settings(), client=client)

    try:
        with pytest.raises(TranscriptionError, match="timed out"):
            await transcriber.transcribe(
                build_wav_bytes(sample_rate=16_000, sample_count=1_600),
                filename="sample.wav",
                content_type="audio/wav",
            )
    finally:
        await transcriber.aclose()


@pytest.mark.asyncio
async def test_gradium_transcriber_requires_audio_content_type_or_filename() -> None:
    client = httpx.AsyncClient(base_url="https://gradium.example")
    transcriber = GradiumTranscriber(make_settings(), client=client)

    try:
        with pytest.raises(TranscriptionError, match="content type"):
            await transcriber.transcribe(b"fake-audio-bytes")
    finally:
        await transcriber.aclose()


def build_wav_bytes(*, sample_rate: int, sample_count: int) -> bytes:
    time = np.linspace(0, sample_count / sample_rate, num=sample_count, endpoint=False)
    samples = (0.5 * np.sin(2 * np.pi * 440 * time) * 32767).astype("<i2")

    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_gradium_transcriber_sends_language_in_json_config() -> None:
    seen_request: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_request["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            text='{"type":"text","text":"hello"}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )

    client = httpx.AsyncClient(
        base_url="https://gradium.example",
        transport=httpx.MockTransport(handler),
    )
    settings = make_settings().model_copy(update={"gradium_language": "fr"})
    transcriber = GradiumTranscriber(settings, client=client)

    try:
        await transcriber.transcribe(
            b"fake-audio-bytes",
            filename="sample.pcm",
            content_type="audio/pcm",
        )
    finally:
        await transcriber.aclose()

    params = seen_request["params"]
    assert isinstance(params, dict)
    assert json.loads(params["json_config"]) == {"language": "fr"}


def build_encoded_audio(*, container: str, codec: str, sample_rate: int, seconds: float) -> bytes:
    """A real compressed recording, like a browser (WebM/Opus) or phone (M4A/AAC) makes."""
    av = import_module("av")
    buffer = BytesIO()
    output = av.open(buffer, mode="w", format=container)
    stream = output.add_stream(codec, rate=sample_rate)
    stream.layout = "mono"
    sample_count = int(sample_rate * seconds)
    time = np.arange(sample_count) / sample_rate
    samples = (0.5 * np.sin(2 * np.pi * 440 * time) * 32767).astype(np.int16).reshape(1, -1)
    frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
    frame.sample_rate = sample_rate
    for packet in stream.encode(frame):
        output.mux(packet)
    for packet in stream.encode(None):
        output.mux(packet)
    output.close()
    return buffer.getvalue()


async def _send_and_capture(audio: bytes, *, filename: str, content_type: str) -> dict[str, object]:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["params"] = dict(request.url.params)
        seen["content_type"] = request.headers.get("content-type", "")
        seen["body"] = request.content
        return httpx.Response(200, text='{"type":"text","text":"hello"}\n')

    client = httpx.AsyncClient(
        base_url="https://gradium.example", transport=httpx.MockTransport(handler)
    )
    transcriber = GradiumTranscriber(make_settings(), client=client)
    try:
        assert (
            await transcriber.transcribe(audio, filename=filename, content_type=content_type)
            == "hello"
        )
    finally:
        await transcriber.aclose()
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("container", "codec", "filename", "content_type"),
    [
        ("webm", "libopus", "recording.webm", "audio/webm;codecs=opus"),
        ("ipod", "aac", "recording.m4a", "audio/mp4"),
        ("ogg", "libopus", "recording.ogg", "audio/ogg"),
    ],
)
async def test_gradium_transcriber_decodes_recorded_audio_to_pcm_16000(
    container: str, codec: str, filename: str, content_type: str
) -> None:
    # Gradium accepts only WAV, PCM and Ogg; the app records WebM (browsers) and M4A (phones).
    audio = build_encoded_audio(container=container, codec=codec, sample_rate=48_000, seconds=2.0)

    seen = await _send_and_capture(audio, filename=filename, content_type=content_type)

    assert seen["content_type"] == "audio/pcm"
    assert seen["params"]["input_format"] == "pcm_16000"
    body = seen["body"]
    assert isinstance(body, bytes)
    seconds = len(body) / 2 / 16_000
    assert 1.8 < seconds < 2.2


@pytest.mark.asyncio
async def test_gradium_transcriber_rejects_undecodable_audio() -> None:
    with pytest.raises(TranscriptionError, match="could not decode"):
        await _send_and_capture(
            b"not audio at all", filename="recording.webm", content_type="audio/webm"
        )


def _scripted_transcriber(replies: list[str]) -> tuple[GradiumTranscriber, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, text=replies[len(calls) - 1])

    client = httpx.AsyncClient(
        base_url="https://gradium.example", transport=httpx.MockTransport(handler)
    )
    return GradiumTranscriber(make_settings(), client=client), calls


EMPTY_STREAM = '{"type":"ready","request_id":"r1"}\n{"type":"end_of_stream"}\n'


@pytest.mark.asyncio
async def test_gradium_transcriber_retries_once_when_the_stream_has_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    transcriber, calls = _scripted_transcriber([EMPTY_STREAM, '{"type":"text","text":"hello"}\n'])
    try:
        transcript = await transcriber.transcribe(b"pcm", content_type="audio/pcm")
    finally:
        await transcriber.aclose()

    assert transcript == "hello"
    assert len(calls) == 2
    assert 'gradium_empty_transcript_retry events={"end_of_stream": 1, "ready": 1}' in caplog.text


@pytest.mark.asyncio
async def test_gradium_transcriber_gives_up_after_a_second_empty_stream() -> None:
    transcriber, calls = _scripted_transcriber([EMPTY_STREAM, EMPTY_STREAM])
    try:
        with pytest.raises(TranscriptionError, match='missing text: events=.*"ready": 1'):
            await transcriber.transcribe(b"pcm", content_type="audio/pcm")
    finally:
        await transcriber.aclose()

    assert len(calls) == 2


# ------------------------------------------------------------------ length


def measure(audio: bytes, content_type: str, max_seconds: int = 900) -> int:
    return _transcription.measure_audio_seconds(
        audio, content_type=content_type, max_seconds=max_seconds
    )


def with_false_timestamps(audio: bytes, *, container: str) -> bytes:
    """The same packets, stamped as if they all played within a moment."""
    av = import_module("av")
    buffer = BytesIO()
    with av.open(BytesIO(audio)) as source, av.open(buffer, mode="w", format=container) as output:
        stream = output.add_stream_from_template(source.streams.audio[0])
        for index, packet in enumerate(source.demux(audio=0)):
            if packet.pts is None:
                continue
            packet.pts = packet.dts = index
            packet.stream = stream
            output.mux(packet)
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_joined_ogg_files_are_charged_for_all_the_audio_sent() -> None:
    """Each joined file restarts its timestamps at zero, so timestamps say 2 s."""
    one = build_encoded_audio(container="ogg", codec="libopus", sample_rate=48_000, seconds=2.0)
    joined = one * 5

    charged = measure(joined, "audio/ogg")
    seen = await _send_and_capture(joined, filename="r.ogg", content_type="audio/ogg")

    body = seen["body"]
    assert isinstance(body, bytes)
    assert charged >= len(body) / 32_000
    assert seen["content_type"] == "audio/pcm"


@pytest.mark.asyncio
async def test_false_timestamps_do_not_reduce_the_charge() -> None:
    audio = with_false_timestamps(
        build_encoded_audio(container="webm", codec="libopus", sample_rate=48_000, seconds=6.0),
        container="webm",
    )

    charged = measure(audio, "audio/webm")
    seen = await _send_and_capture(audio, filename="r.webm", content_type="audio/webm")

    body = seen["body"]
    assert isinstance(body, bytes)
    assert charged >= len(body) / 32_000
    assert charged >= 5


def test_a_wav_claiming_a_tiny_sample_rate_is_too_long_not_huge() -> None:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(10)
        output.writeframes(b"\x00\x00" * 100_000)

    with pytest.raises(_transcription.AudioTooLongError):
        measure(buffer.getvalue(), "audio/wav")


@pytest.mark.parametrize(
    ("container", "codec", "content_type"),
    [
        ("webm", "libopus", "audio/webm;codecs=opus"),
        ("ipod", "aac", "audio/mp4"),
        ("ogg", "libopus", "audio/ogg"),
        ("wav", "pcm_s16le", "audio/wav"),
    ],
)
def test_an_upload_is_measured_from_its_decoded_audio(
    container: str, codec: str, content_type: str
) -> None:
    audio = build_encoded_audio(container=container, codec=codec, sample_rate=48_000, seconds=4.5)

    assert measure(audio, content_type) == 5


def test_raw_pcm_is_measured_by_size() -> None:
    seconds = measure(b"\x00" * 64_000, "audio/pcm")

    assert seconds == 2


@pytest.mark.parametrize("content_type", ["audio/webm", "audio/ogg", "audio/wav"])
def test_an_unreadable_upload_is_charged_by_size(content_type: str) -> None:
    seconds = measure(b"junk" * 1_000, content_type)

    assert seconds == 2


@pytest.mark.asyncio
async def test_decoding_stops_at_the_maximum_length() -> None:
    audio = build_encoded_audio(container="webm", codec="libopus", sample_rate=48_000, seconds=3.0)
    settings = make_settings().model_copy(update={"max_audio_seconds": 2})
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200)

    client = httpx.AsyncClient(
        base_url="https://gradium.example", transport=httpx.MockTransport(handler)
    )
    transcriber = GradiumTranscriber(settings, client=client)
    with pytest.raises(TranscriptionError, match="longer than 2 seconds"):
        await transcriber.transcribe(audio, content_type="audio/webm")

    assert calls == []
