"""In-image smoke test, run by deploy.yml on the build runner before the image is pushed.

Runs inside the built image with its own interpreter, so it fails when the image
cannot work on the architecture it was built for, before Lambda ever sees it:

    docker run --rm --network none -e PYTHONPATH=/app -v "$PWD/scripts:/smoke:ro" \
      --entrypoint /app/.venv/bin/python "$IMAGE" /smoke/image_smoke.py aarch64

1. The interpreter runs the expected architecture (`platform.machine()`).
2. The Lambda Web Adapter binary is built for that architecture too. It is a
   separate image stage (LWA_ARCH in the Dockerfile), and a mismatched adapter
   only fails at the first Lambda cold start.
3. The app imports, which loads every native extension it uses (ADR-0012).
4. ``pypdf`` is not installed. It belongs to the admin PDF import's optional
   dependency group (ADR-0011): the service never parses an uploaded PDF, and
   the image should not be able to.
5. A browser recording (WebM/Opus) decodes to 16 kHz PCM, which loads the
   FFmpeg libraries PyAV bundles for this architecture.

Prints one JSON line. Needs no network and no AWS credentials.
"""

from __future__ import annotations

import importlib.util
import json
import platform
import sys

ADAPTER = "/opt/extensions/lambda-adapter"
# ELF e_machine values, read from the adapter's header (offset 18, little-endian).
ELF_MACHINE = {"aarch64": 0xB7, "x86_64": 0x3E}


def adapter_machine() -> int:
    with open(ADAPTER, "rb") as binary:
        header = binary.read(20)
    if header[:4] != b"\x7fELF":
        raise SystemExit(f"{ADAPTER} is not an ELF binary")
    return int.from_bytes(header[18:20], "little")


def main() -> None:
    expected = sys.argv[1] if len(sys.argv) > 1 else "aarch64"
    machine = platform.machine()
    if machine != expected:
        raise SystemExit(f"interpreter runs {machine}, expected {expected}")
    if adapter_machine() != ELF_MACHINE[expected]:
        raise SystemExit(f"{ADAPTER} is not built for {expected}")

    import app.main

    if app.main.app is None:
        raise SystemExit("app.main.app is not defined")

    if importlib.util.find_spec("pypdf") is not None:
        raise SystemExit("pypdf is installed in the image; it belongs to the 'import' group only")

    from app.transcription import _decode_to_pcm_16000

    pcm = _decode_to_pcm_16000(encoded_tone(), max_seconds=900)
    if not 30_000 < len(pcm) < 34_000:
        raise SystemExit(
            f"decoding a 1 s WebM/Opus tone gave {len(pcm)} PCM bytes, expected about 32000"
        )

    print(
        json.dumps(
            {
                "machine": machine,
                "adapter": expected,
                "import": "ok",
                "pypdf": "absent",
                "decode": "ok",
            }
        )
    )


def encoded_tone() -> bytes:
    """One second of a 440 Hz tone as WebM/Opus, the format browsers record."""
    import io

    import av
    import numpy as np

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="webm") as output:
        stream = output.add_stream("libopus", rate=48_000)
        stream.layout = "mono"
        samples = (0.5 * np.sin(2 * np.pi * 440 * np.arange(48_000) / 48_000) * 32767).astype(
            np.int16
        )
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = 48_000
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            output.mux(packet)
    return buffer.getvalue()


if __name__ == "__main__":
    main()
