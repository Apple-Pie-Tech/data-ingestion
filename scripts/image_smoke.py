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

    print(json.dumps({"machine": machine, "adapter": expected, "import": "ok", "pypdf": "absent"}))


if __name__ == "__main__":
    main()
