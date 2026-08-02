"""Fetch the MediaPipe task bundles this project needs.

    python tools/download_models.py
"""

import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
}


def _progress(done: int, block: int, total: int) -> None:
    if total <= 0:
        return
    pct = min(100, done * block * 100 // total)
    sys.stdout.write(f"\r    {pct:3d}%")
    sys.stdout.flush()


def main() -> int:
    for name, url in MODELS.items():
        dest = os.path.join(ROOT, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"[ok]   {name} ({os.path.getsize(dest) / 1e6:.1f} MB)")
            continue
        print(f"[get]  {name}")
        try:
            urllib.request.urlretrieve(url, dest, _progress)
            print(f"\r[done] {name} ({os.path.getsize(dest) / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001 - report and keep going
            print(f"\r[fail] {name}: {exc}")
            if os.path.exists(dest):
                os.remove(dest)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
