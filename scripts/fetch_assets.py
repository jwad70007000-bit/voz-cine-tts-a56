#!/usr/bin/env python3
"""Descarga la voz castellana (Sharvard es_ES) y comprueba que es exactamente la esperada."""
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
       "vits-piper-es_ES-sharvard-medium.tar.bz2")
DEST = Path(__file__).resolve().parent.parent / "app/src/main/assets/castellano"
FILES = {
    "es_ES-sharvard-medium.onnx": ("voz.onnx", "b1281e1c9d9ddd2c4c509d85b97f75ac70d28dfc0fc784c6699af7ec21866417"),
    "es_ES-sharvard-medium.onnx.json": ("voz.json", "7438c9b699c72b0c3388dae1b68d3f364dc66a2150fe554a1c11f03372957b2c"),
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    if all((DEST / n).exists() and sha((DEST / n).read_bytes()) == h for n, h in FILES.values()):
        print("La voz ya estaba descargada.")
        return 0
    with urllib.request.urlopen(URL, timeout=300) as r:
        data = r.read()
    found = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as tar:
        for member in tar:
            target = FILES.get(Path(member.name).name)
            if not target or not member.isfile():
                continue
            content = tar.extractfile(member).read()
            if sha(content) != target[1]:
                print(f"ERROR: {member.name} no coincide con la huella esperada")
                return 1
            (DEST / target[0]).write_bytes(content)
            found += 1
    print(f"{found} archivos listos")
    return 0 if found == len(FILES) else 1


if __name__ == "__main__":
    sys.exit(main())
