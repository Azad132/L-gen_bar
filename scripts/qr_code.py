"""Erzeugt den QR-Code zum GitHub-Repository für Poster und Paper.

Aufruf:
    python scripts/qr_code.py https://github.com/NAME/luegen-bar

Schreibt docs/qr_github.png und docs/qr_github.svg.
Fehlerkorrektur "M": Der Code bleibt lesbar, auch wenn rund 15 % verdeckt oder verschmutzt sind.
"""

import sys
from pathlib import Path

import segno

DOCS = Path(__file__).resolve().parent.parent / "docs"


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].startswith("https://"):
        sys.exit("Aufruf: python scripts/qr_code.py https://github.com/NAME/REPOSITORY")
    url = sys.argv[1]
    code = segno.make(url, error="m")
    DOCS.mkdir(exist_ok=True)
    code.save(str(DOCS / "qr_github.png"), scale=20, border=2, dark="#15171A", light="#ffffff")
    code.save(str(DOCS / "qr_github.svg"), scale=10, border=2, dark="#15171A", light="#ffffff")
    print(f"QR-Code für {url} gespeichert in docs/qr_github.png und docs/qr_github.svg")


if __name__ == "__main__":
    main()
