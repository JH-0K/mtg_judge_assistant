"""Download Scryfall Oracle Cards bulk data and build the slim card index.

Run once (and again whenever you want fresh card data):

    python download_data.py

As of July 2026, Scryfall serves bulk data as gzipped JSONL (one JSON object
per line) via the jsonl_download_uri property — the old download_uri / plain
JSON array format was retired. This script handles the new format and falls
back gracefully if it ever gets the old one.
"""
import gzip
import json
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
BULK_FILE = DATA_DIR / "oracle-cards.jsonl.gz"
CARD_INDEX_FILE = DATA_DIR / "cards_slim.json"

BULK_INDEX_URL = "https://api.scryfall.com/bulk-data"
HEADERS = {"User-Agent": "MTGJudgeAssistant/1.0", "Accept": "application/json"}

KEEP_FIELDS = (
    "name", "mana_cost", "type_line", "oracle_text",
    "power", "toughness", "loyalty", "keywords", "color_identity",
)

SKIP_LAYOUTS = {"token", "double_faced_token", "art_series", "emblem"}


def get_download_uri():
    """Find the oracle_cards bulk entry and return its download URI."""
    print("Fetching Scryfall bulk data index…")
    response = requests.get(BULK_INDEX_URL, headers=HEADERS, timeout=30)
    response.raise_for_status()

    oracle = next(
        entry for entry in response.json()["data"] if entry["type"] == "oracle_cards"
    )

    uri = oracle.get("jsonl_download_uri") or oracle.get("download_uri")
    if not uri:
        raise KeyError(
            "No download URI found in the bulk data entry. "
            f"Available fields: {sorted(oracle.keys())}"
        )
    return uri


def download_bulk_file(uri):
    print(f"Downloading oracle cards bulk file…\n  {uri}")
    with requests.get(uri, headers=HEADERS, stream=True, timeout=600) as download:
        download.raise_for_status()
        with open(BULK_FILE, "wb") as f:
            for chunk in download.raw.stream(1 << 20, decode_content=False):
                f.write(chunk)
    size_mb = BULK_FILE.stat().st_size / 1e6
    print(f"Downloaded {size_mb:.0f} MB.")


def iter_cards(path):
    """Yield card objects from the bulk file.

    Handles: gzipped JSONL (current format), plain JSONL, and the legacy
    plain JSON array — so the script keeps working whichever one arrives.
    """
    try:
        f = gzip.open(path, "rt", encoding="utf-8")
        first = f.readline()
    except (gzip.BadGzipFile, OSError):
        f = open(path, "rt", encoding="utf-8")
        first = f.readline()

    with f:
        if first.lstrip().startswith("["):
            # Legacy format: one big JSON array.
            rest = f.read()
            for card in json.loads(first + rest):
                yield card
        else:
            # JSONL: one card object per line.
            for line in [first] + f.readlines():
                line = line.strip().rstrip(",")
                if line and line not in ("[", "]"):
                    yield json.loads(line)


def build_slim_index():
    print("Building slim index…")
    slim = []
    for card in iter_cards(BULK_FILE):
        if card.get("layout") in SKIP_LAYOUTS:
            continue
        entry = {key: card[key] for key in KEEP_FIELDS if key in card}
        # Merge faces for double-faced/split cards so Oracle text is complete.
        if "card_faces" in card and not entry.get("oracle_text"):
            entry["oracle_text"] = "\n//\n".join(
                face.get("oracle_text", "") for face in card["card_faces"]
            )
        slim.append(entry)

    with open(CARD_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(slim, f)

    print(f"Done: {len(slim)} cards → {CARD_INDEX_FILE}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_bulk_file(get_download_uri())
    build_slim_index()


if __name__ == "__main__":
    main()
