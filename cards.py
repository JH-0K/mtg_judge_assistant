"""Card lookup backed by Scryfall bulk data (fully offline).

download_data.py fetches Scryfall's Oracle Cards bulk file once and builds a
slim index (data/cards_slim.json). Users reference cards in chat with
[[Card Name]] syntax; fuzzy matching handles small typos.
"""
import difflib
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
CARD_INDEX_FILE = DATA_DIR / "cards_slim.json"

BRACKET_PATTERN = re.compile(r"\[\[([^\[\]]{2,60})\]\]")

_cards_by_name = None


def load_cards():
    """Load the slim card index into memory (once). Returns True on success."""
    global _cards_by_name
    if _cards_by_name is not None:
        return True
    if not CARD_INDEX_FILE.exists():
        return False
    with open(CARD_INDEX_FILE, encoding="utf-8") as f:
        card_list = json.load(f)
    _cards_by_name = {card["name"].lower(): card for card in card_list}
    return True


def cards_ready():
    return load_cards()


def get_card(name):
    """Exact (case-insensitive) lookup, then front-face, then fuzzy match."""
    if not load_cards():
        return None
    key = name.strip().lower()

    if key in _cards_by_name:
        return _cards_by_name[key]

    # Front-face match for double-faced cards ("Name // Other Name")
    for full_name, card in _cards_by_name.items():
        if full_name.split(" // ")[0] == key:
            return card

    close = difflib.get_close_matches(key, _cards_by_name.keys(), n=1, cutoff=0.85)
    if close:
        return _cards_by_name[close[0]]
    return None


def extract_referenced(text):
    """Find [[Card Name]] references in the user's question.

    Returns (found_cards, missing_names).
    """
    found = []
    missing = []
    for name in BRACKET_PATTERN.findall(text):
        card = get_card(name)
        if card:
            found.append(card)
        else:
            missing.append(name)
    return found, missing


def format_card(card):
    """Render a card's rules-relevant data for the prompt."""
    parts = [f"Name: {card['name']}"]
    if card.get("mana_cost"):
        parts.append(f"Mana cost: {card['mana_cost']}")
    parts.append(f"Type: {card.get('type_line', '?')}")
    if card.get("oracle_text"):
        parts.append(f"Oracle text: {card['oracle_text']}")
    if card.get("power") is not None:
        parts.append(f"P/T: {card['power']}/{card['toughness']}")
    if card.get("loyalty") is not None:
        parts.append(f"Loyalty: {card['loyalty']}")
    return "\n".join(parts)
