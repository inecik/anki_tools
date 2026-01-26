#!/usr/bin/env python3
"""
Create an Anki deck from a German vocab CSV.

Expected columns (semicolon-separated CSV, with a header row):
  #                 – optional running number (metadata)
  Datum             – optional date string (metadata)
  Wortart           – part of speech (one of: adj, adv, conj, phr, prep, pron, n, v)
  Genus             – der/die/das for nouns (m/f/n/pl also accepted)
  Wort
  Englisch
  Plural
  Satz
  Satz (Englisch)
  Notizen

The script:
- Uses edge-tts (Microsoft Edge TTS) for natural German speech.
- Generates TTS audio for Wort and Satz.
- Creates one recognition card per row.
- Validates the CSV first.
- Uses a Modern, Responsive Design with Dark Mode support.
"""

import argparse
import csv
import os
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import asyncio

import edge_tts
import genanki
from tqdm import tqdm


# Known deck names mapped to their fixed model IDs
KNOWN_MODEL_IDS: Dict[str, int] = {
    "Vokabeln A2.1": 1607392399,
}


# ---------- Configuration ----------

ARTICLE_MAP: Dict[str, str] = {
    # Letters
    "m": "der",
    "f": "die",
    "n": "das",
    "pl": "die",
    # Full articles
    "der": "der",
    "die": "die",
    "das": "das",
}

# A natural-sounding German neural voice from Microsoft
TTS_VOICE = "de-DE-KatjaNeural"

EXPECTED_COLUMNS: List[str] = [
    "#",
    "Datum",
    "Wortart",
    "Genus",
    "Wort",
    "Englisch",
    "Plural",
    "Satz",
    "Satz (Englisch)",
    "Notizen",
]

PLACEHOLDER_VALUES = {"-", "–", "—"}

# Allowed part-of-speech codes
POS_CODE_TO_BASE: Dict[str, str] = {
    "adj": "adjective",
    "adv": "adverb",
    "conj": "conjunction",
    "phr": "phrase",
    "prep": "preposition",
    "pron": "pronoun",
    "n": "noun",
    "v": "verb",
}

# Display names in German
BASE_TO_DISPLAY: Dict[str, str] = {
    "adjective": "Adjektiv",
    "adverb": "Adverb",
    "conjunction": "Konjunktion",
    "noun": "Nomen",
    "phrase": "Phrase",
    "preposition": "Präposition",
    "pronoun": "Pronomen",
    "verb": "Verb",
}

ALLOWED_POS_CODES: Tuple[str, ...] = tuple(sorted(POS_CODE_TO_BASE.keys()))
ALLOWED_POS_CODES_DISPLAY = ", ".join(ALLOWED_POS_CODES)


# ---------- Utility functions ----------

def resolve_model_id(deck_name: str) -> int:
    """
    Determine a stable model ID from the deck name.
    Known deck names keep their fixed IDs to avoid model duplication inside Anki.
    For any other deck name, derive a positive 31-bit ID from a CRC32 hash.
    """
    name = (deck_name or "").strip()
    if name in KNOWN_MODEL_IDS:
        return KNOWN_MODEL_IDS[name]
    else:
        raise ValueError("This is not known model ID. Change the code.")


def normalize_cell(value: Optional[str]) -> str:
    return (value or "").strip()


def clean_placeholder(value: Optional[str]) -> str:
    text = normalize_cell(value)
    return "" if text in PLACEHOLDER_VALUES else text


def slugify(text: Optional[str]) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^0-9A-Za-z]+", "_", text)
    text = text.strip("_")
    return text or "item"


def normalize_pos(code: str) -> str:
    if not code:
        return ""
    c = code.strip().lower()
    c_norm = re.sub(r"[^a-z]", "", c)
    return POS_CODE_TO_BASE.get(c_norm, "")


def classify_pos(code: str, row_index: int, nummer: str, wort: str) -> Tuple[str, str]:
    base = normalize_pos(code)
    if not base:
        meta_parts: List[str] = []
        if nummer:
            meta_parts.append(f"Nummer: {nummer}")
        meta_parts.append(f"Zeile: {row_index}")
        meta = " | ".join(meta_parts)
        raise ValueError(
            f"Unbekannte Wortart '{code}' für Wort '{wort}'. "
            f"Erlaubt sind nur: {ALLOWED_POS_CODES_DISPLAY}. "
            f"[{meta}]"
        )
    display_label = BASE_TO_DISPLAY[base]
    return base, display_label


def compute_article(genus: str, pos_base: str, row_index: int, nummer: str, wort: str) -> str:
    genus_clean = (genus or "").strip().lower()
    if pos_base != "noun":
        return ""

    if not genus_clean:
        meta: List[str] = []
        if nummer:
            meta.append(f"Nummer: {nummer}")
        meta.append(f"Zeile: {row_index}")
        meta_str = " | ".join(meta)
        raise ValueError(
            f"Nomen '{wort}' hat keinen Genus. Bitte Genus in der CSV ergänzen. [{meta_str}]"
        )

    if genus_clean not in ARTICLE_MAP:
        meta: List[str] = []
        if nummer:
            meta.append(f"Nummer: {nummer}")
        meta.append(f"Zeile: {row_index}")
        meta_str = " | ".join(meta)
        raise ValueError(
            f"Nomen '{wort}' hat einen unbekannten Genus '{genus}'. [{meta_str}]"
        )

    return ARTICLE_MAP[genus_clean]


def genus_to_emoji(genus: str) -> str:
    g = (genus or "").strip().lower()
    if g in ("m", "der"):
        return "🔵"
    if g in ("f", "die"):
        return "🔴"
    if g in ("n", "das"):
        return "🟢"
    return ""


def strip_outer_quotes(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("“") and t.endswith("”")):
        return t[1:-1].strip()
    return t


# ---------- Validation ----------

def _format_validation_errors(errors: List[str]) -> str:
    return "CSV-Validierung fehlgeschlagen:\n - " + "\n - ".join(errors)


def _rule_all_fields_filled(rows: List[dict]) -> List[str]:
    errors: List[str] = []
    for idx, row in enumerate(rows, start=1):
        for column in EXPECTED_COLUMNS:
            value = normalize_cell(row.get(column))
            if value == "":
                errors.append(f"Zeile {idx}: Spalte '{column}' ist leer.")
    return errors


def _rule_pos_and_gender(rows: List[dict]) -> List[str]:
    errors: List[str] = []
    for idx, row in enumerate(rows, start=1):
        wort = normalize_cell(row.get("Wort"))
        nummer = clean_placeholder(row.get("#"))
        wortart_raw = normalize_cell(row.get("Wortart"))
        try:
            pos_base, _ = classify_pos(wortart_raw, row_index=idx, nummer=nummer, wort=wort)
        except ValueError as err:
            errors.append(str(err))
            continue

        genus_clean = clean_placeholder(row.get("Genus"))
        try:
            compute_article(genus=genus_clean, pos_base=pos_base, row_index=idx, nummer=nummer, wort=wort)
        except ValueError as err:
            errors.append(str(err))
    return errors


def _rule_no_duplicate_numbers(rows: List[dict]) -> List[str]:
    errors: List[str] = []
    nummer_rows: Dict[str, List[int]] = {}

    for idx, row in enumerate(rows, start=1):
        nummer = clean_placeholder(row.get("#"))
        if nummer:
            nummer_rows.setdefault(nummer, []).append(idx)

    for nummer, idxs in nummer_rows.items():
        if len(idxs) > 1:
            errors.append(f"Doppelte Nummer '{nummer}' in Zeilen {', '.join(map(str, idxs))}.")

    return errors


def find_duplicate_word_warnings(rows: List[dict]) -> List[str]:
    warnings: List[str] = []
    wort_rows: Dict[str, List[int]] = {}
    wort_display: Dict[str, str] = {}

    for idx, row in enumerate(rows, start=1):
        wort = clean_placeholder(row.get("Wort"))
        if wort:
            key = wort.lower()
            wort_rows.setdefault(key, []).append(idx)
            wort_display.setdefault(key, wort)

    for wort_key, idxs in wort_rows.items():
        if len(idxs) > 1:
            wort_for_message = wort_display.get(wort_key, wort_key)
            warnings.append(f"Doppeltes Wort '{wort_for_message}' in Zeilen {', '.join(map(str, idxs))}.")
    return warnings


VALIDATION_RULES = [
    _rule_all_fields_filled,
    _rule_pos_and_gender,
    _rule_no_duplicate_numbers,
]


def validate_rows(rows: List[dict], fieldnames: Optional[List[str]]) -> List[str]:
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in (fieldnames or [])]
    if missing_columns:
        raise ValueError(_format_validation_errors([f"Fehlende Spalten: {', '.join(missing_columns)}"]))

    errors: List[str] = []
    for rule in VALIDATION_RULES:
        errors.extend(rule(rows))

    if errors:
        raise ValueError(_format_validation_errors(errors))
    return find_duplicate_word_warnings(rows)


def load_csv(csv_path: str) -> Tuple[List[dict], List[str]]:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        rows: List[dict] = list(reader)
        fieldnames: List[str] = reader.fieldnames or []
    return rows, fieldnames


# ---------- TTS helpers ----------

async def _edge_tts_generate(text: str, path: str, voice: str = TTS_VOICE) -> None:
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(path)


def tts_to_file(text: str, path: str, voice: str = TTS_VOICE) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    if os.path.exists(path):
        return True
    try:
        asyncio.run(_edge_tts_generate(text, path, voice))
        return True
    except Exception as e:
        print(f"WARNING: Could not generate TTS for '{text}': {e}")
        return False


# ---------- Anki model ----------

def build_model(model_id: int) -> genanki.Model:

    css = """
/* VARIABLES - AUTOMATIC DARK/LIGHT THEME */
:root {
  --bg-canvas: #f4f6f8;
  --bg-card: #ffffff;
  --text-main: #2d3436;
  --text-muted: #636e72;
  --text-label: #b2bec3;
  --border-color: #dfe6e9;
  --accent-color: #0984e3;
  --highlight-bg: #e1f5fe;
  --shadow: 0 4px 12px rgba(0,0,0,0.08);
}

.card.nightMode {
  --bg-canvas: #2d3436;
  --bg-card: #1e272e;
  --text-main: #dfe6e9;
  --text-muted: #b2bec3;
  --text-label: #636e72;
  --border-color: #4b6584;
  --accent-color: #74b9ff;
  --highlight-bg: #2d3436;
  --shadow: 0 4px 12px rgba(0,0,0,0.3);
}

/* BASE LAYOUT */
.card {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 18px;
  line-height: 1.4;
  background-color: var(--bg-canvas);
  color: var(--text-main);
  text-align: left;
  height: 100%;
  margin: 0;
  padding: 20px;
  display: flex;
  flex-direction: column;
  align-items: center; /* Centers the card horizontally */
}

/* THE MAIN CONTAINER */
.container {
  background-color: var(--bg-card);
  width: 100%;
  max-width: 600px;
  border-radius: 12px;
  padding: 24px 30px;
  box-shadow: var(--shadow);
  box-sizing: border-box;
}

/* TYPOGRAPHY */
h1.word {
  font-size: 2.2rem;
  font-weight: 800;
  margin: 0 0 5px 0;
  color: var(--text-main);
  letter-spacing: -0.02em;
}

.pos-tag {
  display: inline-block;
  font-size: 0.85rem;
  font-weight: 600;
  text-transform: uppercase;
  color: var(--text-muted);
  background: var(--highlight-bg);
  padding: 2px 8px;
  border-radius: 4px;
  margin-bottom: 10px; /* Slightly reduced */
}

.label {
  display: block;
  font-size: 0.75rem;
  text-transform: uppercase;
  font-weight: 700;
  letter-spacing: 0.05em;
  color: var(--text-label);
  margin-bottom: 4px;
  margin-top: 0;
}

/* SECTIONS & SPACING */
.section {
  margin-bottom: 16px; /* Reduced vertical space */
}

.section:last-child {
  margin-bottom: 0;
}

.divider {
  height: 1px;
  background-color: var(--border-color);
  margin: 14px 0; /* Reduced vertical space */
  border: none;
}

/* AUDIO ALIGNMENT FIX */
.audio-row {
  display: flex;
  align-items: center; /* Vertical center */
  gap: 12px; /* Maintains gap between button and text */
}

.audio-btn {
  /* Anki's audio button styling adjustments */
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
}

/* TARGET ANKI PLAY BUTTON TO MAKE IT LARGER */
.audio-btn .replay-button svg,
.audio-btn svg {
  width: 30px;
  height: 30px;
}

/* TEXT STYLES */
.sentence-de {
  font-size: 1.1rem;
  color: var(--text-main);
}

.sentence-en {
  font-size: 1rem;
  color: var(--text-muted);
  font-style: italic;
  margin-top: 4px;
  margin-left: 32px; /* Indent aligned with audio width + gap */
}

.meaning {
  font-size: 1.4rem;
  font-weight: 500;
  color: var(--accent-color);
}

.plural, .grammar, .notes {
  font-size: 0.95rem;
  color: var(--text-muted);
}

.meta-footer {
  margin-top: 20px; /* Reduced vertical space */
  padding-top: 8px;
  border-top: 1px solid var(--border-color);
  font-size: 0.75rem;
  color: var(--text-label);
  text-align: right;
}
"""

    # Front: Clean, centered, focus on word and audio
    qfmt = """
<div class="container">
  
  <div class="section">
    <div class="label">Deutsch</div>
    <div class="audio-row">
      <div class="audio-btn">{{Audio_Wort}}</div>
      <h1 class="word">{{FrontWord}}</h1>
    </div>
    
    <div class="pos-tag">
      {{WortartLang}} 
      {{#Genus}} &middot; {{Genus_Emoji}} {{Genus}}{{/Genus}}
    </div>
  </div>

  {{#Satz}}
  <div class="section" style="margin-top: 20px;">
    <div class="label">Kontext</div>
    <div class="sentence-de">{{Satz}}</div>
  </div>
  {{/Satz}}

</div>
"""

    # Back: Structured, labeled, spaced
    afmt = """
{{FrontSide}}

<div class="container" style="margin-top: 15px; border-top-left-radius: 0; border-top-right-radius: 0; border-top: 1px dashed var(--border-color);">

  <div class="section">
    <div class="label">Bedeutung</div>
    <div class="meaning">{{Englisch}}</div>
    {{#Plural}}
    <div class="plural">Plural: <strong>{{Plural}}</strong></div>
    {{/Plural}}
  </div>

  {{#Satz}}
  <div class="divider"></div>
  <div class="section">
    <div class="label">Beispiel</div>
    
    <div class="audio-row">
      <div class="audio-btn">{{Audio_Satz}}</div>
      <div class="sentence-de">{{Satz}}</div>
    </div>
    
    {{#Satz_Englisch}}
    <div class="sentence-en">{{Satz_Englisch}}</div>
    {{/Satz_Englisch}}
  </div>
  {{/Satz}}

  {{#Notizen}}
  <div class="divider"></div>
  <div class="section">
    <div class="label">Notizen</div>
    <div class="notes">{{Notizen}}</div>
  </div>
  {{/Notizen}}

  <div class="meta-footer">
    {{#Nummer}}#{{Nummer}}{{/Nummer}} 
    {{#Datum}} &middot; {{Datum}}{{/Datum}}
  </div>

</div>
"""

    return genanki.Model(
        model_id,
        "German Vocab (Modern Design)",
        fields=[
            {"name": "FrontWord"},
            {"name": "Wort"},
            {"name": "Wortart"},
            {"name": "WortartLang"},
            {"name": "Genus"},
            {"name": "Genus_Emoji"},
            {"name": "Artikel"},
            {"name": "Englisch"},
            {"name": "Plural"},
            {"name": "Satz"},
            {"name": "Satz_Englisch"},
            {"name": "Notizen"},
            {"name": "Audio_Wort"},
            {"name": "Audio_Satz"},
            {"name": "Nummer"},
            {"name": "Datum"},
        ],
        templates=[
            {
                "name": "Recognition",
                "qfmt": qfmt,
                "afmt": afmt,
            }
        ],
        css=css,
    )


# ---------- Per-row → Note ----------

def build_note_from_row(
    row: dict,
    row_index: int,
    model: genanki.Model,
    media_dir: str,
    wort: Optional[str] = None,
) -> Tuple[Optional[genanki.Note], List[str]]:
    media_files: List[str] = []

    wort = normalize_cell(wort) if wort is not None else normalize_cell(row.get("Wort"))
    if not wort:
        return None, media_files

    nummer_raw = normalize_cell(row.get("#"))
    datum_raw = normalize_cell(row.get("Datum"))
    wortart_raw = normalize_cell(row.get("Wortart"))
    genus_raw = normalize_cell(row.get("Genus"))
    englisch = normalize_cell(row.get("Englisch"))
    plural_raw = normalize_cell(row.get("Plural"))

    satz_raw = normalize_cell(row.get("Satz"))
    satz = strip_outer_quotes(satz_raw)

    satz_en_raw = normalize_cell(row.get("Satz (Englisch)"))
    satz_englisch = strip_outer_quotes(satz_en_raw)

    notizen_raw = normalize_cell(row.get("Notizen"))
    notizen = notizen_raw.replace("\n", "<br>")

    plural = clean_placeholder(plural_raw)
    genus = clean_placeholder(genus_raw)
    nummer = clean_placeholder(nummer_raw)
    datum = clean_placeholder(datum_raw)

    pos_base, wortart_lang = classify_pos(wortart_raw, row_index=row_index, nummer=nummer, wort=wort)
    artikel = compute_article(genus=genus, pos_base=pos_base, row_index=row_index, nummer=nummer, wort=wort)
    genus_emoji = genus_to_emoji(genus)

    if pos_base == "noun":
        front_word = f"{artikel} {wort}".strip()
    else:
        front_word = wort

    # Audio generation
    # Use the ID (nummer) as prefix if available, otherwise fallback to row_index
    prefix = nummer if nummer else str(row_index)
    base_slug = slugify(f"{prefix}_{wort}")

    audio_word_filename = f"{base_slug}_wort.mp3"
    audio_word_path = os.path.join(media_dir, audio_word_filename)
    has_word_audio = tts_to_file(wort, audio_word_path)
    audio_word_field = f"[sound:{audio_word_filename}]" if has_word_audio else ""

    audio_satz_filename = f"{base_slug}_satz.mp3"
    audio_satz_path = os.path.join(media_dir, audio_satz_filename)
    has_satz_audio = tts_to_file(satz, audio_satz_path)
    audio_satz_field = f"[sound:{audio_satz_filename}]" if has_satz_audio else ""

    if has_word_audio:
        media_files.append(audio_word_path)
    if has_satz_audio:
        media_files.append(audio_satz_path)

    note = genanki.Note(
        model=model,
        fields=[
            front_word,
            wort,
            wortart_raw,
            wortart_lang,
            genus,
            genus_emoji,
            artikel,
            englisch,
            plural,
            satz,
            satz_englisch,
            notizen,
            audio_word_field,
            audio_satz_field,
            nummer,
            datum,
        ],
    )
    return note, media_files


# ---------- Deck builder ----------

def create_deck_from_csv(
    csv_path: str,
    deck_name: str,
    deck_id: int,
    output_path: str,
    media_dir: str = "media",
) -> None:
    os.makedirs(media_dir, exist_ok=True)
    rows, fieldnames = load_csv(csv_path)

    try:
        duplicate_word_warnings = validate_rows(rows, fieldnames)
    except ValueError as e:
        raise SystemExit(f"ERROR: {e}")

    if duplicate_word_warnings:
        print("WARNUNG: Doppelte Wörter gefunden:")
        for warning in duplicate_word_warnings:
            print(f" - {warning}")
        try:
            proceed = input("Trotz doppelter Wörter fortfahren? [y/N]: ").strip().lower()
        except EOFError:
            proceed = ""
        if proceed not in ("y", "yes"):
            raise SystemExit("Abgebrochen wegen doppelter Wörter.")

    model_id = resolve_model_id(deck_name)
    print(f"Using model ID {model_id} for deck '{deck_name}'.")
    model = build_model(model_id)
    deck = genanki.Deck(deck_id, deck_name)
    media_files: List[str] = []

    with tqdm(rows, total=len(rows), unit="word", bar_format="{l_bar}{bar:20}{r_bar}") as progress:
        for idx, row in enumerate(progress, start=1):
            wort_for_progress = normalize_cell(row.get("Wort"))
            progress.set_description(f"Wort: {wort_for_progress or '(leer)'}")

            note, note_media_files = build_note_from_row(
                row=row,
                row_index=idx,
                model=model,
                media_dir=media_dir,
                wort=wort_for_progress,
            )

            if note is None:
                continue

            deck.add_note(note)
            media_files.extend(note_media_files)

    package = genanki.Package(deck)
    package.media_files = sorted(set(media_files))
    package.write_to_file(output_path)
    print(f"Deck written to {output_path}")
    if media_files:
        print(f"Media files in '{media_dir}' were packed into the deck.")


# ---------- CLI ----------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a German vocab Anki deck (.apkg) from a CSV."
    )
    parser.add_argument("csv_path", help="Path to the input CSV.")
    parser.add_argument("-o", "--output", default="german_vocab.apkg", help="Output .apkg file.")
    parser.add_argument("--deck-name", default="German Vocabulary", help="Name of the Anki deck.")
    parser.add_argument("--deck-id", type=int, default=2059400110, help="Numeric deck ID.")
    parser.add_argument("--media-dir", default="media", help="Folder to save TTS audio.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_deck_from_csv(
        csv_path=args.csv_path,
        deck_name=args.deck_name,
        deck_id=args.deck_id,
        output_path=args.output,
        media_dir=args.media_dir,
    )


if __name__ == "__main__":
    main()
