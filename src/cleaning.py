"""
Shared helpers for cleaning text.

This file holds only the parts of cleaning that are shared for the different raw sources.

Use it from a notebook in notebooks/ like this:

    import sys
    sys.path.append("..")            # let Python find the src/ folder
    from src.cleaning import PROJECT_ROOT
"""

import pandas as pd
import re
import unicodedata
from bs4 import BeautifulSoup, Comment 

from src.scraping import PROJECT_ROOT

interim_dir = PROJECT_ROOT / "data" / "02_interim"
final_dir = PROJECT_ROOT / "data" / "03_processed"

# ---------------------------------------------------------------------------
# html parsing helpers
# ---------------------------------------------------------------------------

def own_text(p):
    """The text of one <p>, without the text of any <p> nested inside it.

    Some pages leave a <p> unclosed, so html.parser puts every later paragraph inside it;
    taking each paragraph's own text keeps every sentence once.
    """
    strings = [s for s in p.find_all(string=True)
               if not isinstance(s, Comment) and s.find_parent("p") is p]
    return " ".join(" ".join(strings).split())

def paragraphs_to_text(element):
    """Return the non-empty <p> paragraphs inside a BeautifulSoup element, separated by blank lines."""
    paragraphs = [own_text(p) for p in element.find_all("p")]
    return "\n\n".join(p for p in paragraphs if p)

def text_outside_paragraphs(element):
    """Text inside the element that is not in any <p>: paragraphs_to_text leaves it out."""
    return [" ".join(s.split()) for s in element.find_all(string=True)
            if not isinstance(s, Comment) and s.strip() and s.find_parent("p") is None]

def extract_kunos(html):
    """Return the story text of one Kúnos chapter page."""
    soup = BeautifulSoup(html, "html.parser")
    story = soup.select_one("div.contents")
    story.find("p").decompose()                       # 1. drop the header paragraph

    for img in story.select('img[src$="init.jpg"]'):  # 3. decorated first letters
        letter = img.get("alt", "")
        holder = img.find_parent("table") or img
        following = holder.next_sibling
        holder.decompose()
        if following is not None:
            following.replace_with(letter + following)

    return paragraphs_to_text(story)

def extract_tibbitts(html):
    """Return (title, story text) of one Tibbitts tale page."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.select_one("h1").get_text(strip=True)
    text = paragraphs_to_text(soup.select_one("#text"))
    return title, text

# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

GUTENBERG_START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE | re.IGNORECASE)
GUTENBERG_END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.MULTILINE | re.IGNORECASE)

CHARACTER_MAP = str.maketrans({
    "\u201c": '"', "\u201d": '"',   # curly double quotes
    "\u2018": "'", "\u2019": "'",   # curly single quotes and apostrophe
    "\u2014": "--", "\u2013": "--", # em and en dash -> Gutenberg's "--"
    "\u00a0": " ",                  # non-breaking space
    "\u2026": "...",                # ellipsis character
})

PAGE_MARKER = re.compile(r"^[ \t]*p\. [0-9ivxlc]+[ \t]*$", re.MULTILINE | re.IGNORECASE)

FOOTNOTE_BLOCK = re.compile(r"\[Footnote[^:\]]*:.*?\]", re.DOTALL | re.IGNORECASE)
FOOTNOTE_MARKER = re.compile(r"\[(\d+|\*)\]")

def strip_gutenberg_boilerplate(text):
    """Return only the book's text, between the Gutenberg START and END lines."""
    start = GUTENBERG_START.search(text)
    end = GUTENBERG_END.search(text)
    if start is None or end is None:
        raise ValueError("Gutenberg START or END marker not found")
    return text[start.end():end.start()].strip()

def normalize_characters(text):
    """Make characters consistent: one form for accents, straight quotes, one dash style, no italic underscores."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(CHARACTER_MAP)
    text = re.sub(r"_((?:[^_\n]|\n(?!\n))+)_", r"\1", text)   # italics may span lines, not paragraphs
    return text

ILLUSTRATION = re.compile(r"\[Illustration[^\]]*\]", re.IGNORECASE)

def remove_illustrations(text):
    """Remove illustration tags like [Illustration] or [Illustration: caption]."""
    return ILLUSTRATION.sub("", text)

def remove_page_markers(text):
    """Remove lines that contain only a printed page number, like 'p. 189' or 'p. xi'."""
    return PAGE_MARKER.sub("", text)

def remove_footnotes(text):
    """Remove Gutenberg footnote blocks ([Footnote 1: ...]) and markers like [1] or [*]."""
    text = FOOTNOTE_BLOCK.sub("", text)
    text = FOOTNOTE_MARKER.sub("", text)
    return text

def normalize_whitespace(text):
    """Tidy spacing: one line-ending style, single spaces, paragraphs on one line, one blank line between paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def clean_text(text, keep_lines=False):
    """
    Apply all cleaning steps, in order.

    With keep_lines=True the line breaks are kept, so titles can still be found
    line by line in a whole book; run normalize_whitespace on each tale afterwards.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = normalize_characters(text)
    text = remove_illustrations(text)
    text = remove_page_markers(text)
    text = remove_footnotes(text)
    if keep_lines:
        return re.sub(r"[ \t]+\n", "\n", text)
    return normalize_whitespace(text)

# ---------------------------------------------------------------------------
# Splitting a book into tales
# ---------------------------------------------------------------------------

def split_by_titles(text, titles):
    """
    Cut a book into tales at the lines where the given titles appear.

    A title matches a line (or a few lines) with the same words, ignoring case,
    punctuation, line breaks and a leading number like "IV.". Each tale runs from
    its title to the next title found. Returns a table (title, text) in book order.
    Raises ValueError if a title is not found.
    """
    found = []
    for title in titles:
        words = re.findall(r"\w+", title)
        pattern = r"^[ \t]*(?:[IVXLC]+\.[ \t]*)?" + r"\W+".join(words) + r"[^\w\n]*$"
        match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
        if match is None:
            raise ValueError(f"Title not found: {title}")
        found.append((match.start(), match.end(), title))

    found.sort()
    rows = []
    for k, (start, end, title) in enumerate(found):
        next_start = found[k + 1][0] if k + 1 < len(found) else len(text)
        rows.append({"title": title, "text": text[end:next_start]})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Creating the csv file with the cleaned text
# ---------------------------------------------------------------------------

COLUMNS = ["tale_id", "title", "text", "source", "tradition", "religion", "include", "exclude_reason"]
REQUIRED = ["title", "text"]
ALLOWED_RELIGIONS = {"christian", "muslim"}

def build_tale_table(df, source, tradition=None, religion=None):
    """
    Turn a table with at least title and text into the standard format: 
    fill in source, tradition, religion, add ids and include flags, and order the columns. 
    Raises ValueError if columns are missing or no religion/tradition is given.
    """
    df = df.copy()

    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["source"] = source

    if religion is not None:
        df["religion"] = religion
    elif "religion" not in df.columns:
        raise ValueError("No religion given, and the table has no religion column")
    df["religion"] = df["religion"].str.strip().str.lower()

    if tradition is not None:
        df["tradition"] = tradition
    elif "tradition" not in df.columns:
        raise ValueError("No tradition given, and the table has no tradition column")
    df["tradition"] = df["tradition"].str.strip().str.lower()
    
    df["tale_id"] = [f"{source}_{n:03d}" for n in range(1, len(df)+1)]

    if "include" not in df.columns:
        df["include"] = True

    if "exclude_reason" not in df.columns:
        df["exclude_reason"] = ""

    extras = []
    for col in df.columns:
        if col not in COLUMNS:
            extras.append(col)
    
    return df[COLUMNS + extras]

def check_tale_table(df):
    """Raise ValueError if the table doesn't follow the standard format."""

    if not df["tale_id"].is_unique:
        dupes = df["tale_id"][df["tale_id"].duplicated()].tolist()
        raise ValueError(f"Duplicate tale_ids: {dupes}")

    empty = df["text"].isna() | (df["text"].str.strip() == "")
    if empty.any():
        raise ValueError(f"Empty text in: {df.loc[empty, 'tale_id'].tolist()}")

    bad = set(df["religion"]) - ALLOWED_RELIGIONS
    if bad:
        raise ValueError(f"Unexpected religion values: {bad}")

def save_tale_table(df, source, folder=interim_dir):
    """Save the table to a csv file, after checking it."""
    check_tale_table(df)
    df.to_csv(folder / f"{source}.csv", index=False)

def load_corpus(folder=interim_dir, include_only=True):
    """
    Read every source table in `folder` and combine them into one corpus.

    Checks the combined table with check_tale_table. By default only tales
    marked include=True are kept; pass include_only=False to get every row
    (for example, to count exclusions for the report).
    """
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise ValueError(f"No CSV files found in {folder}")

    tables = [pd.read_csv(f) for f in files]
    corpus = pd.concat(tables, ignore_index=True)

    check_tale_table(corpus)

    if corpus["include"].dtype != bool:
        raise ValueError("The include column has blank or non-True/False values")

    corpus["exclude_reason"] = corpus["exclude_reason"].fillna("")

    if include_only:
        corpus = corpus[corpus["include"]].reset_index(drop=True)

    return corpus