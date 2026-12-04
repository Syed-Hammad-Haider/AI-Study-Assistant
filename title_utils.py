"""Pick a readable title for an uploaded document when the user leaves the field empty.

The cheap, exact sources (PDF metadata, the first page) are tried before the AI,
so most uploads never spend an API call on a title.
"""
import logging
import os
import re

from pydantic import BaseModel

from study.llm import call_json

log = logging.getLogger(__name__)

MIN_LEN, MAX_LEN = 3, 80
HEADING_LINES = 10
AI_SAMPLE_CHARS = 1500
AI_MAX_WORDS = 8

_PAGE_NUMBER = re.compile(r"^(page\s*)?[-\s]*\d+[-\s]*(of\s*\d+)?$", re.IGNORECASE)
_URL = re.compile(r"(https?://|www\.)\S+|\S+\.(com|org|edu|net|io|pk)\b", re.IGNORECASE)
_MONTHS = r"jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
_DATE = re.compile(
    r"^\s*(\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}"                                # 12/05/2026, 2026-12-05
    rf"|(\d{{1,2}}\s+)?({_MONTHS})[a-z]*\.?\s+\d{{1,2}}(st|nd|rd|th)?,?\s*\d{{2,4}}"  # Dec 5, 2026
    rf"|\d{{1,2}}(st|nd|rd|th)?\s+({_MONTHS})[a-z]*,?\s+\d{{2,4}}"           # 5 December 2026
    rf"|({_MONTHS})[a-z]*\s+\d{{4}})\s*$",                                   # December 2026
    re.IGNORECASE,
)
_PLACEHOLDER_TITLES = {"untitled", "untitled document", "document", "microsoft word", "title", "none"}


class TitleSuggestion(BaseModel):
    title: str


def _fits(text):
    return MIN_LEN <= len(text) <= MAX_LEN and any(ch.isalpha() for ch in text)


def _looks_like_path(text):
    return bool(re.search(r"[\\/]", text)) or bool(re.search(r"\.(pdf|docx?|pptx?|txt|tex)$", text, re.IGNORECASE))


def title_from_metadata(meta_title):
    """PDF writers often leave junk here ("Untitled", "C:\\Users\\...\\notes.docx"), so it's checked strictly."""
    if not isinstance(meta_title, str):
        return None
    title = " ".join(meta_title.split())
    lowered = title.lower()
    if not _fits(title) or _looks_like_path(title):
        return None
    if lowered in _PLACEHOLDER_TITLES or lowered.startswith("untitled") or lowered.startswith("microsoft word -"):
        return None
    return title


def title_from_first_page(text):
    """Lecture notes usually open with the course or chapter name, so the first sensible line is a good guess."""
    lines = [" ".join(line.split()) for line in (text or "").splitlines()]
    lines = [line for line in lines if line][:HEADING_LINES]
    for line in lines:
        if not _fits(line):
            continue
        if _PAGE_NUMBER.match(line) or _URL.search(line) or _DATE.match(line):
            continue
        return line
    return None


def title_from_ai(text, client=None):
    """Last resort before the filename. Any failure (no key, rate limit, bad JSON) just skips this step."""
    sample = (text or "").strip()[:AI_SAMPLE_CHARS]
    if not sample:
        return None
    system = ("You name study documents. Reply with JSON {\"title\": \"...\"}: a short, specific title "
              f"of at most {AI_MAX_WORDS} words, no quotes, no trailing punctuation.")
    try:
        parsed, _ = call_json(system, sample, TitleSuggestion, client=client, max_tokens=300, retries=0)
    except Exception as exc:
        log.info("AI title skipped: %s", exc)
        return None
    if parsed is None:
        return None
    words = parsed.title.strip().strip("\"'").split()[:AI_MAX_WORDS]
    title = " ".join(words).rstrip(".:;,")
    return title if _fits(title) else None


def title_from_filename(filename):
    stem = os.path.splitext(os.path.basename(filename or ""))[0]
    words = re.sub(r"[_\-]+", " ", stem).split()
    title = " ".join(word.capitalize() if word.islower() else word for word in words)
    return title[:MAX_LEN] or "Untitled"


def pick_title(filename, first_page_text, raw_text, meta_title=None, client=None):
    return (title_from_metadata(meta_title)
            or title_from_first_page(first_page_text)
            or title_from_ai(raw_text, client=client)
            or title_from_filename(filename))


def pdf_metadata_title(path):
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return (pdf.metadata or {}).get("Title")
    except Exception as exc:
        log.info("Could not read PDF metadata from %s: %s", path, exc)
        return None
