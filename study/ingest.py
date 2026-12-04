"""Turn an uploaded PDF or text into PAGES, then into small CHUNKS that remember their page.

Why: the old version only sent the first 9,000 characters to the AI, so anything after
~page 4 was invisible. Now every page is chunked, searchable and citable ("p. 12").
"""
import re

from study.config import CHUNK_CHARS, CHUNK_OVERLAP

TEXT_PAGE_CHARS = 3000   # pasted text / .txt has no pages, so we create "sections" of this size


def extract_pdf_pages(path):
    """[(page_number, text), ...] - page numbers start at 1, like the PDF viewer."""
    import pdfplumber
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((i, text))
    return pages


def text_to_pages(text, size=TEXT_PAGE_CHARS):
    """Split plain text into numbered 'sections' at paragraph breaks."""
    paras, pages, cur = re.split(r"\n\s*\n", text.strip()), [], ""
    for p in paras:
        if cur and len(cur) + len(p) > size:
            pages.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        pages.append(cur)
    return [(i, p) for i, p in enumerate(pages, start=1)]


def split_text(text, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    """Cut text into pieces of about `size` chars, ending at a sentence when possible,
    repeating `overlap` chars so a sentence on the boundary is never lost."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            if cut > start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if len(p) > 30]


def chunk_pages(pages):
    """[{'page': 3, 'idx': 0, 'text': '...'}, ...]. Chunks never cross pages, so citations are exact."""
    chunks = []
    for page, text in pages:
        for i, piece in enumerate(split_text(text)):
            chunks.append({"page": page, "idx": i, "text": piece})
    return chunks
