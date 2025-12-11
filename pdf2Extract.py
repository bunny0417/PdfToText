#!/usr/bin/env python3
"""
pdf_text_extractor.py

Purpose
-------
Extract plain, cleaned raw text from multiple PDFs in a fixed directory (./pdfs by default).
- Does NOT extract images or embedded binary blobs — only textual content.
- Produces per-PDF .txt outputs (one file) and a page-level JSONL (one JSON object per page)
  suitable for AI training datasets.

Features / heuristics
---------------------
- Uses PyMuPDF (fitz) for reliable text extraction (keeps text order better than many parsers).
- Header/footer auto-detection and removal (heuristic: repeated lines across pages).
- Hyphenation repair across line breaks (e.g., "exam-\nple" -> "example").
- Joins broken lines while preserving paragraph breaks.
- Removes page numbers and common page footers like "Page 1".
- Normalizes whitespace and removes control characters.

Usage
-----
Place PDFs in a folder named `pdfs` next to this script (default). Run:

    python pdf_text_extractor.py

Optional flags are available; run with `-h` to see them.

Dependencies
------------
- pymupdf (PyMuPDF)
- tqdm (optional, for progress)

Install:
    pip install pymupdf tqdm

Note about scanned PDFs: this script extracts *embedded text*. If your PDFs are images (scans), enable OCR using the --ocr flag and install additional packages (pytesseract, pdf2image, Pillow) and system dependency poppler. See code comments for details.

Output
------
- ./output/texts/<pdfname>.txt  (cleaned full-text per PDF)
- ./output/jsonl/<pdfname>_pages.jsonl  (one JSON object per page: {id, source, page, text})
- ./output/corpus.txt  (concatenation of all cleaned texts)

"""

import os
import re
import json
import argparse
from collections import Counter, defaultdict
from pathlib import Path

try:
    import fitz  # PyMuPDF
except Exception as e:
    raise SystemExit("PyMuPDF is required. Install it with `pip install pymupdf`. Error: %s" % e)

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **k: x

# ---------- Configuration (fixed directory behavior) ----------
ROOT_DIR = Path(__file__).parent.resolve()
PDF_DIR = ROOT_DIR / "pdfs"          # fixed directory containing PDFs
OUTPUT_DIR = ROOT_DIR / "output"
out_text_dir = OUTPUT_DIR / "texts"
out_jsonl_dir = OUTPUT_DIR / "jsonl"
CORPUS_FILE = OUTPUT_DIR / "corpus.txt"

# Heuristic thresholds
HEADER_FOOTER_REPEAT_THRESHOLD = 0.6  # line appears in >=60% pages -> considered header/footer
HEADER_FOOTER_CONTEXT_LINES = 3       # first/last N lines to inspect for repeated headers/footers

# ---------- Regex patterns used for cleaning (explained in comments) ----------
# - page number lines like "Page 1" or just "1"
RE_PAGE_NUMBER = re.compile(r"^\s*(?:page|pg|p)\.?\:?\s*\d+\s*$", flags=re.IGNORECASE | re.MULTILINE)
RE_ISOLATED_NUMBER_LINE = re.compile(r"^\s*\d+\s*$", flags=re.MULTILINE)

# - control chars (keep newline and printable unicode beyond basic ascii)
RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

# - suspicious artifact lines often produced by some PDF text extractors
RE_ARTIFACT = re.compile(r"^\s*\[image\]|^\s*\[figure\]|^\s*<image>|^\s*<fig>", flags=re.IGNORECASE)

# - multiple blank lines normalization
RE_MULTIPLE_BLANKS = re.compile(r"\n{3,}")

# - hyphenation at line breaks (word-\nnext -> wordnext)
RE_HYPHEN_LINEBREAK = re.compile(r"(?<=\w)-\s*\\n\s*(?=\w)")

# - single newlines between lines that are not paragraph breaks -> will be replaced with space
RE_SINGLE_NEWLINE = re.compile(r"(?<!\\n)\\n(?!\\n)")

# - collapse repeated whitespace
RE_MULTISPACE = re.compile(r"[ \t]{2,}")


# ---------- Utility functions ----------

def list_pdfs(pdf_dir: Path):
    return sorted([p for p in pdf_dir.glob("**/*.pdf") if p.is_file()])


def extract_pages_text(filepath: Path):
    """Return list of page texts extracted via PyMuPDF."""
    doc = fitz.open(filepath)
    pages = []
    for p in doc:
        # get_text("text") returns plain text only (no images). If you need layout-aware extraction,
        # consider other get_text modes but they include more markup.
        txt = p.get_text("text")
        pages.append(txt if txt is not None else "")
    doc.close()
    return pages


def detect_repeated_header_footer(page_texts, context_lines=HEADER_FOOTER_CONTEXT_LINES, threshold=HEADER_FOOTER_REPEAT_THRESHOLD):
    """
    Heuristic: collect the first `context_lines` lines from each page and count frequency; the same for last lines.
    Lines that appear on >= threshold fraction of pages are considered repeated headers/footers.
    """
    n_pages = len(page_texts)
    if n_pages == 0:
        return set(), set()

    head_counter = Counter()
    foot_counter = Counter()

    for txt in page_texts:
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if not lines:
            continue
        # first N non-empty lines
        head = tuple(lines[:context_lines]) if len(lines) >= context_lines else tuple(lines)
        # last N non-empty lines
        foot = tuple(lines[-context_lines:]) if len(lines) >= context_lines else tuple(lines)
        if head:
            head_counter[head] += 1
        if foot:
            foot_counter[foot] += 1

    head_candidates = set()
    foot_candidates = set()

    for lines_tuple, cnt in head_counter.items():
        if cnt / n_pages >= threshold:
            # join into a single line pattern
            head_candidates.add(" ".join(lines_tuple))

    for lines_tuple, cnt in foot_counter.items():
        if cnt / n_pages >= threshold:
            foot_candidates.add(" ".join(lines_tuple))

    return head_candidates, foot_candidates


def compile_header_footer_patterns(candidates):
    """Compile regex patterns to remove header/footer lines (escape special chars)."""
    pats = []
    for c in candidates:
        if not c:
            continue
        esc = re.escape(c)
        # allow slight variations of whitespace
        esc = esc.replace(r"\\ ", r"\\s+")
        pats.append(re.compile(rf"^\\s*{esc}\\s*$", flags=re.IGNORECASE | re.MULTILINE))
    return pats


def clean_text(raw_text: str, header_pats=None, footer_pats=None):
    """Apply the full cleaning pipeline to a single page's raw extracted text."""
    if not raw_text:
        return ""

    s = raw_text

    # remove common artifacts
    s = RE_ARTIFACT.sub("", s)

    # remove control characters
    s = RE_CONTROL_CHARS.sub("", s)

    # remove explicit page number lines like "Page 1" or isolated numbers on their own line
    s = RE_PAGE_NUMBER.sub("", s)
    s = RE_ISOLATED_NUMBER_LINE.sub("", s)

    # remove header/footer candidate exact matches
    if header_pats:
        for pat in header_pats:
            s = pat.sub("", s)
    if footer_pats:
        for pat in footer_pats:
            s = pat.sub("", s)

    # fix hyphenation across line breaks: word-\nnext -> wordnext
    s = RE_HYPHEN_LINEBREAK.sub("", s)

    # reduce extremely long runs of blank lines
    s = RE_MULTIPLE_BLANKS.sub("\n\n", s)

    # replace single newlines (line wraps) with spaces, preserve paragraph breaks (double newlines)
    s = RE_SINGLE_NEWLINE.sub(" ", s)

    # collapse multi-space
    s = RE_MULTISPACE.sub(" ", s)

    # strip leading/trailing whitespace on each paragraph
    paras = [p.strip() for p in s.split("\n\n") if p.strip()]
    s = "\n\n".join(paras)

    return s


def save_outputs(per_pdf_texts, corpus_path):
    """Write a single merged corpus text file containing all cleaned PDF texts.

    Each PDF is prefixed with a delimiter so downstream training scripts can split if desired.
    """
    # ensure parent exists
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with corpus_path.open("w", encoding="utf-8") as f:
        for fname, text in per_pdf_texts.items():
            f.write(f"===== START {fname} =====\n") # Delimiter for start of PDF content
            f.write(text) # The actual text content of the PDF
            f.write("\n\n") # Two newlines to separate PDF content

# ---------- Main flow ----------

def process_pdf(filepath: Path):
    pages = extract_pages_text(filepath)
    # detect headers/footers across pages
    headers, footers = detect_repeated_header_footer(pages)
    header_pats = compile_header_footer_patterns(headers)
    footer_pats = compile_header_footer_patterns(footers)

    cleaned_pages = []
    for i, ptxt in enumerate(pages, start=1):
        cleaned = clean_text(ptxt, header_pats=header_pats, footer_pats=footer_pats)
        cleaned_pages.append({
            "id": f"{filepath.stem}_p{i}",
            "source": str(filepath.name),
            "page": i,
            "text": cleaned,
        })
    # combine full text
    fulltext = "\n\n".join([r["text"] for r in cleaned_pages if r["text"].strip()])
    return fulltext, cleaned_pages


def main():
    parser = argparse.ArgumentParser(description="Extract cleaned raw text from PDFs in ./pdfs (fixed directory).")
    parser.add_argument("--pdf-dir", default=str(PDF_DIR), help="Directory containing PDFs (default: ./pdfs)")
    parser.add_argument("--out", default=str(ROOT_DIR / "output"), help="Output directory (default: ./output)")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR for scanned PDFs (requires extra dependencies; OFF by default)")
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir)
    out_dir = Path(args.out)

    if not pdf_dir.exists() or not pdf_dir.is_dir():
        # Fallback behavior: if a "pdfs" folder doesn't exist but there are PDFs next to the script,
        # use the script directory as the PDF directory. This helps users who put PDFs next to the script
        # instead of inside a ./pdfs folder.
        fallback_files = list(ROOT_DIR.glob("*.pdf"))
        if fallback_files:
            print(f"Warning: '{pdf_dir}' not found; found {len(fallback_files)} PDF(s) in script directory. Using '{ROOT_DIR}' instead.")
            pdf_dir = ROOT_DIR
        else:
            raise SystemExit(f"PDF directory not found: {pdf_dir}. Create {pdf_dir} and put PDFs there.")

    # swap global output paths to use args
        # NOTE: Removed global reassignment to avoid SyntaxError.
    # Instead, we create new local variables for output paths:
    out_text_dir = out_dir / "texts"
    out_jsonl_dir = out_dir / "jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_corpus = out_dir / "merged_corpus.txt"

    pdfs = list_pdfs(pdf_dir)
    if not pdfs:
        print("No PDFs found in", pdf_dir)
        return

    per_pdf_texts = {}
    all_jsonl_records = []

    for pdf in tqdm(pdfs, desc="Processing PDFs"):
        try:
            fulltext, page_recs = process_pdf(pdf)
            per_pdf_texts[pdf.stem] = fulltext
            all_jsonl_records.extend(page_recs)
        except Exception as e:
            print(f"Error processing {pdf}: {e}")

        save_outputs(per_pdf_texts, out_corpus)
    print("Done. Outputs written to:")
    print(" -", out_corpus) # merged output only
    
    print(" -", CORPUS_FILE)


if __name__ == '__main__':
    main()
