"""Check what text can be extracted from a PDF.

Usage:  python test_pdf.py "data/uploaded_pdfs/Rank Card.pdf"
"""

import sys

from utils.pdf_loader import extract_pages
from utils.errors import PDFValidationError

pdf_path = sys.argv[1] if len(sys.argv) > 1 else "data/uploaded_pdfs/sample.pdf"

try:
    pages, total = extract_pages(pdf_path)
except PDFValidationError as error:
    sys.exit(f"Problem with this PDF: {error.user_message}")

print(f"\n{pdf_path}: {total} page(s), {len(pages)} with readable text")
for number, text in pages:
    print(f"\n--- Page {number} ---")
    print(text)
