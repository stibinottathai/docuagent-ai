from pathlib import Path
import pymupdf

pdf_path = Path("documents/sample.pdf")

if not pdf_path.exists():
    print(f"File not found: {pdf_path}")
    print("Please place a PDF at documents/sample.pdf and try again.")
    raise SystemExit(1)

# Open the PDF document
with pymupdf.open(pdf_path) as doc:
    # Loop through each page and print its number and text
    for page_number, page in enumerate(doc, start=1):
        text = page.get_text()
        print(f"--- Page {page_number} ---")
        print(text)
