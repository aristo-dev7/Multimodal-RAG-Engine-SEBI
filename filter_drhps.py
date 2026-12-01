import fitz  # PyMuPDF
from pathlib import Path

KEYWORDS = (
    "restated consolidated",
    "statement of profit and loss",
    "balance sheet",
    "statement of cash flows",
    "key performance indicators",
    "industry overview",
    "revenue from operations",
    "financial indebtedness",
)

def filter_drhp(src_pdf: str, dst_pdf: str, max_pages: int = 60) -> None:
    doc = fitz.open(src_pdf)
    selected = []

    for idx, page in enumerate(doc):
        text_lower = page.get_text("text").lower()
        has_chart = len(page.get_images()) > 0 or len(page.get_drawings()) > 50
        has_fin_table = any(kw in text_lower for kw in KEYWORDS) and ("₹" in text_lower or "million" in text_lower or "%" in text_lower)

        if has_chart or has_fin_table:
            selected.append(idx)
        if len(selected) >= max_pages:
            break

    out = fitz.open()
    for p in selected:
        out.insert_pdf(doc, from_page=p, to_page=p)
    Path(dst_pdf).parent.mkdir(parents=True, exist_ok=True)
    out.save(dst_pdf)
    print(f"{Path(src_pdf).name}: kept {len(selected)}/{len(doc)} high-signal pages -> {dst_pdf}")

# Run on your three 500-page filings
filter_drhp("data/raw/1791449032035.PDF", "data/raw/filing_1.pdf")
filter_drhp("data/raw/1791886399419.pdf", "data/raw/filing_2.pdf")
filter_drhp("data/raw/1795590337595.pdf", "data/raw/filing_3.pdf")