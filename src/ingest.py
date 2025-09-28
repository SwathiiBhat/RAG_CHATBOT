import pdfplumber, re
from pathlib import Path

def extract_text_from_pdf(path: str) -> str:
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            text.append(t)
    return "\n".join(text)

def clean_text(s: str) -> str:
    # remove repeated whitespace, header/footer patterns etc.
    s = re.sub(r'\n{2,}', '\n', s)
    s = re.sub(r'\s{2,}', ' ', s)
    s = s.strip()
    return s

if __name__ == "__main__":
    p = Path("data/hr_policy.pdf")
    raw = extract_text_from_pdf(str(p))
    cleaned = clean_text(raw)
    Path("data/hr_policy.txt").write_text(cleaned, encoding="utf-8")
    print("extracted to data/hr_policy.txt")
