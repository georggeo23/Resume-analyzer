import fitz
from docx import Document

def parse_pdf(path):
    text = ""

    doc = fitz.open(path)

    for page in doc:
        text += page.get_text()

    return text


def parse_docx(path):
    doc = Document(path)

    return "\n".join(p.text for p in doc.paragraphs)