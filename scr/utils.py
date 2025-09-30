import pdfplumber

def load_pdf_text(path: str) -> str:
    """Extract text from a PDF file. Returns empty string on failure."""
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                p = page.extract_text()
                if p:
                    text += p + "\n"
    except Exception as e:
        print(f"Warning: failed to read {path}: {e}")
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """Split text into chunks with overlap."""
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks
