"""
load_rag.py — Load .docx files from the CURRENT directory only.
"""

import os
import re
from pathlib import Path

from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ✅ Current directory only (non-recursive)
CURRENT_DIR = Path.cwd()
PERSIST_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def extract_docx_text(path: Path) -> str:
    """Extract paragraphs + table text from a .docx file."""
    doc = Document(path)
    parts = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def normalize_dialog(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


def split_dialogs(text: str, chunk_size=600, overlap=80):
    """Speaker-aware splitting; falls back to recursive splitter."""
    speaker_re = re.compile(r"^([A-Z][A-Za-z0-9 _\-]{1,25})\s*[:|\-]\s*", re.MULTILINE)
    turns = speaker_re.split(text)

    if len(turns) > 1:
        it = iter(turns[1:])
        chunks = []
        for speaker, body in zip(it, it):
            turn = f"{speaker.strip()}: {body.strip()}"
            if turn:
                chunks.append(turn)

        grouped, buf = [], ""
        for turn in chunks:
            if len(buf) + len(turn) > chunk_size and buf:
                grouped.append(buf.strip())
                buf = turn
            else:
                buf += "\n" + turn
        if buf:
            grouped.append(buf.strip())
        return grouped

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    return splitter.split_text(text)


def load_documents():
    """Find .docx files in CURRENT directory only (no subfolders)."""
    # ✅ Non-recursive glob: only files directly in cwd
    docx_files = sorted(p for p in CURRENT_DIR.glob("*.docx") if p.is_file())

    # Skip Office temp lock files (~$file.docx)
    docx_files = [p for p in docx_files if not p.name.startswith("~$")]

    if not docx_files:
        raise FileNotFoundError(
            f"No .docx files found in current directory: {CURRENT_DIR}"
        )

    print(f"📂 Scanning: {CURRENT_DIR}")
    all_chunks = []

    for path in docx_files:
        print(f"📄 Reading {path.name} ...")
        raw = extract_docx_text(path)
        clean = normalize_dialog(raw)
        chunks = split_dialogs(clean)
        print(f"   → {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "text": chunk,
                    "metadata": {"source": path.name, "chunk_id": i},
                }
            )
    return all_chunks


def build_vector_store():
    chunks = load_documents()
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    print("🔢 Building embeddings ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    if os.path.exists(PERSIST_DIR):
        print(f"♻️  Appending to existing store at {PERSIST_DIR}")
        vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
        vectordb.add_texts(texts, metadatas=metadatas)
    else:
        vectordb = Chroma.from_texts(
            texts, embeddings,
            metadatas=metadatas,
            persist_directory=PERSIST_DIR,
        )

    vectordb.persist()
    print(f"✅ Saved {len(chunks)} chunks to {PERSIST_DIR}")
    return vectordb


if __name__ == "__main__":
    build_vector_store()
