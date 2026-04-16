import os
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader


load_dotenv()

APP_DIR = Path(__file__).resolve().parent
PDF_DIR = APP_DIR / "data" / "pdfs"
CHROMA_DIR = APP_DIR / "chroma_db"
COLLECTION_NAME = "workshop_documents"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

st.set_page_config(page_title="Basic RAG", page_icon=":books:", layout="wide")
st.title("02 - Basic RAG")
st.caption("Simple RAG: PDF -> Embeddings -> Chroma -> Retrieval -> Answer")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY is missing. Add it in your .env file.")
    st.stop()

openai_client = OpenAI(api_key=api_key)
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: List[str] = []
    step = max(chunk_size - chunk_overlap, 1)
    for start in range(0, len(cleaned), step):
        chunks.append(cleaned[start : start + chunk_size])
    return chunks


def read_pdf_chunks(pdf_dir: Path) -> List[Tuple[str, str, Dict[str, object]]]:
    rows: List[Tuple[str, str, Dict[str, object]]] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk_index, chunk in enumerate(chunk_text(page_text)):
                chunk_id = f"{pdf_path.stem}_p{page_number}_c{chunk_index}"
                metadata = {"source_file": pdf_path.name, "page": page_number}
                rows.append((chunk_id, chunk, metadata))
    return rows


def embed_texts(texts: List[str]) -> List[List[float]]:
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def ingest_pdfs() -> int:
    rows = read_pdf_chunks(PDF_DIR)
    if not rows:
        return 0

    existing = collection.get(include=[])
    existing_ids = existing.get("ids", [])
    if existing_ids:
        collection.delete(ids=existing_ids)

    batch_size = 64
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        ids = [item[0] for item in batch]
        docs = [item[1] for item in batch]
        metadatas = [item[2] for item in batch]
        embeddings = embed_texts(docs)
        collection.upsert(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
    return len(rows)


def retrieve_context(query: str, top_k: int = TOP_K) -> List[Dict[str, object]]:
    query_embedding = embed_texts([query])[0]
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    scores = result.get("distances", [[]])[0]

    contexts: List[Dict[str, object]] = []
    for doc, metadata, score in zip(documents, metadatas, scores):
        item = dict(metadata or {})
        item["content"] = doc
        item["score"] = score
        contexts.append(item)
    return contexts


def answer_with_context(question: str, contexts: List[Dict[str, object]]) -> str:
    context_block = "\n\n".join(
        [
            f"Source: {c.get('source_file', 'unknown')} (page {c.get('page', 'n/a')})\n{c.get('content', '')}"
            for c in contexts
        ]
    )

    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful RAG assistant. Answer from the retrieved context. "
                    "If the context does not contain the answer, say that clearly."
                ),
            },
            {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context_block}"},
        ],
    )
    return response.choices[0].message.content or "I could not generate an answer."


with st.sidebar:
    st.subheader("Ingestion")
    st.write("Put PDFs in: `02_basic_rag/data/pdfs/`")
    if st.button("Ingest PDFs", use_container_width=True):
        try:
            count = ingest_pdfs()
            if count == 0:
                st.warning("No PDF found in `02_basic_rag/data/pdfs/`.")
            else:
                st.success(f"Indexed {count} chunks into ChromaDB.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ingestion failed: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! Ingest PDFs first, then ask a question.",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask something from your PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving from ChromaDB..."):
            retrieved = retrieve_context(question)
            if not retrieved:
                answer = "I could not find relevant context. Please ingest PDFs first."
            else:
                answer = answer_with_context(question, retrieved)
            st.markdown(answer)
            if retrieved:
                with st.expander("Retrieved context"):
                    for i, row in enumerate(retrieved, start=1):
                        st.write(f"{i}. `{row.get('source_file', 'unknown')}` page {row.get('page', 'n/a')}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
