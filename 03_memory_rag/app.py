import os
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
import streamlit as st
from dotenv import load_dotenv
from langchain_classic.memory import ConversationBufferWindowMemory
from openai import OpenAI
from pypdf import PdfReader


load_dotenv()

APP_DIR = Path(__file__).resolve().parent
PDF_DIR = APP_DIR / "data" / "pdfs"
CHROMA_DIR = APP_DIR / "chroma_db"
COLLECTION_NAME = "memory_rag_documents"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
MEMORY_TURNS = 4

st.set_page_config(page_title="Memory RAG", page_icon=":brain:", layout="wide")
st.title("03 - Memory RAG")
st.caption("RAG with conversational memory (chat history + context-aware retrieval)")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY is missing. Add it in your .env file.")
    st.stop()

openai_client = OpenAI(api_key=api_key)
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def chunk_text(text: str) -> List[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: List[str] = []
    step = max(CHUNK_SIZE - CHUNK_OVERLAP, 1)
    for start in range(0, len(cleaned), step):
        chunks.append(cleaned[start : start + CHUNK_SIZE])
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


def get_memory() -> ConversationBufferWindowMemory:
    """Create (or reuse) LangChain short-term memory in session state."""
    if "lc_memory" not in st.session_state:
        st.session_state.lc_memory = ConversationBufferWindowMemory(
            k=MEMORY_TURNS,
            memory_key="chat_history",
            input_key="question",
            output_key="answer",
            return_messages=False,
        )
    return st.session_state.lc_memory


def get_memory_snippet() -> str:
    memory = get_memory()
    memory_vars = memory.load_memory_variables({})
    return memory_vars.get("chat_history", "")


def build_retrieval_query(question: str, memory: str) -> str:
    # Use memory + current question to make retrieval context-aware.
    return f"Conversation:\n{memory}\n\nCurrent question:\n{question}"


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


def answer_with_context(question: str, memory: str, contexts: List[Dict[str, object]]) -> str:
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
                    "You are a helpful memory-aware RAG assistant. "
                    "Use conversation memory to resolve references like 'it', 'that policy', or follow-up questions. "
                    "Answer using retrieved context and be explicit when context is missing."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Conversation memory:\n{memory}\n\n"
                    f"Question:\n{question}\n\n"
                    f"Retrieved context:\n{context_block if context_block else 'No context found.'}"
                ),
            },
        ],
    )
    return response.choices[0].message.content or "I could not generate an answer."


with st.sidebar:
    st.subheader("Memory RAG Controls")
    st.write("Put PDFs in: `03_memory_rag/data/pdfs/`")
    if st.button("Ingest PDFs", use_container_width=True):
        try:
            count = ingest_pdfs()
            if count == 0:
                st.warning("No PDF found in `03_memory_rag/data/pdfs/`.")
            else:
                st.success(f"Indexed {count} chunks into ChromaDB.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ingestion failed: {exc}")

    if st.button("Clear Chat Memory", use_container_width=True):
        st.session_state.messages = [
            {"role": "assistant", "content": "Memory cleared. Ask a fresh question."}
        ]
        st.session_state.lc_memory = ConversationBufferWindowMemory(
            k=MEMORY_TURNS,
            memory_key="chat_history",
            input_key="question",
            output_key="answer",
            return_messages=False,
        )
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I support follow-up questions with memory. Ingest PDFs first.",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask from your PDFs (follow-up questions supported)...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context with memory..."):
            memory = get_memory_snippet()
            retrieval_query = build_retrieval_query(question, memory)
            retrieved = retrieve_context(retrieval_query)
            if not retrieved:
                answer = "I could not find relevant context. Please ingest PDFs first."
            else:
                answer = answer_with_context(question, memory, retrieved)
            st.markdown(answer)
            if retrieved:
                with st.expander("Retrieved context"):
                    for i, row in enumerate(retrieved, start=1):
                        st.write(f"{i}. `{row.get('source_file', 'unknown')}` page {row.get('page', 'n/a')}")

    # Save turn in LangChain short-term memory.
    get_memory().save_context({"question": question}, {"answer": answer})
    st.session_state.messages.append({"role": "assistant", "content": answer})
