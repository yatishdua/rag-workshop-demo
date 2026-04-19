import json
import os
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, TypedDict

import chromadb
import streamlit as st
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pypdf import PdfReader
from rank_bm25 import BM25Okapi


load_dotenv()

APP_DIR = Path(__file__).resolve().parent
PDF_DIR = APP_DIR / "data" / "pdfs"
CHROMA_DIR = APP_DIR / "chroma_db"
INDEX_DIR = APP_DIR / "index"
SPARSE_INDEX_FILE = INDEX_DIR / "chunks.json"

COLLECTION_NAME = "advanced_rag_docs"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K_PER_CHANNEL = 8
FINAL_TOP_K = 5
MAX_CORRECTION_ROUNDS = 1
RRF_K = 60
MEMORY_TURNS = 6


class AdvancedRAGState(TypedDict):
    user_question: str
    history_text: str
    rewritten_query: str
    correction_round: int
    reflection_feedback: str
    dense_results: List[Dict[str, object]]
    sparse_results: List[Dict[str, object]]
    fused_results: List[Dict[str, object]]
    answer: str
    is_grounded: bool
    needs_correction: bool


st.set_page_config(page_title="Advanced RAG", page_icon=":rocket:", layout="wide")
st.title("05 - Advanced RAG")
st.caption(
    "Deterministic LangGraph flow: rewrite -> hybrid retrieval -> RRF -> answer -> reflection -> corrective pass"
)

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY is missing. Add it in your .env file.")
    st.stop()

openai_client = OpenAI(api_key=api_key)
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def chunk_text(text: str) -> List[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: List[str] = []
    step = max(CHUNK_SIZE - CHUNK_OVERLAP, 1)
    for start in range(0, len(cleaned), step):
        chunks.append(cleaned[start : start + CHUNK_SIZE])
    return chunks


def read_pdf_chunks(pdf_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk_index, chunk in enumerate(chunk_text(page_text)):
                chunk_id = f"{pdf_path.stem}_p{page_number}_c{chunk_index}"
                rows.append(
                    {
                        "id": chunk_id,
                        "content": chunk,
                        "source_file": pdf_path.name,
                        "page": page_number,
                    }
                )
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
        ids = [item["id"] for item in batch]
        docs = [str(item["content"]) for item in batch]
        metadatas = [
            {"source_file": item["source_file"], "page": item["page"]} for item in batch
        ]
        embeddings = embed_texts(docs)
        collection.upsert(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    SPARSE_INDEX_FILE.write_text(json.dumps(rows, ensure_ascii=True, indent=2), encoding="utf-8")
    return len(rows)


def load_sparse_docs() -> List[Dict[str, object]]:
    if not SPARSE_INDEX_FILE.exists():
        return []
    return json.loads(SPARSE_INDEX_FILE.read_text(encoding="utf-8"))


def build_history_text(messages: List[Dict[str, str]], turns: int = MEMORY_TURNS) -> str:
    usable = [m for m in messages if m["role"] in {"user", "assistant"}]
    recent = usable[-(turns * 2) :]
    return "\n".join([f"{m['role'].upper()}: {m['content']}" for m in recent])


def call_json_object(messages: List[Dict[str, str]]) -> Dict[str, object]:
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {}


def node_rewrite_query(state: AdvancedRAGState) -> AdvancedRAGState:
    payload = call_json_object(
        [
            {
                "role": "system",
                "content": (
                    "Rewrite the user question into a standalone search query using conversation history. "
                    "Return strict JSON with key: rewritten_query."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Conversation history:\n{state['history_text']}\n\n"
                    f"Question:\n{state['user_question']}\n\n"
                    "If already standalone, keep it similar."
                ),
            },
        ]
    )
    rewritten = str(payload.get("rewritten_query", "")).strip() or state["user_question"]
    state["rewritten_query"] = rewritten
    return state


def node_retrieve_dense(state: AdvancedRAGState) -> AdvancedRAGState:
    query_embedding = embed_texts([state["rewritten_query"]])[0]
    result = collection.query(query_embeddings=[query_embedding], n_results=TOP_K_PER_CHANNEL)

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    ids = result.get("ids", [[]])[0]
    distances = result.get("distances", [[]])[0]

    dense: List[Dict[str, object]] = []
    for idx, (doc, metadata, doc_id, distance) in enumerate(
        zip(documents, metadatas, ids, distances),
        start=1,
    ):
        item = dict(metadata or {})
        item.update(
            {
                "id": doc_id,
                "content": doc,
                "dense_rank": idx,
                "dense_distance": distance,
            }
        )
        dense.append(item)

    state["dense_results"] = dense
    return state


def node_retrieve_sparse(state: AdvancedRAGState) -> AdvancedRAGState:
    docs = load_sparse_docs()
    if not docs:
        state["sparse_results"] = []
        return state

    corpus_tokens = [tokenize(str(item["content"])) for item in docs]
    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(tokenize(state["rewritten_query"]))

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
        :TOP_K_PER_CHANNEL
    ]

    sparse: List[Dict[str, object]] = []
    for rank, doc_index in enumerate(ranked_indices, start=1):
        item = docs[doc_index]
        sparse.append(
            {
                "id": item["id"],
                "content": item["content"],
                "source_file": item["source_file"],
                "page": item["page"],
                "sparse_rank": rank,
                "sparse_score": float(scores[doc_index]),
            }
        )

    state["sparse_results"] = sparse
    return state


def rrf_score(rank: int, k: int = RRF_K) -> float:
    return 1.0 / (k + rank)


def node_fuse_rrf(state: AdvancedRAGState) -> AdvancedRAGState:
    score_map: Dict[str, Dict[str, object]] = {}

    for item in state["dense_results"]:
        doc_id = str(item["id"])
        score_map.setdefault(doc_id, dict(item))
        score_map[doc_id]["rrf"] = score_map[doc_id].get("rrf", 0.0) + rrf_score(
            int(item["dense_rank"])
        )

    for item in state["sparse_results"]:
        doc_id = str(item["id"])
        if doc_id not in score_map:
            score_map[doc_id] = dict(item)
        else:
            score_map[doc_id].update(
                {
                    "source_file": score_map[doc_id].get("source_file", item.get("source_file")),
                    "page": score_map[doc_id].get("page", item.get("page")),
                    "content": score_map[doc_id].get("content", item.get("content")),
                }
            )
        score_map[doc_id]["rrf"] = score_map[doc_id].get("rrf", 0.0) + rrf_score(
            int(item["sparse_rank"])
        )

    fused = sorted(score_map.values(), key=lambda x: float(x.get("rrf", 0.0)), reverse=True)
    state["fused_results"] = fused[:FINAL_TOP_K]
    return state


def build_context_block(results: List[Dict[str, object]]) -> str:
    return "\n\n".join(
        [
            (
                f"[DocID: {item.get('id', 'unknown')}] "
                f"Source: {item.get('source_file', 'unknown')} (page {item.get('page', 'n/a')})\n"
                f"{item.get('content', '')}"
            )
            for item in results
        ]
    )


def node_generate_answer(state: AdvancedRAGState) -> AdvancedRAGState:
    context_block = build_context_block(state["fused_results"])
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using retrieved context first. "
                    "If insufficient evidence exists, explicitly say what is missing."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Conversation history:\n{state['history_text']}\n\n"
                    f"Question:\n{state['user_question']}\n\n"
                    f"Rewritten query:\n{state['rewritten_query']}\n\n"
                    f"Retrieved context:\n{context_block if context_block else 'No context found.'}"
                ),
            },
        ],
    )
    state["answer"] = response.choices[0].message.content or "I could not generate an answer."
    return state


def node_reflect_answer(state: AdvancedRAGState) -> AdvancedRAGState:
    context_block = build_context_block(state["fused_results"])
    payload = call_json_object(
        [
            {
                "role": "system",
                "content": (
                    "You are a strict quality reviewer. "
                    "Return JSON with keys: is_grounded (bool), needs_correction (bool), feedback (string)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{state['user_question']}\n\n"
                    f"Answer:\n{state['answer']}\n\n"
                    f"Context:\n{context_block if context_block else 'No context.'}\n\n"
                    "needs_correction should be true if answer is not grounded or misses key requested detail."
                ),
            },
        ]
    )

    state["is_grounded"] = bool(payload.get("is_grounded", True))
    state["needs_correction"] = bool(payload.get("needs_correction", False))
    state["reflection_feedback"] = str(payload.get("feedback", "")).strip()
    return state


def node_corrective_rewrite(state: AdvancedRAGState) -> AdvancedRAGState:
    payload = call_json_object(
        [
            {
                "role": "system",
                "content": (
                    "Improve the search query using reviewer feedback. "
                    "Return JSON with key: rewritten_query."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original question:\n{state['user_question']}\n\n"
                    f"Previous rewritten query:\n{state['rewritten_query']}\n\n"
                    f"Reviewer feedback:\n{state['reflection_feedback']}"
                ),
            },
        ]
    )
    rewritten = str(payload.get("rewritten_query", "")).strip() or state["rewritten_query"]
    state["rewritten_query"] = rewritten
    state["correction_round"] = state["correction_round"] + 1
    return state


def decide_after_reflection(state: AdvancedRAGState) -> Literal["corrective_rewrite", "end"]:
    if state["needs_correction"] and state["correction_round"] < MAX_CORRECTION_ROUNDS:
        return "corrective_rewrite"
    return "end"


@st.cache_resource
def build_graph():
    graph = StateGraph(AdvancedRAGState)
    graph.add_node("rewrite_query", node_rewrite_query)
    graph.add_node("retrieve_dense", node_retrieve_dense)
    graph.add_node("retrieve_sparse", node_retrieve_sparse)
    graph.add_node("fuse_rrf", node_fuse_rrf)
    graph.add_node("generate_answer", node_generate_answer)
    graph.add_node("reflect_answer", node_reflect_answer)
    graph.add_node("corrective_rewrite", node_corrective_rewrite)

    graph.add_edge(START, "rewrite_query")
    graph.add_edge("rewrite_query", "retrieve_dense")
    graph.add_edge("retrieve_dense", "retrieve_sparse")
    graph.add_edge("retrieve_sparse", "fuse_rrf")
    graph.add_edge("fuse_rrf", "generate_answer")
    graph.add_edge("generate_answer", "reflect_answer")
    graph.add_conditional_edges(
        "reflect_answer",
        decide_after_reflection,
        {"corrective_rewrite": "corrective_rewrite", "end": END},
    )
    graph.add_edge("corrective_rewrite", "retrieve_dense")
    return graph.compile()


def run_advanced_rag(user_question: str, chat_history: List[Dict[str, str]]) -> Dict[str, object]:
    app = build_graph()
    initial_state: AdvancedRAGState = {
        "user_question": user_question,
        "history_text": build_history_text(chat_history),
        "rewritten_query": user_question,
        "correction_round": 0,
        "reflection_feedback": "",
        "dense_results": [],
        "sparse_results": [],
        "fused_results": [],
        "answer": "",
        "is_grounded": True,
        "needs_correction": False,
    }
    return app.invoke(initial_state)


with st.sidebar:
    st.subheader("Advanced Setup")
    st.write("Put policy/docs PDFs in: `05_advanced_rag/data/pdfs/`")
    if st.button("Ingest PDFs (Dense + Sparse Index)", use_container_width=True):
        try:
            count = ingest_pdfs()
            if count == 0:
                st.warning("No PDF found in `05_advanced_rag/data/pdfs/`.")
            else:
                st.success(f"Indexed {count} chunks into Chroma and sparse index.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ingestion failed: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I run advanced deterministic RAG with query rewriting, hybrid retrieval, RRF reranking, "
                "and self-reflection."
            ),
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask your question...")
if question:
    prior_history = st.session_state.messages[:]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Running deterministic LangGraph flow..."):
            result = run_advanced_rag(question, prior_history)
            answer = str(result.get("answer", "I could not generate an answer."))
            st.markdown(answer)

            with st.expander("Pipeline Trace"):
                st.write(f"Rewritten query: `{result.get('rewritten_query', '')}`")
                st.write(f"Correction rounds: `{result.get('correction_round', 0)}`")
                st.write(f"Needs correction: `{result.get('needs_correction', False)}`")
                st.write(f"Grounded: `{result.get('is_grounded', True)}`")
                feedback = str(result.get("reflection_feedback", "")).strip()
                if feedback:
                    st.write(f"Reflection feedback: {feedback}")

            fused = result.get("fused_results", [])
            if fused:
                with st.expander("Top 5 Retrieved Context (After RRF)"):
                    for i, item in enumerate(fused, start=1):
                        st.write(
                            f"{i}. `{item.get('source_file', 'unknown')}` page {item.get('page', 'n/a')} "
                            f"(DocID: {item.get('id', 'n/a')})"
                        )

    st.session_state.messages.append({"role": "assistant", "content": answer})
