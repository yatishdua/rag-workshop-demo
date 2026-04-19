import json
import os
import sqlite3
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
DB_PATH = APP_DIR / "db" / "employees.db"

COLLECTION_NAME = "agentic_policy_docs"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
MEMORY_TURNS = 4


st.set_page_config(page_title="Agentic RAG", page_icon=":toolbox:", layout="wide")
st.title("04 - Agent Tool Calling")
st.caption("Agentic RAG with tool choice: SQL database and Chroma policy retrieval")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY is missing. Add it to your .env file.")
    st.stop()

openai_client = OpenAI(api_key=api_key)
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def init_employee_db() -> None:
    """Create SQLite DB and seed employee leave data."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS employees (
            employee_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            leaves_taken INTEGER NOT NULL
        )
        """
    )

    seed_rows = [
        (1001, "Aarav Singh", 4),
        (1002, "Isha Sharma", 9),
        (1003, "Rohan Mehta", 2),
        (1004, "Neha Verma", 7),
        (1005, "Karan Gupta", 5),
        (1006, "Priya Nair", 11),
        (1007, "Vikram Rao", 3),
        (1008, "Ananya Das", 6),
    ]

    cursor.executemany(
        """
        INSERT OR REPLACE INTO employees (employee_id, name, leaves_taken)
        VALUES (?, ?, ?)
        """,
        seed_rows,
    )

    connection.commit()
    connection.close()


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


def query_employee_leaves(employee_id: int = None, name: str = None) -> Dict[str, object]:
    """Tool: fetch employee leave record from SQLite."""
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    if employee_id is not None:
        cursor.execute(
            "SELECT employee_id, name, leaves_taken FROM employees WHERE employee_id = ?",
            (employee_id,),
        )
    elif name:
        cursor.execute(
            "SELECT employee_id, name, leaves_taken FROM employees WHERE lower(name) = lower(?)",
            (name,),
        )
    else:
        connection.close()
        return {"error": "Provide either employee_id or name."}

    row = cursor.fetchone()
    connection.close()
    if not row:
        return {"result": "No employee found."}

    return {"employee_id": row[0], "name": row[1], "leaves_taken": row[2]}


def search_policy_docs(query: str, top_k: int = TOP_K) -> Dict[str, object]:
    """Tool: retrieve relevant chunks from Chroma policy store."""
    query_embedding = embed_texts([query])[0]
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    matches = []
    for doc, metadata, distance in zip(documents, metadatas, distances):
        item = dict(metadata or {})
        item["content"] = doc
        item["distance"] = distance
        matches.append(item)
    return {"matches": matches}


TOOL_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "query_employee_leaves",
            "description": "Fetch leave details for an employee by employee_id or exact name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {"type": "integer", "description": "Employee ID"},
                    "name": {"type": "string", "description": "Employee full name"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy_docs",
            "description": "Search leave policy or HR documents from ChromaDB.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "top_k": {"type": "integer", "description": "Number of matches"},
                },
                "required": ["query"],
            },
        },
    },
]


def get_memory() -> ConversationBufferWindowMemory:
    """Create/reuse LangChain short-term memory in session state."""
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


def run_agent(user_question: str) -> str:
    """Tool-calling loop: model decides when and which tools to call."""
    memory_snippet = get_memory_snippet()
    messages = [
        {
            "role": "system",
            "content": (
                "You are an HR assistant. Decide whether to answer directly or call tools. "
                "Use SQL tool for employee leave numbers and RAG tool for policy questions. "
                "If needed, call both tools and combine results. "
                "Keep answers concise and factual."
            ),
        },
        {
            "role": "system",
            "content": (
                "Conversation memory (recent turns):\n"
                f"{memory_snippet if memory_snippet else 'No prior conversation.'}"
            ),
        },
        {"role": "user", "content": user_question},
    ]

    for _ in range(4):
        response = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            tools=TOOL_SPEC,
            tool_choice="auto",
            temperature=0.2,
        )

        message = response.choices[0].message
        tool_calls = message.tool_calls or []

        if not tool_calls:
            return message.content or "I could not generate an answer."

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [tc.model_dump() for tc in tool_calls],
            }
        )

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments or "{}")

            if function_name == "query_employee_leaves":
                result = query_employee_leaves(
                    employee_id=arguments.get("employee_id"),
                    name=arguments.get("name"),
                )
            elif function_name == "search_policy_docs":
                result = search_policy_docs(
                    query=arguments.get("query", ""),
                    top_k=int(arguments.get("top_k", TOP_K)),
                )
            else:
                result = {"error": f"Unknown tool: {function_name}"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=True),
                }
            )

    return "I could not complete tool execution within limits."


init_employee_db()

with st.sidebar:
    st.subheader("Data Setup")
    st.write("Policy PDFs folder: `04_agent_tool_calling/data/pdfs/`")
    if st.button("Ingest Policy PDFs", use_container_width=True):
        try:
            chunks = ingest_pdfs()
            if chunks == 0:
                st.warning("No PDF found in `04_agent_tool_calling/data/pdfs/`.")
            else:
                st.success(f"Ingested {chunks} chunks into ChromaDB.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ingestion failed: {exc}")

    if st.button("Reset Employee DB", use_container_width=True):
        init_employee_db()
        st.success("Employee DB reset with seed data.")

    st.markdown("**Sample employee IDs:** `1001` to `1008`")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I can answer leave questions using SQL and policy questions using RAG. "
                "Try: 'How many leaves has employee 1002 taken?'"
            ),
        }
    ]
    get_memory()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_prompt = st.chat_input("Ask a leave/policy question...")
if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent deciding whether to use tools..."):
            answer = run_agent(user_prompt)
            st.markdown(answer)

    get_memory().save_context({"question": user_prompt}, {"answer": answer})
    st.session_state.messages.append({"role": "assistant", "content": answer})
