# RAG Workshop Demo - From Basic Chatbot to Advanced RAG Systems

A production-style workshop repository that demonstrates how conversational AI systems evolve in practical stages:

**Basic Chatbot -> Basic RAG -> Memory-Aware RAG -> Agent Tool Calling -> Advanced RAG**

This repository is organized as a step-by-step learning path so each module can be run and understood independently.

## Repository Structure

```text
rag-workshop-demo/
+-- 01_basic_chatbot/
¦   +-- app.py
¦   +-- requirements.txt
+-- 02_basic_rag/
+-- 03_memory_rag/
+-- 04_agent_tool_calling/
+-- 05_advanced_rag/
+-- assets/
¦   +-- diagrams/
¦   +-- sample_data/
+-- .env.example
+-- README.md
```

## Folder Overview

- `01_basic_chatbot/`: A pure LLM chatbot implemented with Streamlit and OpenAI Chat Completions.
- `02_basic_rag/`: Retrieval-Augmented Generation (RAG) fundamentals (planned in next step).
- `03_memory_rag/`: RAG with memory and conversational context (planned).
- `04_agent_tool_calling/`: Agent workflows with tool usage (planned).
- `05_advanced_rag/`: Advanced retrieval, evaluation, and production patterns (planned).
- `assets/diagrams/`: Architecture and workshop visuals.
- `assets/sample_data/`: Documents and datasets used in retrieval demos.

## Quick Start (Step 1: Basic Chatbot)

1. Clone the repository:

```bash
git clone <your-repo-url>
```

2. Move into the chatbot step:

```bash
cd rag-workshop-demo/01_basic_chatbot
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure your OpenAI API key (recommended via environment variable):

```bash
# from repository root
cp .env.example .env
# then set OPENAI_API_KEY in your shell or environment loader
```

5. Run the app:

```bash
streamlit run app.py
```

## Tech Stack

- Streamlit
- OpenAI API
- ChromaDB (for future steps)
- LangChain (for future steps)
