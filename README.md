<div align="center">

# 🤖 LangGraph ChatBot

**A multi-utility AI assistant that chats with your PDFs, searches the web, reads the news and checks stock prices.**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-LLM%20%2B%20embeddings-412991)

</div>

---

## ✨ Features

- 📄 **Chat with a PDF**: upload a document and ask questions about it. Each chat thread has its own index.
- 🔎 **Web search** through DuckDuckGo.
- 📰 **Recent news** from the past week.
- 📈 **Stock quotes** from Alpha Vantage.
- 💬 **Multiple conversations**, saved in SQLite and reopened from the sidebar.
- ⚡ **Streaming replies** with a live indicator showing which tool is in use.
- 🔭 **Optional tracing** with LangSmith.

## 🧠 How it works

The agent is a small LangGraph loop. The model either answers directly or calls a tool, reads the result, and decides what to do next.

```mermaid
flowchart LR
    S([START]) --> C[chat_node]
    C -->|tool call| T[tools]
    T --> C
    C -->|final answer| E([END])
    T -.-> R[rag_tool]
    T -.-> W[web search]
    T -.-> N[news_search]
    T -.-> P[get_stock_price]
    C <--> DB[(SQLite checkpoints)]
```

### PDF retrieval pipeline

`PDF` → `PyPDFLoader` → 1000-character chunks (200 overlap) → `text-embedding-3-small` → `FAISS` → top 4 matching chunks

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM | OpenAI `gpt-6-luna` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | FAISS (in memory) |
| Chat persistence | SQLite (`SqliteSaver`) |
| Frontend | Streamlit |
| Observability | LangSmith |

## 🚀 Getting started

### Prerequisites

- Python **3.12 or newer**
- An [OpenAI API key](https://platform.openai.com/api-keys)
- An [Alpha Vantage API key](https://www.alphavantage.co/support/#api-key) for stock quotes
- A [LangSmith](https://smith.langchain.com) key (optional)

### Installation

```bash
git clone https://github.com/mukul9116/LangGraph-ChatBot.git
cd LangGraph-ChatBot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Chat model and embeddings |
| `ALPHAVANTAGE_API_KEY` | For stocks | Stock quotes |
| `LANGSMITH_API_KEY` | No | Tracing |
| `LANGSMITH_TRACING` | No | Set to `false` to turn tracing off |
| `LANGSMITH_ENDPOINT` | No | LangSmith region URL; match your account's region |
| `LANGSMITH_PROJECT` | No | Project name for traces |

### Run

```bash
streamlit run app.py
```

Then open <http://localhost:8501>.

## 💡 Try asking

- *"Summarise the key points of the uploaded PDF."*
- *"What's the latest stock price of TSLA?"*
- *"What's in the news about AI this week?"*
- *"Check AAPL's price and any recent news that might affect it."*

## 📁 Project structure

```text
LangGraph-ChatBot/
├── app.py              # Streamlit UI: chat, sidebar, uploads, streaming
├── backend.py          # LangGraph agent, tools, PDF ingestion, persistence
├── requirements.txt    # Dependencies
├── .env.example        # Environment variable template
└── .gitignore
```

A local `chatbot.db` file is created on first run.

## ⚠️ Known limitations

- PDF indexes live in memory. After a restart, chat history remains but PDFs must be uploaded again.
- There is no user authentication, so anyone using the same deployment can see all conversations.
- With tracing on, prompts and responses (including retrieved PDF text) are sent to LangSmith.

## 🗺️ Roadmap ideas

- [ ] Persist FAISS indexes to disk
- [ ] Support multiple PDFs per chat
- [ ] Show page-level source citations
- [ ] Add per-user accounts
- [ ] Add tests and a Dockerfile

---

<div align="center">

Built by [mukul9116](https://github.com/mukul9116). If you find it useful, give it a ⭐

</div>