# MASTERPLAN.md — LectureMind AI
> Internal Engineering Blueprint | v1.0

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Folder Structure](#3-folder-structure)
4. [Module Breakdown](#4-module-breakdown)
5. [Tech Stack](#5-tech-stack)
6. [Development Phases](#6-development-phases)

---

# 1. Project Overview

## What It Is

LectureMind AI is a RAG-based learning assistant for YouTube educational content. Users paste a YouTube video or playlist URL, the system extracts and indexes the transcript, and they can ask natural language questions, get summaries, generate quizzes, and create flashcards — all grounded in the actual lecture content.

## Problem It Solves

YouTube has enormous educational content but zero intelligence layer. You can't search inside a lecture, ask a question, or extract structured knowledge. LectureMind bridges that gap.

## Core Features

- Ingest a YouTube video or playlist
- Extract and clean transcripts (with Whisper fallback)
- Chunk, embed, and index into FAISS
- Semantic Q&A with source citations
- Summarization, quiz generation, flashcard generation
- Conversational memory across a session
- Simple Streamlit UI

---

# 2. System Architecture

## Data Flow

```
YouTube URL
    ↓
Transcript Extraction (youtube-transcript-api → Whisper fallback)
    ↓
Transcript Cleaning
    ↓
Chunking (recursive, 512 tokens, 64 overlap)
    ↓
Embedding (BAAI/bge-small-en-v1.5)
    ↓
FAISS Index (stored to disk)
    ↓
User Query → Query Embedding → FAISS Search → Top-K Chunks
    ↓
Prompt Construction (context + history + query)
    ↓
Groq LLM (llama-3.3-70b-versatile) → Streamed Response
    ↓
Streamlit UI
```

## RAG Pipeline

```mermaid
flowchart LR
    Q[User Query] --> QE[Embed Query]
    QE --> FS[FAISS Search Top-20]
    FS --> MMR[MMR Selection Top-6]
    MMR --> PC[Build Prompt]
    PC --> LLM[Groq LLM]
    LLM --> UI[Streamlit UI]
```

## Ingestion Pipeline

```mermaid
flowchart TD
    URL[YouTube URL] --> TR{Transcript Available?}
    TR --> |Yes| YT[youtube-transcript-api]
    TR --> |No| WH[Whisper via yt-dlp]
    YT --> CL[Clean Transcript]
    WH --> CL
    CL --> CH[Chunk Text]
    CH --> EM[Generate Embeddings]
    EM --> IDX[Build FAISS Index]
    IDX --> DISK[Save to Disk]
```

---

# 3. Folder Structure

```
lecturemind-ai/
│
├── app.py                        # Streamlit entry point
├── .env                          # API keys (gitignored)
├── .env.example
├── requirements.txt
├── README.md
│
├── config/
│   ├── settings.py               # All config (model names, chunk size, paths)
│   └── prompts.py                # All prompt templates as constants
│
├── ingestion/
│   ├── youtube_client.py         # Transcript + metadata extraction
│   ├── whisper_fallback.py       # yt-dlp download + Whisper transcription
│   └── cleaner.py                # Transcript normalization
│
├── processing/
│   ├── chunker.py                # RecursiveCharacterTextSplitter wrapper
│   ├── embedder.py               # SentenceTransformer encode + batch
│   └── indexer.py                # FAISS build, save, load
│
├── retrieval/
│   ├── retriever.py              # Top-K + MMR retrieval
│   └── context_builder.py       # Merge chunks into prompt context
│
├── llm/
│   ├── groq_client.py            # Groq API wrapper with streaming
│   ├── memory.py                 # Simple conversation history list
│   └── pipeline.py               # Orchestrate: retrieve → prompt → LLM
│
├── intelligence/
│   ├── summarizer.py             # Video/playlist summarization
│   ├── quiz.py                   # MCQ quiz generation
│   └── flashcards.py             # Flashcard Q&A generation
│
├── storage/
│   └── indexes/                  # Saved FAISS index files (.index, .pkl)
│
└── utils/
    ├── helpers.py                # URL parsing, ID extraction
    └── cache.py                  # Simple file-based transcript cache
```

---

# 4. Module Breakdown

---

## Module 0 — Config & Setup

**Purpose:** Central config, prompt storage, shared utilities.

**Files:**
- `config/settings.py` — single `Settings` dataclass loaded from `.env`
- `config/prompts.py` — all prompt templates as plain string constants
- `utils/helpers.py` — `extract_video_id(url)`, `extract_playlist_id(url)`

**Key config values:**
```python
GROQ_API_KEY = ...
GROQ_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
RETRIEVAL_TOP_K = 20
MMR_TOP_K = 6
INDEX_STORAGE_PATH = "./storage/indexes"
```

---

## Module 1 — Ingestion

**Purpose:** Get a clean, timestamped transcript from any YouTube video.

**Files:**

`ingestion/youtube_client.py`
- Extract transcript using `youtube-transcript-api`
- Extract metadata: title, channel, duration, chapters
- Return: `list[{"text": str, "start": float, "duration": float}]`

`ingestion/whisper_fallback.py`
- If transcript unavailable: download audio with `yt-dlp`
- Transcribe with `faster-whisper`
- Return same format as above

`ingestion/cleaner.py`
- Merge short fragments (< 2 seconds) into full sentences
- Remove filler words ("um", "uh")
- Normalize whitespace and unicode
- Output: single clean transcript string with timestamps preserved

`utils/cache.py`
- Before extraction: check `./storage/transcripts/{video_id}.json`
- After extraction: save to disk
- Avoids re-downloading the same video

---

## Module 2 — Processing (Chunking → Embedding → Indexing)

**Purpose:** Turn a clean transcript into a searchable FAISS index.

**Files:**

`processing/chunker.py`
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_transcript(text: str, metadata: dict) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512, chunk_overlap=64,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_text(text)
    return [{"text": c, "video_id": metadata["video_id"],
             "title": metadata["title"]} for c in chunks]
```

`processing/embedder.py`
- Load `BAAI/bge-small-en-v1.5` once at startup
- `encode_chunks(chunks)` → numpy array of shape `(n, 384)`
- `encode_query(query)` → adds instruction prefix for BGE asymmetric search

`processing/indexer.py`
- `build_index(embeddings, chunks)` → FAISS `IndexFlatIP` + metadata list
- `save_index(index_id)` → writes `.index` and `.pkl` to `storage/indexes/`
- `load_index(index_id)` → loads both files, returns `(faiss.Index, metadata_list)`

---

## Module 3 — Retrieval

**Purpose:** Given a query, return the most relevant chunks.

**Files:**

`retrieval/retriever.py`
```python
def retrieve(query: str, index, metadata, top_k=20, mmr_k=6) -> list[dict]:
    query_emb = embedder.encode_query(query)
    scores, ids = index.search(query_emb, top_k)
    candidates = [{"text": metadata[i]["text"], "score": s, ...}
                  for s, i in zip(scores[0], ids[0]) if i != -1]
    return mmr_select(query_emb, candidates, k=mmr_k)
```

`retrieval/context_builder.py`
- Concatenate selected chunks into a single context string
- Prefix each with `[Source N — {title}]`
- Returns context string ready for prompt injection

**MMR Logic (in retriever.py):**
- Start with highest-scoring chunk
- Each next chunk must maximize: `λ × relevance − (1−λ) × max_similarity_to_selected`
- Default `λ = 0.7`
- Prevents 6 nearly-identical chunks from dominating context

---

## Module 4 — LLM

**Purpose:** Generate a grounded, streamed response using Groq.

**Files:**

`llm/groq_client.py`
- Wraps the Groq Python SDK
- `generate(messages, stream=True)` → yields tokens
- Retry logic (3 attempts, exponential backoff on rate limit)

`llm/memory.py`
- `ConversationMemory` — stores `list[{"role": ..., "content": ...}]`
- Prune oldest turns when history exceeds token budget (~2000 tokens)

`llm/pipeline.py`
- Full Q&A flow:
  1. Retrieve chunks
  2. Build context string
  3. Load conversation history
  4. Assemble messages list
  5. Call Groq, stream response
  6. Save turn to memory

**System Prompt (in `config/prompts.py`):**
```
You are LectureMind AI. Answer ONLY from the lecture content below.
Cite sources using [Source N] notation.
If the answer is not in the context, say: "This isn't covered in the available lecture content."
Do NOT use outside knowledge.

Context:
{context}
```

---

## Module 5 — Educational Intelligence

**Purpose:** Generate structured study materials from indexed content.

**Files:**

`intelligence/summarizer.py`
- Retrieve all chunks for a video (or sample top-30 for long videos)
- Send to Groq with summarization prompt
- Return: paragraph-form summary

`intelligence/quiz.py`
- Retrieve relevant chunks for a topic (or use all)
- Prompt Groq to generate N MCQ questions as JSON
- Parse and return structured quiz list

`intelligence/flashcards.py`
- Prompt Groq to generate flashcard pairs (Q + A) as JSON
- Return list of `{"question": ..., "answer": ...}`

All three follow the same pattern: **retrieve → prompt → parse JSON output**.

---

## Module 6 — Streamlit Frontend

**Purpose:** Simple, clean UI for all features.

**Pages (in `app.py` with `st.sidebar` navigation):**

**Ingest Tab**
- Text input for YouTube URL
- Button: "Ingest Video" or "Ingest Playlist"
- Progress indicator: Extracting → Chunking → Indexing
- Shows video title + chunk count on success

**Chat Tab**
- `st.chat_input` for question
- Streams response token by token with `st.write_stream`
- Shows source chunks in an expander below each response
- Conversation history displayed above

**Tools Tab**
- Buttons: Summarize | Generate Quiz | Generate Flashcards
- Summary: rendered as markdown
- Quiz: rendered as interactive radio buttons
- Flashcards: rendered as expandable Q/A cards

**Sidebar**
- Dropdown of all ingested videos
- Select active video/playlist for chat scope

---

# 5. Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | Streamlit | Fast to build, native streaming support |
| LLM | Groq + llama-3.3-70b | 10-20x faster inference than standard GPU APIs |
| Embeddings | BAAI/bge-small-en-v1.5 | Top MTEB performance, 384-dim, runs on CPU |
| Vector DB | FAISS (IndexFlatIP) | In-process, no server needed, fast for our scale |
| Transcript | youtube-transcript-api | Simple, timestamped output |
| Audio/ASR | yt-dlp + faster-whisper | Fallback when transcript unavailable |
| Chunking | LangChain text splitters | Battle-tested, configurable |
| Language | Python 3.11 | Ecosystem, typing, asyncio |
| Config | python-dotenv | Simple `.env` loading |

**No Docker, no Redis, no Celery, no PostgreSQL for MVP.** File-based caching and local FAISS indexes are sufficient for a single-user application. Add infrastructure only when needed.

---

# 6. Development Phases

## Phase 1 — Core Pipeline (Week 1-2)
- [ ] Project setup, `.env`, `requirements.txt`
- [ ] `config/settings.py` and `config/prompts.py`
- [ ] `ingestion/youtube_client.py` — transcript + metadata
- [ ] `ingestion/cleaner.py` — basic cleaning
- [ ] `processing/chunker.py` — recursive chunking
- [ ] `processing/embedder.py` — BGE encode
- [ ] `processing/indexer.py` — FAISS build/save/load
- [ ] `utils/cache.py` — file-based transcript cache

**Checkpoint:** Ingest a video → FAISS index saved to disk.

## Phase 2 — RAG Q&A (Week 2-3)
- [ ] `retrieval/retriever.py` — top-K + MMR
- [ ] `retrieval/context_builder.py`
- [ ] `llm/groq_client.py` — streaming
- [ ] `llm/memory.py`
- [ ] `llm/pipeline.py` — full Q&A flow
- [ ] `ingestion/whisper_fallback.py`

**Checkpoint:** Ask questions about a lecture → streamed, grounded answers.

## Phase 3 — Educational Tools (Week 3)
- [ ] `intelligence/summarizer.py`
- [ ] `intelligence/quiz.py`
- [ ] `intelligence/flashcards.py`

**Checkpoint:** Summarize a video, generate a 5-question quiz, generate flashcards.

## Phase 4 — Streamlit UI (Week 4)
- [ ] `app.py` — full UI with Ingest / Chat / Tools tabs
- [ ] Streaming chat with source citations
- [ ] Video selector in sidebar
- [ ] Playlist ingestion support

**Checkpoint:** Working demo — paste URL, ingest, chat, generate study materials.

---

## What to Add Later (Only If Needed)

- **Playlist-level FAISS index** — combine all video indexes for cross-lecture search
- **Redis caching** — only if embedding regeneration becomes a bottleneck
- **FastAPI backend** — only if moving beyond Streamlit to a custom frontend
- **Docker** — only for deployment
- **PostgreSQL** — only for multi-user production with persistent sessions

---

*MASTERPLAN.md — LectureMind AI | Keep it simple, ship it.*
