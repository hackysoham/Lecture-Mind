# 🎓 LectureMind AI

> A RAG-based learning assistant for YouTube educational content. Paste a YouTube video or playlist URL, and ask natural language questions, get summaries, generate quizzes, and create flashcards — all grounded in the actual lecture content.

---

## ✨ Features

- **Ingest** any YouTube video or playlist
- **Semantic Q&A** with source citations from lecture content
- **Summarization** of entire videos
- **Quiz generation** — auto-generated MCQs from lecture material
- **Flashcard generation** — Q&A pairs for study review
- **Conversational memory** — follow-up questions within a session
- **Whisper fallback** — auto-transcribes videos without captions

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Groq + Llama 3.3 70B |
| Embeddings | BAAI/bge-small-en-v1.5 (384-dim, CPU) |
| Vector DB | FAISS (IndexFlatIP, local) |
| Transcripts | youtube-transcript-api + faster-whisper fallback |
| Language | Python 3.11 |

---

## 📋 Prerequisites

Before setting up the project, you need two things installed on your system:

### 1. Python 3.11

Download from [python.org](https://www.python.org/downloads/) if not already installed.

Verify:
```bash
python --version
# Should show Python 3.11.x
```

### 2. FFmpeg (required for Whisper fallback)

FFmpeg is needed by `yt-dlp` to extract audio from YouTube videos when captions aren't available.

**Windows:**
1. Download from [gyan.dev/ffmpeg/builds](https://www.gyan.dev/ffmpeg/builds/) → **ffmpeg-release-essentials.zip**
2. Extract the zip to a permanent location, e.g. `C:\ffmpeg\`
3. Add the `bin` folder to your system PATH:
   - Press `Win + S` → search **"Environment Variables"**
   - Click **"Edit the system environment variables"**
   - Click **"Environment Variables..."** button
   - Under **System variables**, select `Path` → click **Edit**
   - Click **New** → paste `C:\ffmpeg\bin`
   - Click **OK** on all dialogs
4. Open a **new** terminal and verify:
   ```bash
   ffmpeg -version
   ```

**macOS:**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update && sudo apt install ffmpeg
```

### 3. Groq API Key (free)

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up / log in
3. Create an API key
4. You'll add this to your `.env` file in the setup step below

---

## 🚀 Setup & Run

### Step 1: Clone the repository

```bash
git clone <your-repo-url>
cd lecturemind-ai
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
.\venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run will also download the embedding model (~130MB) and Whisper model (~150MB) automatically. These are cached locally after the first download.

### Step 4: Configure environment variables

```bash
copy .env.example .env
```

Open `.env` in any text editor and paste your Groq API key:
```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

### Step 5: Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 📖 How to Use

### 1. Ingest a Video
- Go to the **📥 Ingest** tab
- Paste a YouTube video URL (e.g., `https://www.youtube.com/watch?v=dQw4w9WgXcQ`)
- Or paste a playlist URL to ingest all videos in the playlist
- Click **Ingest** and wait for processing to complete

### 2. Chat with the Lecture
- Switch to the **💬 Chat** tab
- Select your ingested video from the sidebar dropdown
- Ask questions like:
  - *"What are the main topics covered?"*
  - *"Explain the concept discussed at the beginning"*
  - *"What examples were given for X?"*
- Responses include `[Source N]` citations — expand them to see the original lecture text

### 3. Generate Study Materials
- Switch to the **🧠 Tools** tab
- **Summarize** — get a paragraph-form summary of the lecture
- **Generate Quiz** — creates 5 MCQ questions with explanations
- **Generate Flashcards** — creates Q&A flashcard pairs for review

---

## 📁 Project Structure

```
lecturemind-ai/
├── app.py                        # Streamlit entry point
├── .env                          # API keys (gitignored)
├── .env.example                  # Template for .env
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── config/
│   ├── settings.py               # All config (model names, chunk size, paths)
│   └── prompts.py                # All prompt templates
│
├── ingestion/
│   ├── youtube_client.py         # Transcript + metadata extraction
│   ├── whisper_fallback.py       # yt-dlp + Whisper transcription
│   └── cleaner.py                # Transcript normalization
│
├── processing/
│   ├── chunker.py                # Text chunking
│   ├── embedder.py               # BGE embedding generation
│   └── indexer.py                # FAISS index build/save/load
│
├── retrieval/
│   ├── retriever.py              # Top-K + MMR retrieval
│   └── context_builder.py        # Prompt context assembly
│
├── llm/
│   ├── groq_client.py            # Groq API wrapper
│   ├── memory.py                 # Conversation history
│   └── pipeline.py               # RAG orchestration
│
├── intelligence/
│   ├── summarizer.py             # Video summarization
│   ├── quiz.py                   # MCQ quiz generation
│   └── flashcards.py             # Flashcard generation
│
├── storage/
│   ├── indexes/                  # FAISS index files
│   └── transcripts/              # Cached transcripts
│
└── utils/
    ├── helpers.py                # URL parsing utilities
    └── cache.py                  # File-based transcript cache
```

---

## ⚠️ Notes

- **First run is slow** — the embedding model (~130MB) and Whisper model (~150MB) download on first use. Subsequent runs are fast.
- **Whisper fallback is CPU-based** — transcribing a 1-hour video takes ~5-10 minutes. This only triggers when a video has no captions.
- **Single-user app** — no authentication, no database. Everything is stored locally in the `storage/` directory.
- **Groq rate limits** — the free tier has rate limits. If you hit them, the app will retry with exponential backoff.

---

## 📜 License

MIT
