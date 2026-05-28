"""
LectureMind AI — Streamlit Application

Main entry point for the web UI. Provides three tabs:
  📥 Ingest  — paste YouTube URLs and process videos
  💬 Chat    — ask questions about ingested lectures
  🧠 Tools   — generate summaries, quizzes, and flashcards
"""

import logging
import numpy as np
import streamlit as st

from config.settings import settings
from utils.helpers import extract_video_id, extract_playlist_id, is_playlist_url
from utils.cache import get_cached_transcript, save_transcript
from ingestion.youtube_client import (
    get_transcript,
    get_video_metadata,
    get_playlist_video_ids,
    TranscriptNotAvailableError,
)
from ingestion.whisper_fallback import transcribe_video
from ingestion.cleaner import clean_transcript
from processing.chunker import chunk_transcript
from processing.embedder import encode_chunks
from processing.indexer import (
    build_index,
    save_index,
    load_index,
    list_indexes,
)
from retrieval.retriever import retrieve
from retrieval.context_builder import build_context
from llm.groq_client import groq_client
from llm.memory import ConversationMemory
from llm.pipeline import ask
from intelligence.summarizer import summarize
from intelligence.quiz import generate_quiz
from intelligence.flashcards import generate_flashcards

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Page Config ---
st.set_page_config(
    page_title="LectureMind AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0;
    }

    .sub-header {
        color: #888;
        font-size: 1rem;
        margin-top: -10px;
        margin-bottom: 20px;
    }

    /* Source citation cards */
    .source-card {
        background: #1a1a2e;
        border-left: 3px solid #667eea;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 6px 0;
        font-size: 0.85rem;
        color: #ccc;
    }

    /* Flashcard styling */
    .flashcard {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        transition: transform 0.2s;
    }

    .flashcard:hover {
        transform: translateY(-2px);
    }

    /* Quiz option styling */
    .quiz-correct {
        color: #00d26a;
        font-weight: 600;
    }

    .quiz-wrong {
        color: #f44336;
    }

    /* Stats badge */
    .stat-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        display: inline-block;
    }

    /* Progress indicator */
    .step-indicator {
        display: flex;
        align-items: center;
        gap: 8px;
        margin: 4px 0;
        font-size: 0.9rem;
    }

    /* Tab styling override */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px 8px 0 0;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0e1117 0%, #1a1a2e 100%);
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════
# Session State Initialization
# ═══════════════════════════════════════════════════════════════

def init_session_state():
    """Initialize all session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory()
    if "active_index_id" not in st.session_state:
        st.session_state.active_index_id = None
    if "active_index" not in st.session_state:
        st.session_state.active_index = None
    if "active_metadata" not in st.session_state:
        st.session_state.active_metadata = None
    if "quiz_data" not in st.session_state:
        st.session_state.quiz_data = None
    if "quiz_answers" not in st.session_state:
        st.session_state.quiz_answers = {}
    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False
    if "flashcard_data" not in st.session_state:
        st.session_state.flashcard_data = None


init_session_state()


# ═══════════════════════════════════════════════════════════════
# Helper Functions (defined before tabs that call them)
# ═══════════════════════════════════════════════════════════════

def _ingest_url(url: str):
    """Handle the full ingestion pipeline for a URL."""
    try:
        if is_playlist_url(url):
            _ingest_playlist(url)
        else:
            video_id = extract_video_id(url)
            _ingest_single_video(video_id)
    except ValueError as e:
        st.error(f"Invalid URL: {e}")
    except Exception as e:
        st.error(f"Ingestion failed: {e}")
        logger.exception("Ingestion error")


def _ingest_single_video(video_id: str):
    """Ingest a single YouTube video."""
    progress = st.progress(0, text="Starting ingestion...")

    # Step 1: Get metadata
    progress.progress(10, text="📋 Fetching video metadata...")
    metadata = get_video_metadata(video_id)
    st.info(f"**{metadata['title']}** by {metadata['channel']}")

    # Step 2: Get transcript (with cache check)
    progress.progress(20, text="📝 Extracting transcript...")
    cached = get_cached_transcript(video_id)
    if cached:
        raw_segments = cached["segments"]
        st.caption("✅ Using cached transcript")
    else:
        try:
            raw_segments = get_transcript(video_id)
        except TranscriptNotAvailableError:
            progress.progress(25, text="🎤 No captions found. Running Whisper transcription (this may take a while)...")
            raw_segments = transcribe_video(video_id)

        # Cache the transcript
        save_transcript(video_id, {"metadata": metadata, "segments": raw_segments})

    # Step 3: Clean transcript
    progress.progress(40, text="🧹 Cleaning transcript...")
    clean_text = clean_transcript(raw_segments)

    # Step 4: Chunk
    progress.progress(55, text="✂️ Chunking text...")
    chunks = chunk_transcript(clean_text, metadata)

    # Step 5: Embed
    progress.progress(70, text="🧮 Generating embeddings...")
    embeddings = encode_chunks(chunks)

    # Step 6: Index
    progress.progress(85, text="📦 Building FAISS index...")
    index, chunk_metadata = build_index(embeddings, chunks)

    # Step 7: Save
    progress.progress(95, text="💾 Saving to disk...")
    save_index(video_id, index, chunk_metadata)

    # Load as active
    st.session_state.active_index_id = video_id
    st.session_state.active_index = index
    st.session_state.active_metadata = chunk_metadata
    st.session_state.messages = []
    st.session_state.memory.clear()

    progress.progress(100, text="✅ Done!")
    st.success(
        f"**{metadata['title']}** ingested successfully!\n\n"
        f"📊 {len(chunks)} chunks | 🔢 {embeddings.shape[0]} embeddings"
    )


def _ingest_playlist(url: str):
    """Ingest all videos from a playlist."""
    st.info("📋 Extracting playlist info...")

    playlist_id = extract_playlist_id(url)
    video_ids = get_playlist_video_ids(url)

    if not video_ids:
        st.error("No videos found in this playlist.")
        return

    st.info(f"Found **{len(video_ids)} videos** in playlist. Processing...")

    all_chunks = []
    all_embeddings = []
    playlist_title = f"Playlist {playlist_id}"

    progress = st.progress(0, text="Starting playlist ingestion...")

    for i, vid_id in enumerate(video_ids):
        pct = int((i / len(video_ids)) * 100)
        progress.progress(pct, text=f"Processing video {i + 1}/{len(video_ids)}: {vid_id}")

        try:
            # Get metadata
            metadata = get_video_metadata(vid_id)
            if i == 0:
                playlist_title = f"Playlist: {metadata.get('channel', 'Unknown')}"

            # Get transcript
            cached = get_cached_transcript(vid_id)
            if cached:
                raw_segments = cached["segments"]
            else:
                try:
                    raw_segments = get_transcript(vid_id)
                except TranscriptNotAvailableError:
                    raw_segments = transcribe_video(vid_id)
                save_transcript(vid_id, {"metadata": metadata, "segments": raw_segments})

            # Clean, chunk, embed
            clean_text = clean_transcript(raw_segments)
            chunks = chunk_transcript(clean_text, metadata)
            embeddings = encode_chunks(chunks)

            all_chunks.extend(chunks)
            all_embeddings.append(embeddings)

        except Exception as e:
            st.warning(f"Skipped video {vid_id}: {e}")
            continue

    if not all_chunks:
        st.error("No videos could be processed from this playlist.")
        return

    # Combine all embeddings and build unified index
    combined_embeddings = np.vstack(all_embeddings)
    index, chunk_metadata = build_index(combined_embeddings, all_chunks)
    save_index(playlist_id, index, chunk_metadata)

    # Load as active
    st.session_state.active_index_id = playlist_id
    st.session_state.active_index = index
    st.session_state.active_metadata = chunk_metadata
    st.session_state.messages = []
    st.session_state.memory.clear()

    progress.progress(100, text="✅ Done!")
    st.success(
        f"**{playlist_title}** ingested successfully!\n\n"
        f"🎬 {len(video_ids)} videos | 📊 {len(all_chunks)} total chunks"
    )


def _render_quiz(quiz_data: list[dict]):
    """Render an interactive quiz."""
    for i, q in enumerate(quiz_data):
        st.markdown(f"**Q{i + 1}:** {q['question']}")

        # Radio buttons for options
        selected = st.radio(
            f"Select your answer for Q{i + 1}:",
            options=q["options"],
            key=f"quiz_q_{i}",
            label_visibility="collapsed",
        )

        st.session_state.quiz_answers[i] = q["options"].index(selected) if selected in q["options"] else -1
        st.markdown("---")

    # Submit button
    if st.button("✅ Submit Quiz", type="primary"):
        st.session_state.quiz_submitted = True

    # Show results
    if st.session_state.quiz_submitted:
        correct = 0
        total = len(quiz_data)

        for i, q in enumerate(quiz_data):
            user_answer = st.session_state.quiz_answers.get(i, -1)
            correct_answer = q["answer"]

            if user_answer == correct_answer:
                st.markdown(f'<span class="quiz-correct">✅ Q{i + 1}: Correct!</span>', unsafe_allow_html=True)
                correct += 1
            else:
                st.markdown(
                    f'<span class="quiz-wrong">❌ Q{i + 1}: Wrong. '
                    f'Correct: {q["options"][correct_answer]}</span>',
                    unsafe_allow_html=True,
                )

            st.caption(f"💡 {q['explanation']}")

        st.markdown(f"### Score: {correct}/{total} ({int(correct / total * 100)}%)")


def _render_flashcards(flashcards: list[dict]):
    """Render flashcards as expandable cards."""
    cols = st.columns(2)

    for i, card in enumerate(flashcards):
        with cols[i % 2]:
            with st.expander(f"🗂️ Card {i + 1}: {card['question'][:60]}...", expanded=False):
                st.markdown(f"**Q:** {card['question']}")
                st.divider()
                st.markdown(f"**A:** {card['answer']}")


# ═══════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<p class="main-header">🎓 LectureMind</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Lecture Assistant</p>', unsafe_allow_html=True)
    st.divider()

    # List available indexes
    available_indexes = list_indexes()

    if available_indexes:
        st.markdown("#### 📚 Ingested Videos")

        index_options = {
            f"{idx['title'][:40]}... ({idx['num_vectors']} chunks)"
            if len(idx["title"]) > 40
            else f"{idx['title']} ({idx['num_vectors']} chunks)": idx["index_id"]
            for idx in available_indexes
        }

        selected_label = st.selectbox(
            "Select a video:",
            options=list(index_options.keys()),
            key="video_selector",
        )

        if selected_label:
            selected_id = index_options[selected_label]
            if selected_id != st.session_state.active_index_id:
                # Load the selected index
                try:
                    index, metadata = load_index(selected_id)
                    st.session_state.active_index_id = selected_id
                    st.session_state.active_index = index
                    st.session_state.active_metadata = metadata
                    # Clear chat when switching videos
                    st.session_state.messages = []
                    st.session_state.memory.clear()
                    st.session_state.quiz_data = None
                    st.session_state.flashcard_data = None
                except FileNotFoundError:
                    st.error("Index not found. Please re-ingest the video.")

        # Show active video stats
        if st.session_state.active_index is not None:
            st.markdown("---")
            n_vectors = st.session_state.active_index.ntotal
            n_messages = len(st.session_state.messages)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Chunks", n_vectors)
            with col2:
                st.metric("Messages", n_messages)
    else:
        st.info("No videos ingested yet.\nGo to the **📥 Ingest** tab to get started!")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory.clear()
        st.rerun()


# ═══════════════════════════════════════════════════════════════
# Main Content — Tabs
# ═══════════════════════════════════════════════════════════════

tab_ingest, tab_chat, tab_tools = st.tabs(["📥 Ingest", "💬 Chat", "🧠 Tools"])


# ───────────────────────────────────────────────────────────────
# Tab 1: Ingest
# ───────────────────────────────────────────────────────────────

with tab_ingest:
    st.markdown("### 📥 Ingest a YouTube Video or Playlist")
    st.markdown("Paste a YouTube URL below to extract, process, and index the lecture content.")

    url_input = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=... or playlist URL",
        key="ingest_url",
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        ingest_clicked = st.button("🚀 Ingest", type="primary", use_container_width=True)

    if ingest_clicked and url_input:
        _ingest_url(url_input)
    elif ingest_clicked and not url_input:
        st.warning("Please paste a YouTube URL first.")


# ───────────────────────────────────────────────────────────────
# Tab 2: Chat
# ───────────────────────────────────────────────────────────────

with tab_chat:
    if st.session_state.active_index is None:
        st.markdown("### 💬 Chat with Your Lecture")
        st.info(
            "No video selected. Please **ingest a video** first, "
            "then select it from the sidebar."
        )
    else:
        st.markdown("### 💬 Chat with Your Lecture")

        # Display chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # Show sources for assistant messages
                if msg["role"] == "assistant" and "sources" in msg:
                    with st.expander("📄 View Sources", expanded=False):
                        for i, source in enumerate(msg["sources"], 1):
                            title = source.get("title", "Unknown")
                            text = source.get("text", "")
                            score = source.get("score", 0)
                            st.markdown(
                                f'<div class="source-card">'
                                f"<strong>[Source {i} — {title}]</strong> "
                                f"<em>(relevance: {score:.3f})</em><br/>"
                                f"{text[:300]}{'...' if len(text) > 300 else ''}"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

        # Chat input
        if prompt := st.chat_input("Ask a question about the lecture..."):
            # Display user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate and display assistant response
            with st.chat_message("assistant"):
                response_gen, sources = ask(
                    prompt,
                    st.session_state.active_index,
                    st.session_state.active_metadata,
                    st.session_state.memory,
                )

                # Stream response
                full_response = st.write_stream(response_gen)

                # Save to memory
                st.session_state.memory.add_turn("user", prompt)
                st.session_state.memory.add_turn("assistant", full_response)

                # Show sources
                with st.expander("📄 View Sources", expanded=False):
                    for i, source in enumerate(sources, 1):
                        title = source.get("title", "Unknown")
                        text = source.get("text", "")
                        score = source.get("score", 0)
                        st.markdown(
                            f'<div class="source-card">'
                            f"<strong>[Source {i} — {title}]</strong> "
                            f"<em>(relevance: {score:.3f})</em><br/>"
                            f"{text[:300]}{'...' if len(text) > 300 else ''}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

            # Save message with sources
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                }
            )


# ───────────────────────────────────────────────────────────────
# Tab 3: Tools
# ───────────────────────────────────────────────────────────────

with tab_tools:
    if st.session_state.active_index is None:
        st.markdown("### 🧠 Study Tools")
        st.info(
            "No video selected. Please **ingest a video** first, "
            "then select it from the sidebar."
        )
    else:
        st.markdown("### 🧠 Study Tools")

        tool_cols = st.columns(3)

        with tool_cols[0]:
            summarize_clicked = st.button(
                "📝 Summarize",
                use_container_width=True,
                type="primary",
            )

        with tool_cols[1]:
            quiz_clicked = st.button(
                "❓ Generate Quiz",
                use_container_width=True,
                type="primary",
            )

        with tool_cols[2]:
            flashcard_clicked = st.button(
                "🗂️ Flashcards",
                use_container_width=True,
                type="primary",
            )

        st.divider()

        # --- Summarize ---
        if summarize_clicked:
            st.markdown("#### 📝 Lecture Summary")
            with st.spinner("Generating summary..."):
                summary_gen = summarize(st.session_state.active_metadata)
                st.write_stream(summary_gen)

        # --- Quiz ---
        if quiz_clicked:
            st.session_state.quiz_submitted = False
            st.session_state.quiz_answers = {}
            with st.spinner("Generating quiz..."):
                st.session_state.quiz_data = generate_quiz(
                    st.session_state.active_index,
                    st.session_state.active_metadata,
                    num_questions=5,
                )

        if st.session_state.quiz_data:
            st.markdown("#### ❓ Quiz")
            _render_quiz(st.session_state.quiz_data)

        # --- Flashcards ---
        if flashcard_clicked:
            with st.spinner("Generating flashcards..."):
                st.session_state.flashcard_data = generate_flashcards(
                    st.session_state.active_metadata,
                    num_cards=10,
                )

        if st.session_state.flashcard_data:
            st.markdown("#### 🗂️ Flashcards")
            _render_flashcards(st.session_state.flashcard_data)
