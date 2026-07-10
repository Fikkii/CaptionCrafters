"""
app.py — CaptionCrafters Streamlit UI

A polished, demo-ready interface for the multi-style video captioning pipeline.
Videos are session-isolated and auto-deleted after 10 minutes.
Run with: streamlit run app.py
"""

import os
import json
import time
import math
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

# ─── Page Config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="CaptionCrafters — Multi-Style Video Captioning",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background: linear-gradient(135deg, #0d0d1a 0%, #0f1629 40%, #0d1a0f 100%);
        min-height: 100vh;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

    /* ── Hero ── */
    .hero-header { text-align: center; padding: 2rem 0 1.2rem; }
    .hero-title {
        font-size: 3.2rem; font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 30%, #f093fb 60%, #f5576c 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
        margin: 0; letter-spacing: -1px; line-height: 1.1;
    }
    .hero-subtitle { color: #8892b0; font-size: 1.05rem; margin: 0.5rem 0 0; }
    .hero-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(245,87,108,0.2));
        border: 1px solid rgba(102,126,234,0.4); border-radius: 20px;
        padding: 4px 14px; font-size: 0.75rem; color: #a78bfa;
        font-weight: 600; letter-spacing: 0.5px; margin-top: 0.75rem; text-transform: uppercase;
    }

    /* ── Caption cards ── */
    .caption-card {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px; padding: 1.2rem 1.4rem; margin: 0.6rem 0;
        position: relative; transition: all 0.3s ease; backdrop-filter: blur(10px);
    }
    .caption-card:hover {
        background: rgba(255,255,255,0.06); border-color: rgba(255,255,255,0.15);
        transform: translateY(-2px); box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .caption-card-header { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.6rem; }
    .caption-emoji { font-size: 1.4rem; line-height: 1; }
    .caption-label { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1.5px; }
    .caption-text { color: #e2e8f0; font-size: 1rem; line-height: 1.6; font-style: italic; margin: 0; }
    .caption-accent { position: absolute; left: 0; top: 0; bottom: 0; width: 4px; border-radius: 16px 0 0 16px; }

    .card-formal .caption-accent { background: linear-gradient(180deg, #4A90D9, #5BA8FF); }
    .card-formal .caption-label { color: #5BA8FF; }
    .card-sarcastic .caption-accent { background: linear-gradient(180deg, #E8704A, #FF8C69); }
    .card-sarcastic .caption-label { color: #FF8C69; }
    .card-humorous-tech .caption-accent { background: linear-gradient(180deg, #50C878, #7CFC00); }
    .card-humorous-tech .caption-label { color: #7CFC00; }
    .card-humorous-non-tech .caption-accent { background: linear-gradient(180deg, #B06FC4, #DA70D6); }
    .card-humorous-non-tech .caption-label { color: #DA70D6; }

    /* ── Base caption box ── */
    .base-caption-box {
        background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.1);
        border-left: 4px solid #667eea; border-radius: 0 12px 12px 0;
        padding: 1rem 1.2rem; margin: 0.75rem 0 1.25rem; color: #94a3b8;
        font-size: 0.95rem; font-family: 'JetBrains Mono', monospace; line-height: 1.5;
    }
    .base-caption-label {
        font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 1.5px; color: #667eea; margin-bottom: 0.3rem;
    }

    /* ── Upload zone ── */
    .upload-zone {
        border: 2px dashed rgba(102,126,234,0.4); border-radius: 16px;
        padding: 1.5rem; text-align: center; margin-bottom: 1rem;
        background: rgba(102,126,234,0.04); transition: all 0.2s ease;
    }
    .upload-zone:hover { border-color: rgba(102,126,234,0.7); background: rgba(102,126,234,0.08); }

    /* ── Expiry banner ── */
    .expiry-banner {
        display: flex; align-items: center; gap: 0.6rem;
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px; padding: 0.6rem 1rem; margin: 0.5rem 0 1rem;
        font-size: 0.82rem;
    }
    .expiry-urgent { border-color: rgba(245,87,108,0.4) !important; background: rgba(245,87,108,0.06) !important; }
    .expiry-warning { border-color: rgba(251,191,36,0.4) !important; background: rgba(251,191,36,0.06) !important; }
    .expiry-ok { border-color: rgba(80,200,120,0.3) !important; }

    /* ── Session badge ── */
    .session-badge {
        display: inline-flex; align-items: center; gap: 0.4rem;
        background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.1);
        border-radius: 8px; padding: 3px 10px; font-size: 0.7rem;
        color: #64748b; font-family: 'JetBrains Mono', monospace;
    }

    /* ── Generate button ── */
    div[data-testid="stButton"] button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%) !important;
        color: white !important; border: none !important; border-radius: 12px !important;
        padding: 0.7rem 2rem !important; font-weight: 700 !important; font-size: 1rem !important;
        width: 100% !important; transition: all 0.3s ease !important;
        box-shadow: 0 4px 20px rgba(102,126,234,0.3) !important;
        font-family: 'Inter', sans-serif !important;
    }
    div[data-testid="stButton"] button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(102,126,234,0.5) !important;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: rgba(13,13,26,0.95) !important;
        border-right: 1px solid rgba(255,255,255,0.06) !important;
    }
    .sidebar-section {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px; padding: 1rem; margin: 0.75rem 0;
    }
    .sidebar-label {
        font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 1.5px; color: #667eea; margin-bottom: 0.5rem;
    }

    /* ── Stat chips ── */
    .stat-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.75rem; }
    .stat-chip {
        background: rgba(102,126,234,0.12); border: 1px solid rgba(102,126,234,0.25);
        border-radius: 20px; padding: 2px 10px; font-size: 0.72rem; color: #a5b4fc; font-weight: 500;
    }

    /* ── Pipeline pills ── */
    .pipeline-step {
        display: inline-flex; align-items: center; gap: 0.4rem;
        background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px; padding: 4px 10px; font-size: 0.72rem; color: #94a3b8; margin: 2px;
    }
    .pipeline-step .step-dot { width: 6px; height: 6px; border-radius: 50%; background: #667eea; }

    /* ── Misc ── */
    .results-header {
        font-size: 1.2rem; font-weight: 700; color: #e2e8f0;
        margin: 1rem 0 0.5rem; display: flex; align-items: center; gap: 0.5rem;
    }
    .processing-tag { font-size: 0.7rem; color: #64748b; font-weight: 400; margin-left: auto; }
    hr { border-color: rgba(255,255,255,0.07) !important; }
    .stSpinner > div { border-top-color: #667eea !important; }
    .stAlert { border-radius: 12px !important; }
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.05) !important;
        border-color: rgba(255,255,255,0.1) !important; border-radius: 10px !important; color: #e2e8f0 !important;
    }
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.05) !important;
        border-color: rgba(255,255,255,0.1) !important; border-radius: 10px !important; color: #e2e8f0 !important;
        font-family: 'JetBrains Mono', monospace !important; font-size: 0.85rem !important;
    }
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(102,126,234,0.04) !important;
        border: 2px dashed rgba(102,126,234,0.35) !important;
        border-radius: 14px !important; padding: 0.5rem !important;
    }
    [data-testid="stFileUploader"]:hover { border-color: rgba(102,126,234,0.6) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Load env ─────────────────────────────────────────────────────────────────
load_dotenv()

# ─── Module imports ────────────────────────────────────────────────────────────
try:
    from src.video_utils import extract_keyframes, get_video_metadata
    from src.fireworks_client import FireworksClient, CAPTION_STYLES
    from src.session_manager import (
        create_session_id,
        register_session,
        save_uploaded_file,
        get_session_files,
        session_expires_at,
        seconds_remaining,
        delete_session,
        start_cleanup_thread,
        EXPIRY_SECONDS,
    )
except ImportError as e:
    st.error(f"Import error: {e}. Make sure you're running from the project root.")
    st.stop()

# ─── Start background cleanup (once per process) ──────────────────────────────
start_cleanup_thread()

OUTPUTS_DIR = "outputs"


# ─── Session bootstrap ────────────────────────────────────────────────────────

def _init_session():
    """Ensure session has a unique ID and is registered with the session manager."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = create_session_id()
    register_session(st.session_state["session_id"])


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_api_key() -> str:
    return st.session_state.get("api_key") or os.getenv("FIREWORKS_API_KEY", "")


@st.cache_resource
def get_fw_client(api_key: str) -> FireworksClient:
    return FireworksClient(api_key=api_key)


def fmt_seconds(secs: float) -> str:
    """Format seconds as M:SS."""
    m = int(secs) // 60
    s = int(secs) % 60
    return f"{m}:{s:02d}"


def expiry_html(session_id: str) -> str:
    """Render an expiry countdown banner."""
    secs = seconds_remaining(session_id)
    exp_at = session_expires_at(session_id)
    exp_str = exp_at.strftime("%H:%M:%S") if exp_at else "—"
    pct = max(0.0, min(1.0, secs / EXPIRY_SECONDS))

    if secs <= 0:
        return '<div class="expiry-banner expiry-urgent">🗑️ <span style="color:#f87171;">Files expired and deleted.</span></div>'

    if secs < 120:
        cls, color, icon = "expiry-urgent", "#f87171", "🔴"
    elif secs < 300:
        cls, color, icon = "expiry-warning", "#fbbf24", "🟡"
    else:
        cls, color, icon = "expiry-ok", "#4ade80", "🟢"

    bar_width = int(pct * 100)
    bar_color = "#f87171" if secs < 120 else ("#fbbf24" if secs < 300 else "#4ade80")

    return f"""
    <div class="expiry-banner {cls}">
        <span>{icon}</span>
        <div style="flex:1;">
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="color:#94a3b8; font-weight:500;">🗑 Auto-delete in</span>
                <span style="color:{color}; font-weight:700; font-family:'JetBrains Mono',monospace;">{fmt_seconds(secs)}</span>
            </div>
            <div style="background:rgba(255,255,255,0.08); border-radius:4px; height:4px; overflow:hidden;">
                <div style="width:{bar_width}%; height:100%; background:{bar_color}; border-radius:4px; transition:width 1s linear;"></div>
            </div>
            <div style="margin-top:4px; color:#475569; font-size:0.68rem;">Deletes at {exp_str} · Your files are private to this session</div>
        </div>
    </div>"""


def render_caption_card(style_key: str, caption: str):
    cfg = CAPTION_STYLES.get(style_key, {})
    label = cfg.get("label", style_key.replace("_", " ").title())
    emoji = cfg.get("emoji", "•")
    card_class = f"card-{style_key.replace('_', '-')}"
    st.markdown(
        f"""
        <div class="caption-card {card_class}">
            <div class="caption-accent"></div>
            <div class="caption-card-header">
                <span class="caption-emoji">{emoji}</span>
                <span class="caption-label">{label}</span>
            </div>
            <p class="caption-text">"{caption}"</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def save_result_json(result: dict):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUTS_DIR, "final_captions.json")
    existing = []
    if os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = []
    existing = [r for r in existing if r.get("video_file") != result.get("video_file")]
    existing.append(result)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    _init_session()
    session_id = st.session_state["session_id"]

    # ── Hero ──
    st.markdown(
        """
        <div class="hero-header">
            <h1 class="hero-title">🎬 CaptionCrafters</h1>
            <p class="hero-subtitle">Multi-style AI video captioning · Powered by Fireworks AI</p>
            <div class="hero-badge">✨ Track 2 · Beginner · Have Fun · Fireworks AI Hackathon</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="text-align:center; margin-bottom:1.5rem;">
            <span class="pipeline-step"><span class="step-dot"></span>Upload Video</span>
            <span class="pipeline-step"><span class="step-dot"></span>OpenCV Frame Extraction</span>
            <span class="pipeline-step"><span class="step-dot"></span>Llama 3.2 11B Vision</span>
            <span class="pipeline-step"><span class="step-dot"></span>Llama 3.2 3B Instruct</span>
            <span class="pipeline-step"><span class="step-dot"></span>4 Humor Styles</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar ──
    with st.sidebar:
        # API key
        env_key = os.getenv("FIREWORKS_API_KEY", "")

        # Model info
        st.markdown('<div class="sidebar-label">🤖 Models</div>', unsafe_allow_html=True)
        finetuned = os.getenv("FIREWORKS_FINETUNED_MODEL", "")
        text_model_display = finetuned if finetuned else "kimi-k2p6"
        st.markdown(
            f"""
            <div class="sidebar-section">
                <div style="font-size:0.8rem; color:#94a3b8; line-height:1.8;">
                    <span style="color:#5BA8FF; font-weight:600;">👁 Vision</span><br>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:#475569;">kimi-k2p6</span><br>
                    <span style="color:{'#4ade80' if finetuned else '#7CFC00'}; font-weight:600;">✍ Text</span><br>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:#475569;">{text_model_display[:36]}</span>
                    {"<br><span style='font-size:0.68rem; color:#4ade80;'>🔥 Fine-tuned LoRA active</span>" if finetuned else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # Frames slider
        st.markdown('<div class="sidebar-label">🎞 Frame Extraction</div>', unsafe_allow_html=True)
        num_frames = st.slider("Keyframes per video", 1, 10, 3,
                               help="3 is ideal — more frames = better context but higher cost.")


        st.markdown("---")

        # Session info
        st.markdown('<div class="sidebar-label">🔒 Your Session</div>', unsafe_allow_html=True)
        short_id = session_id[:8]
        secs = seconds_remaining(session_id)
        st.markdown(
            f"""
            <div class="sidebar-section">
                <div style="font-size:0.78rem; color:#94a3b8; line-height:1.8;">
                    <span style="color:#64748b;">Session ID</span><br>
                    <span style="font-family:'JetBrains Mono',monospace; color:#667eea;">{short_id}…</span><br>
                    <span style="color:#64748b;">Files expire in</span><br>
                    <span style="font-weight:700; color:{'#f87171' if secs < 120 else '#fbbf24' if secs < 300 else '#4ade80'};">{fmt_seconds(secs)}</span><br>
                    <span style="font-size:0.68rem; color:#475569;">Uploads are private to you.<br>Auto-deleted after 10 min.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🗑 Delete My Files Now", use_container_width=True):
            delete_session(session_id)
            # Clear session state results
            for key in list(st.session_state.keys()):
                if key.startswith("result_"):
                    del st.session_state[key]
            st.session_state.pop("all_results", None)
            st.session_state.pop("selected_video_name", None)
            st.success("All your files have been deleted.")
            st.rerun()

    # ── API key gate ──
    api_key = get_api_key()
    if not api_key:
        st.info("👈 Enter your Fireworks API key in the sidebar to get started.", icon="🔑")
        return

    Path(OUTPUTS_DIR).mkdir(parents=True, exist_ok=True)

    # ── Main layout ──
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:

        # ── Upload section ──
        st.markdown(
            '<div class="sidebar-label" style="color:#667eea;">📤 Upload Video</div>',
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader(
            "Upload a video clip",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key="video_uploader",
            label_visibility="collapsed",
            help="Max recommended size: 200MB. Supports MP4, MOV, AVI, MKV, WEBM.",
        )

        # Save new upload to session folder
        if uploaded is not None:
            current_name = st.session_state.get("selected_video_name")
            if current_name != uploaded.name:
                with st.spinner("Saving to your private session folder…"):
                    saved_path = save_uploaded_file(session_id, uploaded)
                st.session_state["selected_video_name"] = uploaded.name
                st.session_state["selected_video_path"] = str(saved_path)
                # Clear old caption result for this video name
                st.session_state.pop(f"result_{uploaded.name}", None)

        # Retrieve all session videos for selector
        session_files = get_session_files(session_id)
        selected_path = None

        if not session_files:
            st.markdown(
                """
                <div style="text-align:center; padding: 2.5rem 1rem; color:#64748b;
                     border: 2px dashed rgba(102,126,234,0.2); border-radius:14px;
                     background: rgba(102,126,234,0.03); margin-top:0.5rem;">
                    <div style="font-size:3rem; margin-bottom:0.5rem;">🎥</div>
                    <div style="font-weight:600; color:#94a3b8; margin-bottom:0.3rem;">No videos yet</div>
                    <div style="font-size:0.85rem;">Upload a clip above to get started</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            # If multiple files uploaded, show a selector
            if len(session_files) > 1:
                st.markdown(
                    '<div class="sidebar-label" style="margin-top:0.75rem; color:#667eea;">📂 Your Uploaded Videos</div>',
                    unsafe_allow_html=True,
                )
                file_names = [f.name for f in session_files]
                default_idx = 0
                current = st.session_state.get("selected_video_name")
                if current in file_names:
                    default_idx = file_names.index(current)
                chosen_name = st.selectbox(
                    "Select video",
                    options=file_names,
                    index=default_idx,
                    key="video_selector",
                    label_visibility="collapsed",
                )
                selected_path = next((f for f in session_files if f.name == chosen_name), session_files[0])
                st.session_state["selected_video_name"] = chosen_name
                st.session_state["selected_video_path"] = str(selected_path)
            else:
                selected_path = session_files[0]
                st.session_state["selected_video_name"] = selected_path.name
                st.session_state["selected_video_path"] = str(selected_path)

        # ── Expiry banner ──
        if session_files:
            st.markdown(expiry_html(session_id), unsafe_allow_html=True)

        # ── Video player ──
        if selected_path and selected_path.exists():
            try:
                with open(selected_path, "rb") as vf:
                    video_bytes = vf.read()
                st.video(video_bytes)
            except Exception as e:
                st.error(f"Could not load video: {e}")

            # Metadata chips
            try:
                meta = get_video_metadata(str(selected_path))
                if meta:
                    st.markdown(
                        f"""
                        <div class="stat-row">
                            <span class="stat-chip">⏱ {meta['duration_seconds']}s</span>
                            <span class="stat-chip">📐 {meta['width']}×{meta['height']}</span>
                            <span class="stat-chip">🎞 {meta['fps']} fps</span>
                            <span class="stat-chip">🖼 {meta['frame_count']} frames</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            except Exception:
                pass

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Generate button ──
            if st.button("✨ Generate Captions", key="generate_btn", use_container_width=True):
                selected_name = selected_path.name
                cache_key = f"result_{selected_name}"

                try:
                    fw_client = get_fw_client(api_key)
                    progress_bar = st.progress(0, text="Extracting keyframes…")

                    frames = extract_keyframes(str(selected_path), num_frames=num_frames)
                    progress_bar.progress(25, text=f"✓ {len(frames)} frames extracted · Calling Vision AI…")

                    if not frames:
                        st.error("Could not extract frames from this video.")
                        progress_bar.empty()
                    else:
                        base_caption = fw_client.get_visual_context(frames)
                        progress_bar.progress(55, text="✓ Base caption ready · Generating 4 styled captions…")

                        styled_captions = fw_client.get_styled_captions(base_caption)
                        progress_bar.progress(100, text="✅ Done!")

                        result = {
                            "video_file": selected_name,
                            "base_description": base_caption,
                            "captions": styled_captions,
                        }
                        st.session_state[cache_key] = result
                        all_r = st.session_state.get("all_results", [])
                        all_r = [r for r in all_r if r.get("video_file") != selected_name]
                        all_r.append(result)
                        st.session_state["all_results"] = all_r
                        save_result_json(result)

                        time.sleep(0.4)
                        progress_bar.empty()
                        st.success("🎉 Captions generated!", icon="✨")

                except ValueError as e:
                    st.error(f"API key error: {e}")
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                    st.exception(e)

    # ── Results panel ──
    with col_right:
        selected_name = st.session_state.get("selected_video_name")
        result = st.session_state.get(f"result_{selected_name}") if selected_name else None

        if result:
            st.markdown(
                '<div class="results-header">🎭 Generated Captions</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="base-caption-label">🔍 Factual Base Caption (Vision AI)</div>
                <div class="base-caption-box">{result['base_description']}</div>
                """,
                unsafe_allow_html=True,
            )

            for style_key in ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]:
                caption = result.get("captions", {}).get(style_key, "")
                if caption:
                    render_caption_card(style_key, caption)

            # Export
            st.markdown("---")
            st.markdown('<div class="sidebar-label">📤 Export</div>', unsafe_allow_html=True)
            json_str = json.dumps(result, indent=2, ensure_ascii=False)
            captions = result.get("captions", {})

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    "⬇️ Download JSON", data=json_str,
                    file_name=f"{Path(selected_name).stem}_captions.json",
                    mime="application/json", use_container_width=True,
                    key=f"dl_{selected_name}",
                )
            with col_dl2:
                csv_lines = [f'Style,Caption\nBase (Factual),"{result["base_description"]}"']
                for sk, cap in captions.items():
                    label = CAPTION_STYLES.get(sk, {}).get("label", sk)
                    csv_lines.append(f'"{label}","{cap}"')
                st.download_button(
                    "⬇️ Download CSV", data="\n".join(csv_lines),
                    file_name=f"{Path(selected_name).stem}_captions.csv",
                    mime="text/csv", use_container_width=True,
                    key=f"csv_{selected_name}",
                )

        else:
            # Empty state
            st.markdown(
                """
                <div style="display:flex; flex-direction:column; align-items:center; justify-content:center;
                     min-height:420px; border: 2px dashed rgba(102,126,234,0.25); border-radius:20px;
                     color:#64748b; text-align:center; padding:2rem; background:rgba(102,126,234,0.04);">
                    <div style="font-size:4rem; margin-bottom:1rem;">🎭</div>
                    <div style="font-size:1.1rem; font-weight:600; color:#94a3b8; margin-bottom:0.4rem;">Ready to caption</div>
                    <div style="font-size:0.88rem; line-height:1.6;">
                        Upload a video and click<br>
                        <strong style="color:#a78bfa;">✨ Generate Captions</strong>
                    </div>
                    <div style="margin-top:1.5rem; display:flex; gap:0.5rem; flex-wrap:wrap; justify-content:center;">
                        <span style="background:rgba(74,144,217,0.15); border:1px solid rgba(74,144,217,0.3); border-radius:20px; padding:3px 12px; font-size:0.75rem; color:#5BA8FF;">👔 Formal</span>
                        <span style="background:rgba(232,112,74,0.15); border:1px solid rgba(232,112,74,0.3); border-radius:20px; padding:3px 12px; font-size:0.75rem; color:#FF8C69;">🙄 Sarcastic</span>
                        <span style="background:rgba(80,200,120,0.15); border:1px solid rgba(80,200,120,0.3); border-radius:20px; padding:3px 12px; font-size:0.75rem; color:#7CFC00;">💻 Humorous-Tech</span>
                        <span style="background:rgba(176,111,196,0.15); border:1px solid rgba(176,111,196,0.3); border-radius:20px; padding:3px 12px; font-size:0.75rem; color:#DA70D6;">🎤 Humorous-Non-Tech</span>
                    </div>
                    <div style="margin-top:1.2rem; font-size:0.75rem; color:#334155;
                         background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07);
                         border-radius:8px; padding:6px 14px;">
                        🔒 Your videos are session-private · auto-deleted in 10 min
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── All results (bottom, collapsible) ──
    all_results = st.session_state.get("all_results", [])
    if len(all_results) > 1:
        st.markdown("---")
        with st.expander(f"📊 All Processed Videos This Session ({len(all_results)})"):
            for r in all_results:
                st.markdown(f"**📹 {r['video_file']}**")
                st.markdown(f"*{r['base_description']}*")
                for sk, cap in r.get("captions", {}).items():
                    emoji = CAPTION_STYLES.get(sk, {}).get("emoji", "•")
                    label = CAPTION_STYLES.get(sk, {}).get("label", sk)
                    st.markdown(f"  {emoji} **{label}:** {cap}")
                st.markdown("---")
            all_json = json.dumps(all_results, indent=2, ensure_ascii=False)
            st.download_button(
                "⬇️ Download All Results (JSON)", data=all_json,
                file_name="all_captions.json", mime="application/json", key="dl_all",
            )


if __name__ == "__main__":
    main()
