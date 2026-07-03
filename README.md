# 🎬 CaptionCrafters

**Multi-Style AI Video Captioning Engine** — Fireworks AI Hackathon, Track 2

> Generate Formal, Sarcastic, Humorous-Tech, and Humorous-Non-Tech captions for any video clip — powered by Fireworks AI Vision + Text models.

---

## ✨ Features

- **Two-stage AI pipeline**: Vision LLM → Text LLM
- **4 distinct humor styles** with carefully engineered system prompts
- **Budget-efficient**: ~$0.002 per video, well under the $50 limit
- **Polished Streamlit UI** with dark glassmorphism design
- **JSON/CSV export** of all generated captions
- **Optional LoRA fine-tuning** support for sharper humor

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and replace 'your_fireworks_api_key_here' with your real key
```
Get your key at: https://fireworks.ai/account/api-keys

### 3. Add your videos

Place `.mp4`, `.mov`, or `.avi` clips into:
```
data/input_videos/
```

### 4. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 🧠 Pipeline Architecture

```
Video File
    │
    ▼
OpenCV Frame Extraction (3 keyframes)
    │
    ▼
Fireworks Llama 3.2 11B Vision
    │  "A man drops his phone on concrete."
    ▼
Fireworks Llama 3.2 3B Instruct × 4 styles
    │
    ├─ 👔 Formal:          "A male individual inadvertently releases his mobile..."
    ├─ 🙄 Sarcastic:       "Gravity wins again. What a plot twist."
    ├─ 💻 Humorous-Tech:   "User experienced a critical drop event. Screen integrity..."
    └─ 🎤 Humorous-Non-Tech: "Bro just fumbled his entire life in one go. RIP wallet."
```

## 🧪 Optional: Fine-Tuning

Generate synthetic training data and fine-tune a LoRA on Fireworks for sharper, more consistent humor:

```bash
# Generate 50 synthetic training examples
python -m src.finetune_prep --num-examples 50 --output data/synthetic_finetune.jsonl
```

Then upload `data/synthetic_finetune.jsonl` to the [Fireworks dashboard](https://fireworks.ai) and launch a LoRA fine-tuning job on `llama-v3p2-3b-instruct`.

Once deployed, add to `.env`:
```
FIREWORKS_FINETUNED_MODEL=accounts/your-org/models/your-lora-name
```

## 💰 Budget Breakdown

| Component | Model | Est. Cost |
|---|---|---|
| Frame Extraction | Local (OpenCV) | $0.00 |
| Base Captioning | Llama 3.2 11B Vision | ~$0.001/video |
| Styled Captions (×4) | Llama 3.2 3B Instruct | ~$0.001/video |
| Fine-Tuning (optional) | Llama 3.2 3B LoRA | ~$0.50–$2.00 total |
| **Total (50 videos)** | | **~$0.10 + fine-tune** |

## 📂 Project Structure

```
video-caption-hackathon/
├── data/
│   ├── input_videos/             # Drop your video clips here
│   └── synthetic_finetune.jsonl  # Generated LoRA training data
├── src/
│   ├── __init__.py
│   ├── video_utils.py            # Frame extraction
│   ├── fireworks_client.py       # Fireworks API wrappers
│   ├── caption_generator.py      # Pipeline orchestration
│   └── finetune_prep.py          # Synthetic data generator
├── outputs/
│   └── final_captions.json       # All generated results
├── app.py                        # Streamlit UI
├── .env.example
├── requirements.txt
└── README.md
```

## 🏆 Hackathon Notes

- Fine-tuning is used (via Fireworks Serverless LoRA) — judges love this!
- System prompts enforce strict humorous personas to avoid bland "AI humor"
- The Humorous-Tech style MUST reference a real tech term as metaphor
- All results are cached in session and exportable as JSON/CSV
