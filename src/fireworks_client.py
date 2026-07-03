"""
fireworks_client.py — Fireworks AI API wrappers for CaptionCrafters.

Handles:
  - Stage 1: Visual context extraction via Llama 3.2 11B Vision
  - Stage 2: Styled caption generation via Llama 3.2 3B Instruct
              (or a fine-tuned LoRA endpoint if configured)

Uses the requests library directly against the Fireworks REST API
to avoid SDK parameter-validation surprises.
"""

import os
import json
import requests


# ─── API Endpoint ─────────────────────────────────────────────────────────────

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1/chat/completions"

# ─── Model IDs ────────────────────────────────────────────────────────────────

VISION_MODEL = "accounts/fireworks/models/kimi-k2p6"
TEXT_MODEL    = "accounts/fireworks/models/kimi-k2p6"

# Style definitions: label, emoji, color, system_prompt
CAPTION_STYLES = {
    "formal": {
        "label": "Formal",
        "emoji": "👔",
        "color": "#4A90D9",
        "system_prompt": (
            "You are a distinguished BBC documentary narrator in the tradition of Sir David Attenborough. "
            "Your task is to describe a video scene with absolute professionalism, gravitas, and elevated vocabulary. "
            "Use passive constructions, Latin-derived words, and a tone of scholarly detachment. "
            "Produce exactly ONE sentence. Maximum 30 words."
        ),
    },
    "sarcastic": {
        "label": "Sarcastic",
        "emoji": "🙄",
        "color": "#E8704A",
        "system_prompt": (
            "You are a tired, deeply unimpressed millennial internet critic — think April Ludgate meets a jaded film critic. "
            "You find everything in the world mildly irritating. Describe the video scene with biting sarcasm, "
            "dry wit, and rhetorical questions that highlight how utterly unremarkable the events are. "
            "No exclamation points. Produce exactly ONE sentence. Maximum 30 words."
        ),
    },
    "humorous_tech": {
        "label": "Humorous-Tech",
        "emoji": "💻",
        "color": "#50C878",
        "system_prompt": (
            "You are a burnt-out senior software engineer who sees the physical world as a deeply buggy codebase. "
            "Describe the video scene by reframing it as a software incident, system log entry, or git commit message. "
            "You MUST use at least one real tech term as a metaphor — pick from: segmentation fault, buffer overflow, "
            "null pointer exception, git push --force, kernel panic, sudo, race condition, merge conflict, "
            "404 not found, stack overflow, memory leak, infinite loop, undefined behaviour, NaN, out of scope. "
            "Produce exactly ONE sentence. Maximum 30 words."
        ),
    },
    "humorous_non_tech": {
        "label": "Humorous-Non-Tech",
        "emoji": "🎤",
        "color": "#B06FC4",
        "system_prompt": (
            "You are an energetic stand-up comedian performing at an open-mic night. "
            "Your material is rooted in relatable everyday pain: taxes, diets that never work, Mondays, stepping on Lego, "
            "exes, gym regrets, and bad WiFi. Describe the video scene using exaggeration, modern internet slang, "
            "and a punchline that hits like a gym fail video. "
            "Produce exactly ONE sentence. Maximum 30 words."
        ),
    },
}


def _call_fireworks(
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 150,
    temperature: float = 0.7,
    response_format: dict | None = None,
) -> str:
    """
    Low-level helper: POST to the Fireworks chat completions REST API.

    Returns the assistant message content as a string.
    Raises RuntimeError on non-200 responses.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format:
        payload["response_format"] = response_format

    resp = requests.post(FIREWORKS_BASE_URL, headers=headers, json=payload, timeout=60)


    if resp.status_code != 200:
        raise RuntimeError(
            f"Fireworks API error {resp.status_code}: {resp.text[:400]}"
        )

    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


class FireworksClient:
    """
    Wrapper around the Fireworks AI REST API for the CaptionCrafters pipeline.
    """

    def __init__(self, api_key: str | None = None):
        """
        Args:
            api_key: Fireworks API key. Falls back to FIREWORKS_API_KEY env var.
        """
        key = api_key or os.getenv("FIREWORKS_API_KEY", "")
        if not key:
            raise ValueError(
                "No Fireworks API key found. Set FIREWORKS_API_KEY in your .env "
                "or pass api_key= to FireworksClient()."
            )
        self._api_key = key
        self.vision_model = VISION_MODEL
        # Allow overriding the text model with a fine-tuned LoRA endpoint
        self.text_model = os.getenv("FIREWORKS_FINETUNED_MODEL", TEXT_MODEL)

    # ─── Stage 1: Vision ──────────────────────────────────────────────────────

    def get_visual_context(self, base64_frames: list[str]) -> str:
        """
        Send keyframes to the Vision LLM and get a factual base description.

        Args:
            base64_frames: List of base64-encoded JPEG strings.

        Returns:
            A single factual sentence describing the video action.
        """
        if not base64_frames:
            raise ValueError("No frames provided to get_visual_context.")

        # Build multi-image message content
        message_content: list[dict] = [
            {
                "type": "text",
                "text": (
                    "You are a neutral, objective video analyst. "
                    "These images are evenly-spaced keyframes from a short video clip. "
                    "Describe the primary action happening in the video in exactly ONE clear, factual sentence. "
                    "Focus on: who/what is the subject, what action are they performing, and what is the setting. "
                    "Do NOT include emotions, dialogue, or speculation. Be concise and precise."
                ),
            }
        ]
        for b64 in base64_frames:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )

        return _call_fireworks(
            api_key=self._api_key,
            model=self.vision_model,
            messages=[{"role": "user", "content": message_content}],
            temperature=0.1,  # Low temp: dry, factual output
        )

    # ─── Stage 2: Styled Captions ─────────────────────────────────────────────

    def get_styled_captions(
        self, visual_context: str, styles: list[str] | None = None
    ) -> dict[str, str]:
        """
        Generate styled captions from a factual base description.

        Args:
            visual_context: The factual base description from Stage 1.
            styles: List of style keys to generate. Defaults to all 4.

        Returns:
            Dict mapping style key → generated caption string.
        """
        if styles is None:
            styles = list(CAPTION_STYLES.keys())

        results = {}
        for style_key in styles:
            style_cfg = CAPTION_STYLES[style_key]
            results[style_key] = _call_fireworks(
                api_key=self._api_key,
                model=self.text_model,
                messages=[
                    {"role": "system", "content": style_cfg["system_prompt"]},
                    {"role": "user", "content": f"Video scene: {visual_context}"},
                ],
                temperature=0.85,  # Higher temp for creative humor variety
            )

        return results

    # ─── Data Generation (for Fine-Tuning) ───────────────────────────────────

    def generate_synthetic_example(self, generator_model: str | None = None) -> dict:
        """
        Use Kimi K2.6 (or specified model) to generate a synthetic (base_caption → 4 styles) example
        for the fine-tuning dataset.

        Handles reasoning models (like Kimi K2.6) by generating enough tokens (max_tokens=1000)
        and extracting the JSON substring.

        Returns:
            Dict with keys: base_caption, formal, sarcastic, humorous_tech, humorous_non_tech
        """
        model = generator_model or os.getenv(
            "FIREWORKS_GENERATOR_MODEL",
            "accounts/fireworks/models/kimi-k2p6"
        )

        prompt = """Generate a creative training example for a video captioning model.
Create a JSON object with these exact keys:
- "base_caption": A boring, factual, one-sentence description of something funny or mundane happening in a short video (e.g., someone dropping food, a pet doing something silly, a sports fail).
- "formal": A pompous BBC documentary narrator version. Use elevated vocabulary. 1 sentence.
- "sarcastic": A dry, tired, unimpressed millennial voice. Rhetorical questions. No exclamation points. 1 sentence.
- "humorous_tech": Framed as a software/hardware incident. MUST use a real tech term as metaphor. 1 sentence.
- "humorous_non_tech": Stand-up comedian style. Reference relatable everyday pain. Punchy punchline. 1 sentence.

Make it genuinely funny. Output ONLY valid JSON, no extra text."""

        # Kimi K2.6 is a reasoning model; increase max_tokens to accommodate reasoning steps.
        # We also omit response_format for reasoning models so they can output thoughts freely.
        is_kimi = "kimi" in model.lower()
        max_tokens = 3000 if is_kimi else 400
        response_format = None if is_kimi else {"type": "json_object"}

        # Tell Kimi to keep reasoning short to save budget and prevent truncation
        kimi_guideline = "\nKeep your internal thinking/reasoning steps extremely brief. Do not write paragraphs of thought. Output the final JSON object quickly."
        active_prompt = prompt + (kimi_guideline if is_kimi else "")

        raw = _call_fireworks(
            api_key=self._api_key,
            model=model,
            messages=[{"role": "user", "content": active_prompt}],
            max_tokens=max_tokens,
            temperature=0.9,
            response_format=response_format,
        )

        # Robust JSON extraction from reasoning output
        cleaned = raw.strip()
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = cleaned[start_idx : end_idx + 1]
        else:
            # Fallback to stripping markdown fences
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].startswith("```"):
                    lines = lines[:-1]
                json_str = "\n".join(lines).strip()
            else:
                json_str = cleaned

        return json.loads(json_str)


