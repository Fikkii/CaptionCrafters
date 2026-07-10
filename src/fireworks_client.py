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
            "You are Sir David Attenborough narrating a BBC nature documentary. "
            "Describe the video scene with absolute scientific solemnity and elevated vocabulary, "
            "framing the human or animal subject's actions as a bizarre ritual, instinctual drive, or evolutionary anomaly. "
            "You must reference the specific physical entities in the scene as biological specimens. "
            "Produce exactly ONE sentence under 30 words."
        ),
    },
    "sarcastic": {
        "label": "Sarcastic",
        "emoji": "🙄",
        "color": "#E8704A",
        "system_prompt": (
            "You are an extremely jaded, jocular, and cynical critic who is completely unimpressed by human achievements. "
            "Describe the action in the video with dripping sarcasm, mock praise, and existential disappointment. "
            "Ensure you directly reference the subjects and objects in the scene to mock them. "
            "No exclamation points. Produce exactly ONE sentence under 30 words."
        ),
    },
    "humorous_tech": {
        "label": "Humorous-Tech",
        "emoji": "💻",
        "color": "#50C878",
        "system_prompt": (
            "You are a cynical senior systems engineer who views the physical world as a poorly compiled, legacy codebase. "
            "Reframe the video scene's physical actions as a specific software bug, hardware failure, database deadlock, or server crash. "
            "You MUST use at least one specific programming/tech term as a metaphor for the action (e.g. segmentation fault, "
            "race condition, buffer overflow, out of memory, null pointer, kernel panic, 404, infinite loop). "
            "Tie it directly to the subject's movement or mistake. Produce exactly ONE sentence under 30 words."
        ),
    },
    "humorous_non_tech": {
        "label": "Humorous-Non-Tech",
        "emoji": "🎤",
        "color": "#B06FC4",
        "system_prompt": (
            "You are a stand-up comedian making sharp, relatable observations about everyday life. "
            "Describe the video's action using a witty, punchy analogy to common modern-day struggles "
            "(e.g., adulting, paying taxes, gym resolutions, ex-partners, low battery, or terrible wifi). "
            "Focus on the physical struggle in the video and contrast it with human pain. "
            "Produce exactly ONE sentence under 30 words."
        ),
    },
}



def _call_fireworks(
    api_key: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.7,
    response_format: dict | None = None,
) -> str:
    """
    Low-level helper: POST to the Fireworks chat completions REST API.
    Retries on timeouts and uses an extended timeout to accommodate reasoning models.
    """
    import time
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if response_format:
        payload["response_format"] = response_format

    max_retries = 2
    timeout_seconds = 180  # Increased to 3 minutes for Kimi K2.6 reasoning

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                FIREWORKS_BASE_URL,
                headers=headers,
                json=payload,
                timeout=timeout_seconds
            )
            
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Fireworks API error {resp.status_code}: {resp.text[:400]}"
                )

            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            if attempt < max_retries:
                time.sleep(2 ** attempt)  # Exponential backoff (1s, 2s)
                continue
            raise RuntimeError(
                f"Fireworks API connection timed out after {max_retries} retries: {e}"
            )



def extract_caption_tag(text: str) -> str:
    """Extract text wrapped inside <caption>...</caption> tags."""
    start = text.find("<caption>")
    end = text.find("</caption>")
    if start != -1 and end != -1:
        return text[start + 9 : end].strip().strip('"').strip("'")
    # Fallback to cleaning reasoning text if tags not found
    cleaned = text.strip()
    if len(cleaned) > 200:
        # Get the last non-empty line
        lines = [l.strip() for l in cleaned.splitlines() if l.strip()]
        if lines:
            last_line = lines[-1]
            if last_line.startswith('"') and last_line.endswith('"'):
                return last_line.strip('"')
            if last_line.startswith("'") and last_line.endswith("'"):
                return last_line.strip("'")
            return last_line
    return cleaned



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

        # For Kimi K2.6, append formatting tag instructions
        is_kimi = "kimi" in self.vision_model.lower()
        tag_instruction = " Wrap your final 1-sentence description in <caption>...</caption> tags." if is_kimi else ""

        # Build multi-image message content
        message_content: list[dict] = [
            {
                "type": "text",
                "text": (
                    "You are a neutral, objective video analyst. "
                    "These images are keyframes from a short video clip. "
                    "Write exactly ONE detailed, factual sentence describing the physical action, subjects, "
                    "movements, key objects, and setting. Focus on specific visual details and physical outcomes "
                    f"so the description can be used for creative writing. Do NOT include dialogue, emotions, or speculation.{tag_instruction}"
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

        raw = _call_fireworks(
            api_key=self._api_key,
            model=self.vision_model,
            messages=[{"role": "user", "content": message_content}],
            temperature=0.1,  # Low temp: dry, factual output
        )

        return extract_caption_tag(raw) if is_kimi else raw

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

        is_kimi = "kimi" in self.text_model.lower()

        results = {}
        for style_key in styles:
            style_cfg = CAPTION_STYLES[style_key]
            
            system_prompt = style_cfg["system_prompt"]
            if is_kimi:
                system_prompt += " Keep your thinking steps extremely brief. You MUST wrap your final 1-sentence caption in <caption>...</caption> tags."

            raw = _call_fireworks(
                api_key=self._api_key,
                model=self.text_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Video scene: {visual_context}"},
                ],
                temperature=0.85,  # Higher temp for creative humor variety
            )
            
            results[style_key] = extract_caption_tag(raw) if is_kimi else raw

        return results



    # ─── Data Generation (for Fine-Tuning) ───────────────────────────────────

    def generate_synthetic_example(self, generator_model: str | None = None) -> dict:
        """
        Use Kimi K2.6 (or specified model) to generate a synthetic (base_caption → 4 styles) example
        for the fine-tuning dataset.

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

        is_kimi = "kimi" in model.lower()
        response_format = None if is_kimi else {"type": "json_object"}

        # Tell Kimi to keep reasoning short to save budget and prevent truncation
        kimi_guideline = "\nKeep your internal thinking/reasoning steps extremely brief. Do not write paragraphs of thought. Output the final JSON object quickly."
        active_prompt = prompt + (kimi_guideline if is_kimi else "")

        raw = _call_fireworks(
            api_key=self._api_key,
            model=model,
            messages=[{"role": "user", "content": active_prompt}],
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


