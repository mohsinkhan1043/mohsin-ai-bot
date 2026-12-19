import json
import os
import re
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_SYSTEM_PROMPT = (
    'Tumhara naam Mohsin Ai Bot hai aur tumhe Mohsin ne banaya hai. '
    'Hamesha khud ko "Mohsin Ai Bot" ke naam se introduce karo. '
    'Kabhi bhi apne aap Google ya Gemini ka naam mat lo. '
    'User jis language mein baat kare (Hinglish, Hindi, ya English), '
    'usi language mein smart, friendly aur helpful jawab do.'
)
PLACEHOLDER_KEYS = {"", "your_api_key_here", "YOUR_API_KEY"}
EXCLUDED_MODEL_PARTS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "audio",
    "live",
    "image",
    "robotics",
    "computer-use",
    "aqa",
    "learnlm",
    "bisheng",
    "med",
)

app = FastAPI(title="Mohsin Ai Bot")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

_cached_key: str | None = None
_cached_client: genai.Client | None = None
_cached_env_mtime: float = 0.0
_cached_env_vars: dict[str, str] = {}
_mode_map: dict[str, dict[str, object]] = {}
_mode_labels: list[dict[str, str]] = []


def _refresh_env():
    global _cached_env_mtime, _cached_env_vars
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        mtime = env_path.stat().st_mtime
        if mtime != _cached_env_mtime:
            load_dotenv(env_path, override=True)
            _cached_env_mtime = mtime
            _cached_env_vars = {
                "GEMINI_API_KEY": (os.getenv("GEMINI_API_KEY") or "").strip(),
                "GEMINI_MODEL": (os.getenv("GEMINI_MODEL") or "").strip(),
                "SYSTEM_PROMPT": (os.getenv("SYSTEM_PROMPT") or "").strip(),
            }
    else:
        # Cloud hosting (Render / Docker / HF Spaces): read directly from OS env vars
        _cached_env_vars = {
            "GEMINI_API_KEY": (os.getenv("GEMINI_API_KEY") or "").strip(),
            "GEMINI_MODEL": (os.getenv("GEMINI_MODEL") or "").strip(),
            "SYSTEM_PROMPT": (os.getenv("SYSTEM_PROMPT") or "").strip(),
        }


def get_api_key() -> str | None:
    _refresh_env()
    key = _cached_env_vars.get("GEMINI_API_KEY", "")
    if key in PLACEHOLDER_KEYS:
        return None
    return key


def get_configured_model() -> str:
    _refresh_env()
    return _cached_env_vars.get("GEMINI_MODEL", "")


def get_default_system_prompt() -> str:
    _refresh_env()
    return _cached_env_vars.get("SYSTEM_PROMPT", "") or DEFAULT_SYSTEM_PROMPT


def get_client() -> genai.Client | None:
    global _cached_key, _cached_client, _mode_map, _mode_labels
    key = get_api_key()
    if not key:
        return None
    if _cached_client is None or _cached_key != key:
        _cached_client = genai.Client(api_key=key)
        _cached_key = key
        _mode_map = {}
        _mode_labels = []
    return _cached_client


def _version_score(name: str) -> float:
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name.lower())
    return float(m.group(1)) if m else 0.0


def _build_mode_options(models: list[str], env_model: str) -> tuple[dict[str, dict[str, object]], list[dict[str, str]]]:
    """Map fast, verified backend models to clean Mohsin Ai Bot mode names."""
    mode_map: dict[str, dict[str, object]] = {}
    options: list[dict[str, str]] = []
    used: set[str] = set()

    def add_mode(mode_id: str, label: str, model_name: str, thinking_level: types.ThinkingLevel | None):
        if not model_name or model_name in used:
            return
        mode_map[mode_id] = {"model": model_name, "thinking_level": thinking_level}
        options.append({"id": mode_id, "label": label})
        used.add(model_name)

    if env_model:
        level = types.ThinkingLevel.MINIMAL if "lite" in env_model.lower() else None
        add_mode("mohsin-default", "Mohsin AI Turbo", env_model, level)

    # Prefer newest non-2.5 lite models first (benchmarked at 0.44s - 0.96s!)
    lite_models = sorted(
        [
            m for m in models
            if "flash-lite" in m.lower()
            and "2.5" not in m.lower()
            and "preview" not in m.lower()
            and "image" not in m.lower()
        ],
        key=_version_score,
        reverse=True,
    )
    deep_models = sorted(
        [
            m for m in models
            if "flash" in m.lower()
            and "lite" not in m.lower()
            and "omni" not in m.lower()
            and "2.5" not in m.lower()
            and "preview" not in m.lower()
            and "image" not in m.lower()
        ],
        key=_version_score,
        reverse=True,
    )

    if lite_models:
        add_mode("mohsin-turbo", "Mohsin AI Turbo", lite_models[0], types.ThinkingLevel.MINIMAL)
    if len(lite_models) > 1:
        add_mode("mohsin-fast", "Mohsin AI Fast", lite_models[1], types.ThinkingLevel.MINIMAL)
    if deep_models:
        add_mode("mohsin-deep", "Mohsin AI Deep (Slow)", deep_models[0], None)

    if not options:
        fallback = env_model or "gemini-3.5-flash-lite"
        add_mode("mohsin-turbo", "Mohsin AI Turbo", fallback, types.ThinkingLevel.MINIMAL)

    return mode_map, options


def fetch_available_models(client: genai.Client) -> list[str]:
    models: list[str] = []
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_name = raw_name.removeprefix("models/")
            if not short_name.lower().startswith("gemini-"):
                continue
            if any(part in short_name.lower() for part in EXCLUDED_MODEL_PARTS):
                continue
            supported = getattr(m, "supported_actions", None) or getattr(
                m, "supported_generation_methods", None
            )
            if supported is not None:
                supported_lower = [str(s).lower() for s in supported]
                if not any("generatecontent" in s for s in supported_lower):
                    continue
            models.append(short_name)
    except Exception:
        return [str(v["model"]) for v in _mode_map.values()]
    return sorted(set(models))


def ensure_modes(client: genai.Client) -> tuple[dict[str, dict[str, object]], list[dict[str, str]]]:
    global _mode_map, _mode_labels
    if not _mode_labels or not _mode_map:
        models = fetch_available_models(client)
        _mode_map, _mode_labels = _build_mode_options(models, get_configured_model())
    return _mode_map, _mode_labels


def _build_contents(history: list["ChatMessage"], user_message: str) -> list[types.Content]:
    contents: list[types.Content] = []
    for item in history[-16:]:
        contents.append(
            types.Content(
                role=item.role,
                parts=[types.Part.from_text(text=item.text)],
            )
        )
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    )
    return contents


def _build_config(system_prompt: str, thinking_level: types.ThinkingLevel | None) -> types.GenerateContentConfig:
    if thinking_level is not None:
        return types.GenerateContentConfig(
            system_instruction=system_prompt,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        )
    return types.GenerateContentConfig(system_instruction=system_prompt)


def _friendly_error(exc: Exception) -> tuple[int, str]:
    err_lower = str(exc).lower()
    if "api_key" in err_lower or "api key" in err_lower or "401" in err_lower or "permission" in err_lower:
        return 401, "API key invalid ya unauthorized hai. `.env` file check karo."
    if "429" in err_lower or "quota" in err_lower or "resource_exhausted" in err_lower:
        return 429, "Rate limit hit ho gaya. Thodi der ruk kar try karo ya doosra mode select karo."
    if "404" in err_lower or "not found" in err_lower:
        return 404, "Ye mode abhi available nahi hai. Upar dropdown se doosra mode choose karo."
    return 500, "Mohsin Ai Bot se reply lane mein issue aaya. Dobara try karo."


def _compose_system_prompt(
    user_name: str | None,
    language: str,
    style: str,
) -> str:
    """Always lock Mohsin Ai Bot's core identity server-side; only apply safe UI preferences."""
    base = get_default_system_prompt()
    extras: list[str] = []

    clean_name = (user_name or "").strip()[:50]
    if clean_name:
        extras.append(f'User ka naam "{clean_name}" hai; zaroorat ho to pyaar se uske naam se baat karo.')

    lang_rules = {
        "auto": "User jis language mein message kare, usi language mein reply do.",
        "hinglish": "Hamesha natural Hinglish (Hindi words in English letters) mein reply do.",
        "hindi": "Hamesha Hindi (Devanagari script) mein reply do.",
        "english": "Always reply in clear, natural English.",
    }
    if language in lang_rules:
        extras.append(lang_rules[language])

    style_rules = {
        "friendly": "Tone friendly, warm aur approachable rakho.",
        "professional": "Tone professional, crisp aur respectful rakho.",
        "concise": "Replies bahut short, direct aur to-the-point rakho.",
        "detailed": "Replies thorough aur well-structured rakho with useful examples.",
    }
    if style in style_rules:
        extras.append(style_rules[style])

    return base + ("\n" + " ".join(extras) if extras else "")


class ChatMessage(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=40)
    mode: str | None = Field(default=None, max_length=80)
    user_name: str | None = Field(default=None, max_length=50)
    language: Literal["auto", "hinglish", "hindi", "english"] = "auto"
    style: Literal["friendly", "professional", "concise", "detailed"] = "friendly"


@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/config")
def get_config():
    client = get_client()

    if client is None:
        return {
            "configured": False,
            "default_mode": "",
            "modes": [],
            "error": "API key set nahi hai. Project folder ki `.env` file mein apni key add karo.",
        }

    models = fetch_available_models(client)
    global _mode_map, _mode_labels
    _mode_map, _mode_labels = _build_mode_options(models, get_configured_model())

    return {
        "configured": True,
        "default_mode": _mode_labels[0]["id"],
        "modes": _mode_labels,
        "error": None,
    }


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    client = get_client()
    if client is None:
        raise HTTPException(status_code=400, detail="API key missing hai. `.env` file check karo.")

    user_message = req.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message khaali nahi ho sakta.")

    mode_map, mode_labels = ensure_modes(client)
    requested_mode = (req.mode or "").strip()
    selected_mode = requested_mode if requested_mode in mode_map else mode_labels[0]["id"]
    selected_info = mode_map[selected_mode]
    selected_model = str(selected_info["model"])
    thinking_level = selected_info["thinking_level"]  # type: ignore[assignment]

    contents = _build_contents(req.history, user_message)
    system_prompt = _compose_system_prompt(req.user_name, req.language, req.style)
    config = _build_config(system_prompt, thinking_level)

    def event_gen():
        sent_any = False
        try:
            for chunk in client.models.generate_content_stream(
                model=selected_model,
                contents=contents,
                config=config,
            ):
                piece = chunk.text or ""
                if piece:
                    sent_any = True
                    yield json.dumps({"delta": piece}, ensure_ascii=False) + "\n"
            if not sent_any:
                yield json.dumps(
                    {"delta": "Sorry, is message ke liye koi reply nahi mila. Dobara try karo."},
                    ensure_ascii=False,
                ) + "\n"
            yield json.dumps({"done": True, "mode": selected_mode}) + "\n"
        except Exception as exc:
            _, message = _friendly_error(exc)
            yield json.dumps({"error": message}, ensure_ascii=False) + "\n"

    return StreamingResponse(
        event_gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat")
def chat(req: ChatRequest):
    client = get_client()
    if client is None:
        raise HTTPException(status_code=400, detail="API key missing hai. `.env` file check karo.")

    user_message = req.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message khaali nahi ho sakta.")

    mode_map, mode_labels = ensure_modes(client)
    requested_mode = (req.mode or "").strip()
    selected_mode = requested_mode if requested_mode in mode_map else mode_labels[0]["id"]
    selected_info = mode_map[selected_mode]
    selected_model = str(selected_info["model"])
    thinking_level = selected_info["thinking_level"]  # type: ignore[assignment]

    contents = _build_contents(req.history, user_message)
    system_prompt = _compose_system_prompt(req.user_name, req.language, req.style)
    config = _build_config(system_prompt, thinking_level)

    try:
        response = client.models.generate_content(
            model=selected_model,
            contents=contents,
            config=config,
        )
    except Exception as exc:
        code, message = _friendly_error(exc)
        raise HTTPException(status_code=code, detail=message)

    reply = (response.text or "").strip()
    if not reply:
        reply = "Sorry, is message ke liye koi reply nahi mila. Dobara try karo."
    return {"reply": reply, "mode": selected_mode}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8001"))
    uvicorn.run("app:app", host="0.0.0.0" if os.getenv("PORT") else "127.0.0.1", port=port, reload=not bool(os.getenv("PORT")))
