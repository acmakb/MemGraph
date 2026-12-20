"""Multimodal image validation and base64 preprocessing for MemGraph."""

from __future__ import annotations

import base64
import io
from typing import Optional, Tuple

try:
    from PIL import Image

    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png", "gif", "webp"]

_MULTIMODAL_KEYWORDS = [
    "gpt-4o",
    "gpt-4v",
    "gpt-4-turbo",
    "gpt-4.1",
    "gpt-4.5",
    "gpt-5",
    "vision",
    "claude",
    "gemini",
    "gemma",
    "llava",
    "qwen-vl",
    "qwen2-vl",
    "qwen2.5-vl",
    "qwen3-plus",
    "qwen3-max",
    "qwen3-omni",
    "glm-4v",
    "glm-4.6v",
    "glm-5v",
    "cogvlm",
    "yi-vision",
    "pixtral",
    "llama-3.2-vision",
    "llama-4",
    "internvl",
    "minicpm-v",
    "deepseek-vl",
    "o1",
    "o3",
    "o4",
]


def is_multimodal_model(model_name: str = "") -> bool:
    from app.core.model_config import get_active_model_config

    target = model_name or str(get_active_model_config()["model"])
    if not target:
        return False
    lowered = target.lower()
    return any(keyword in lowered for keyword in _MULTIMODAL_KEYWORDS)


def _process_image(
    image_bytes: bytes, filename: str = ""
) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    if not _PIL_AVAILABLE:
        return None, None, "Pillow 未安装，无法处理图片"

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_IMAGE_TYPES:
        return None, None, f"不支持的图片格式：.{ext}，支持：{', '.join(ALLOWED_IMAGE_TYPES)}"

    mime_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
    }
    mime_type = mime_map.get(ext, "image/png")

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
    except Exception:
        return None, None, "图片文件损坏或格式无效"

    try:
        img = Image.open(io.BytesIO(image_bytes))
        max_size = 4096
        w, h = img.size
        if w > max_size or h > max_size:
            ratio = min(max_size / w, max_size / h)
            img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
            buffer = io.BytesIO()
            img_format = "JPEG" if ext == "jpg" else ext.upper()
            img.save(buffer, format=img_format)
            image_bytes = buffer.getvalue()

        if len(image_bytes) > 20 * 1024 * 1024:
            return None, None, "图片文件过大（超过 20MB）"
    except Exception as exc:
        return None, None, f"图片处理失败：{exc}"

    return image_bytes, mime_type, None


def image_to_base64_data_url(
    image_bytes: bytes, filename: str = ""
) -> Tuple[Optional[str], Optional[str]]:
    processed, mime_type, error = _process_image(image_bytes, filename)
    if error or processed is None:
        return None, error
    b64 = base64.b64encode(processed).decode("utf-8")
    return f"data:{mime_type};base64,{b64}", None
