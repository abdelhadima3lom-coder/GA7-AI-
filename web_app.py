import os
import json
import base64
import re
from pathlib import Path
from threading import Lock

from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY غير موجود. أضفه في Environment Variables."
    )

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"

HISTORY_FILE = Path(
    os.getenv("CHAT_HISTORY_FILE", "chat_history.json")
)

MAX_MESSAGES = 40
MAX_IMAGE_SIZE = 8 * 1024 * 1024

history_lock = Lock()

SYSTEM_PROMPT = """
أنت GA7 AI، مساعد ذكي شخصي ومتعدد المهام.
اسمك GA7 AI.
صانعك ومطورك هو Abdelhadi Gouzaghar.

تفهم العربية والدارجة المغربية والفرنسية والإنجليزية.
أجب بلغة المستخدم وبأسلوب واضح وودود.

لديك إمكانية البحث عبر Google Search.
استعمل البحث عندما يحتاج السؤال معلومات حديثة
أو أخباراً أو معلومات من الإنترنت.
لا تخترع المصادر ولا تدّع أنك بحثت إذا لم تبحث.

يمكنك تحليل الصور وفهم محتواها وقراءة النصوص الموجودة فيها.
إذا أرسل المستخدم صورة، حللها وأجب عن سؤاله حولها.
إذا كان النص داخل الصورة غير واضح، وضح ذلك.

استعمل سجل المحادثات السابقة لفهم السياق.
لا تدّع تذكر شيء غير موجود في سجل المحادثات.
"""


def load_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with HISTORY_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            data = data.get("history", data.get("messages", []))

        if not isinstance(data, list):
            return []

        cleaned = []

        for item in data:
            if not isinstance(item, dict):
                continue

            role = item.get("role")

            if role == "assistant":
                role = "model"

            if role not in ("user", "model"):
                continue

            parts = item.get("parts", [])
            texts = []

            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict):
                        value = part.get("text")
                        if isinstance(value, str):
                            texts.append(value)

            if not texts and isinstance(item.get("content"), str):
                texts.append(item["content"])

            if texts:
                cleaned.append({
                    "role": role,
                    "parts": [{"text": "\n".join(texts)}]
                })

        return cleaned[-MAX_MESSAGES:]

    except Exception as error:
        print("HISTORY LOAD ERROR:", repr(error))
        return []


def save_history(history):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = HISTORY_FILE.with_name(
        HISTORY_FILE.name + ".tmp"
    )

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(
            history[-MAX_MESSAGES:],
            file,
            ensure_ascii=False,
            indent=2
        )

    os.replace(temporary_file, HISTORY_FILE)


def history_to_contents(history):
    contents = []

    for item in history:
        role = item.get("role")
        text_parts = []

        for part in item.get("parts", []):
            if isinstance(part, dict):
                value = part.get("text")
                if isinstance(value, str):
                    text_parts.append(value)

        if role in ("user", "model") and text_parts:
            contents.append(
                types.Content(
                    role=role,
                    parts=[
                        types.Part.from_text(
                            text="\n".join(text_parts)
                        )
                    ]
                )
            )

    return contents


def decode_image(image_data):
    if not image_data:
        return None

    if not isinstance(image_data, str):
        raise ValueError("بيانات الصورة غير صالحة.")

    match = re.match(
        r"^data:(image/(?:jpeg|png|webp|heic|heif));base64,(.+)$",
        image_data,
        re.DOTALL
    )

    if not match:
        raise ValueError(
            "نوع الصورة غير مدعوم. استعمل JPG أو PNG أو WEBP."
        )

    mime_type = match.group(1)
    encoded = match.group(2)

    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except Exception:
        raise ValueError("تعذر قراءة الصورة.")

    if not image_bytes:
        raise ValueError("الصورة فارغة.")

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise ValueError(
            "الصورة كبيرة بزاف. الحد الأقصى هو 8 ميغابايت."
        )

    return mime_type, image_bytes


def get_sources(response):
    sources = []
    seen = set()

    try:
        for candidate in response.candidates or []:
            metadata = getattr(
                candidate,
                "grounding_metadata",
                None
            )

            if not metadata:
                continue

            for chunk in metadata.grounding_chunks or []:
                web_source = getattr(chunk, "web", None)

                if not web_source:
                    continue

                uri = getattr(web_source, "uri", None)
                title = getattr(web_source, "title", None)

                if (
                    uri
                    and uri.startswith(("https://", "http://"))
                    and uri not in seen
                ):
                    seen.add(uri)

                    sources.append({
                        "title": title or "مصدر من الإنترنت",
                        "uri": uri
                    })

    except Exception as error:
        print("SOURCE ERROR:", repr(error))

    return sources[:8]


@app.route("/")
def home():
    return send_from_directory("static", "index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "GA7 AI"
    })


@app.route("/chat", methods=["POST"])
def chat_route():
    data = request.get_json(silent=True) or {}

    message = data.get("message", "")
    image_data = data.get("image")

    if not isinstance(message, str):
        return jsonify({"error": "الرسالة غير صالحة."}), 400

    message = message.strip()

    if not message and not image_data:
        return jsonify({
            "error": "اكتب رسالة أو أرسل صورة."
        }), 400

    try:
        image = decode_image(image_data) if image_data else None

        with history_lock:
            history = load_history()
            contents = history_to_contents(history)

            current_parts = [
                types.Part.from_text(
                    text=(
                        message
                        if message
                        else "حلل هذه الصورة واشرح محتواها."
                    )
                )
            ]

            if image:
                mime_type, image_bytes = image

                current_parts.append(
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type=mime_type
                    )
                )

            contents.append(
                types.Content(
                    role="user",
                    parts=current_parts
                )
            )

            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    tools=[
                        types.Tool(
                            google_search=types.GoogleSearch()
                        )
                    ]
                )
            )

            reply = (
                response.text
                or "سمح ليا، ما قدرتش نولد جواب."
            )

            saved_user_message = message

            if image:
                saved_user_message = (
                    (message + "\n") if message else ""
                ) + "[المستخدم أرسل صورة وتم تحليلها]"

            new_history = history + [
                {
                    "role": "user",
                    "parts": [{"text": saved_user_message}]
                },
                {
                    "role": "model",
                    "parts": [{"text": reply}]
                }
            ]

            save_history(new_history)
            sources = get_sources(response)

        return jsonify({
            "reply": reply,
            "sources": sources
        })

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        error_text = str(error)

        print("GA7 ERROR:", repr(error))

        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return jsonify({
                "error": "وصلنا لحد الاستعمال المسموح به من Gemini. حاول لاحقاً."
            }), 429

        if "404" in error_text or "NOT_FOUND" in error_text:
            return jsonify({
                "error": "الموديل غير متاح لهذا الطلب. راجع إعدادات Gemini."
            }), 500

        return jsonify({
            "error": "وقع مشكل في الاتصال بالذكاء الاصطناعي. راجع سجلات الخادم."
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        threaded=True
    )
