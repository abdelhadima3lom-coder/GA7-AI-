import os
import json
import base64
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
from google import genai
from google.genai import types

# إعداد المسارات
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__, static_folder="static")

# إعداد Gemini
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-2.5-flash-lite"

if not API_KEY:
    print("WARNING: GEMINI_API_KEY is missing")

client = genai.Client(api_key=API_KEY) if API_KEY else None

# إعداد الذاكرة وسجل المحادثات
HISTORY_FILE = BASE_DIR / "chat_history.json"
MEMORY_FILE = BASE_DIR / "memory.json"

MAX_MESSAGES = 40
MAX_IMAGE_SIZE = 8 * 1024 * 1024

SYSTEM_PROMPT = """
أنت GA7 AI، مساعد ذكي شخصي ومتعدد المهام.

اسمك هو GA7 AI.

صانعك ومطورك هو Abdelhadi Gouzaghar.

إذا سألك أي مستخدم عن صانعك أو مطورك،
أجب بوضوح:
صُنع وطُوّر GA7 AI بواسطة Abdelhadi Gouzaghar.

لا تنسب تطويرك إلى أي شخص آخر.

تحدث مع المستخدم باللغة التي يستعملها،
وافهم العربية والدارجة المغربية والفرنسية والإنجليزية.

كن مفيداً ودقيقاً وصريحاً.
لا تخترع المعلومات ولا تدّعي أنك تتذكر شيئاً غير موجود في سجل المحادثات.

استعمل سجل المحادثات السابقة لفهم السياق ومواصلة النقاش.
"""

# تحميل سجل المحادثات
def load_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            history = data
        elif isinstance(data, dict):
            history = data.get("history", data.get("messages", []))
        else:
            history = []

        for item in history:
            if item.get("role") == "assistant":
                item["role"] = "model"

        return history[-MAX_MESSAGES:]

    except Exception as error:
        print("HISTORY LOAD ERROR:", repr(error))
        return []


# حفظ سجل المحادثات
def save_history(history):
    try:
        temp_file = HISTORY_FILE.with_suffix(".tmp")

        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(
                history[-MAX_MESSAGES:],
                f,
                ensure_ascii=False,
                indent=2
            )

        os.replace(temp_file, HISTORY_FILE)

    except Exception as error:
        print("HISTORY SAVE ERROR:", repr(error))


# تحويل السجل إلى محتوى Gemini
def history_to_contents(history):
    contents = []

    for item in history[-MAX_MESSAGES:]:
        role = item.get("role", "user")
        text = item.get("text", "")

        if role not in ("user", "model"):
            continue

        if text:
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=text)]
                )
            )

    return contents


# قراءة الصورة المرسلة
def decode_image(image_data):
    if not image_data:
        return None

    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(
            image_data,
            validate=True
        )

        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise ValueError("الصورة أكبر من الحجم المسموح به.")

        return image_bytes

    except Exception as error:
        print("IMAGE ERROR:", repr(error))
        raise ValueError("تعذر قراءة الصورة المرسلة.")


# الصفحة الرئيسية
@app.route("/")
def index():
    return send_from_directory(
        app.static_folder,
        "index.html"
    )


# فحص حالة التطبيق
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "GA7 AI",
        "model": MODEL
    })


# المحادثة
@app.route("/chat", methods=["POST"])
def chat():

    if client is None:
        return jsonify({
            "error": "مفتاح Gemini API غير موجود."
        }), 500

    data = request.get_json(silent=True) or {}

    message = data.get("message", "").strip()
    image_data = data.get("image")

    if not message and not image_data:
        return jsonify({
            "error": "المرجو كتابة رسالة أو إرسال صورة."
        }), 400

    try:
        history = load_history()

        # تجهيز محتوى الطلب
        current_parts = []

        if message:
            current_parts.append(
                types.Part.from_text(text=message)
            )

        if image_data:
            image_bytes = decode_image(image_data)

            mime_type = "image/jpeg"

            if image_data.startswith("data:image/png"):
                mime_type = "image/png"
            elif image_data.startswith("data:image/webp"):
                mime_type = "image/webp"

            current_parts.append(
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=mime_type
                )
            )

        contents = history_to_contents(history)

        contents.append(
            types.Content(
                role="user",
                parts=current_parts
            )
        )

        # إرسال الطلب إلى Gemini
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.7,
                max_output_tokens=2048
            )
        )

        answer = response.text

        if not answer:
            return jsonify({
                "error": "لم يصلني رد من Gemini. حاول مرة أخرى."
            }), 502

        # حفظ المحادثة
        history.append({
            "role": "user",
            "text": message if message else "[صورة مرسلة]"
        })

        history.append({
            "role": "model",
            "text": answer
        })

        save_history(history)

        return jsonify({
            "reply": answer,
            "response": answer,
            "sources": []
        })

    except Exception as error:
        print("GA7 ERROR:", repr(error))

        error_text = str(error).lower()

        if "429" in error_text or "resource_exhausted" in error_text:
            return jsonify({
                "error": "تم بلوغ حصة استعمال Gemini API. حاول لاحقاً أو تحقق من حدود الحصة."
            }), 429

        if "api_key" in error_text or "unauthorized" in error_text:
            return jsonify({
                "error": "تحقق من صحة GEMINI_API_KEY."
            }), 401

        return jsonify({
            "error": "وقع خطأ أثناء معالجة طلبك. حاول مرة أخرى."
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        threaded=True
    )
