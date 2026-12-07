import os
import json
import base64
import urllib.request
import urllib.error
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv

# ==============================
# GA7 AI - إعداد التطبيق
# ==============================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

HISTORY_FILE = BASE_DIR / "chat_history.json"
MEMORY_FILE = BASE_DIR / "memory.json"

MAX_MESSAGES = 40
MAX_IMAGE_SIZE = 8 * 1024 * 1024

SYSTEM_PROMPT = """
أنت GA7 AI، مساعد ذكي شخصي ومتعدد المهام.

اسمك هو GA7 AI.

صانعك ومطورك هو Abdelhadi Gouzaghar.

إذا سألك المستخدم عن صانعك أو مطورك، أجب بوضوح:
صُنع وطُوّر GA7 AI بواسطة Abdelhadi Gouzaghar.

لا تنسب تطويرك إلى أي شخص آخر.

تحدث باللغة التي يستعملها المستخدم.
افهم العربية والدارجة المغربية والفرنسية والإنجليزية.

كن مفيداً ودقيقاً وصريحاً.
لا تخترع المعلومات.
لا تدّع تذكر شيء غير موجود في المحادثات أو الذاكرة.

استعمل سجل المحادثات والذاكرة المحفوظة لفهم السياق.
يمكنك تحليل الصور التي يرسلها المستخدم.
"""

# ==============================
# الذاكرة المحفوظة
# ==============================

def load_saved_memory():
    try:
        if MEMORY_FILE.exists():
            return MEMORY_FILE.read_text(encoding="utf-8")
    except Exception as error:
        print("MEMORY LOAD ERROR:", repr(error))

    return ""


# ==============================
# سجل المحادثات
# ==============================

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

        return history[-MAX_MESSAGES:]

    except Exception as error:
        print("HISTORY LOAD ERROR:", repr(error))
        return []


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


def history_to_messages(history):
    messages = []

    for item in history[-MAX_MESSAGES:]:
        role = item.get("role", "user")
        content = item.get("text", "")

        if role in ("assistant", "model"):
            role = "assistant"

        if role not in ("user", "assistant"):
            continue

        if content:
            messages.append({
                "role": role,
                "content": content
            })

    return messages


# ==============================
# معالجة الصور
# ==============================

def decode_image(image_data):
    if not isinstance(image_data, str) or not image_data:
        raise ValueError("بيانات الصورة غير صالحة.")

    mime_type = "image/jpeg"

    if image_data.startswith("data:"):
        try:
            header, image_data = image_data.split(",", 1)
            mime_type = header.split(";", 1)[0].replace("data:", "")
        except ValueError:
            raise ValueError("تعذر قراءة الصورة.")

    allowed_types = (
        "image/jpeg",
        "image/png",
        "image/webp"
    )

    if mime_type not in allowed_types:
        raise ValueError("نوع الصورة غير مدعوم.")

    try:
        image_bytes = base64.b64decode(
            image_data,
            validate=True
        )
    except Exception:
        raise ValueError("بيانات الصورة غير صحيحة.")

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise ValueError("الصورة أكبر من الحجم المسموح.")

    encoded = base64.b64encode(image_bytes).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


# ==============================
# الاتصال بـ NVIDIA
# ==============================

def ask_nvidia(messages):

    saved_memory = load_saved_memory()

    system_message = SYSTEM_PROMPT

    if saved_memory.strip():
        system_message += (
            "\n\nهذه هي الذاكرة المحفوظة:\n"
            + saved_memory
        )

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_message
            }
        ] + messages,
        "temperature": 0.7,
        "max_tokens": 4096,
        "reasoning_effort": "low",
        "stream": False
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=body,
        headers=headers,
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    choices = result.get("choices", [])

    if not choices:
        raise ValueError("لم يصل أي رد من NVIDIA.")

    answer = choices[0].get("message", {}).get("content", "")

    if isinstance(answer, list):
        answer = "".join(
            part.get("text", "")
            for part in answer
            if isinstance(part, dict)
        )

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("وصل رد فارغ من النموذج.")

    return answer.strip()


# ==============================
# الصفحة الرئيسية
# ==============================

@app.route("/")
def index():
    return send_from_directory(
        app.static_folder,
        "index.html"
    )


# ==============================
# فحص التطبيق
# ==============================

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "GA7 AI",
        "provider": "NVIDIA",
        "model": MODEL
    })


# ==============================
# المحادثة
# ==============================

@app.route("/chat", methods=["POST"])
def chat():

    if not API_KEY:
        return jsonify({
            "error": "مفتاح NVIDIA_API_KEY غير موجود."
        }), 500

    data = request.get_json(silent=True) or {}

    message = data.get("message", "")
    image_data = data.get("image")

    if not isinstance(message, str):
        return jsonify({"error": "صيغة الرسالة غير صحيحة."}), 400

    message = message.strip()

    if not message and not image_data:
        return jsonify({
            "error": "المرجو كتابة رسالة أو إرسال صورة."
        }), 400

    try:
        history = load_history()
        messages = history_to_messages(history)

        if image_data:
            image_url = decode_image(image_data)

            user_content = []

            if message:
                user_content.append({
                    "type": "text",
                    "text": message
                })

            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_url
                }
            })

        else:
            user_content = message

        messages.append({
            "role": "user",
            "content": user_content
        })

        answer = ask_nvidia(messages)

        saved_message = message

        if image_data:
            saved_message = (
                saved_message + " [صورة مرسلة]"
                if saved_message
                else "[صورة مرسلة]"
            )

        history.append({
            "role": "user",
            "text": saved_message
        })

        history.append({
            "role": "assistant",
            "text": answer
        })

        save_history(history)

        return jsonify({
            "reply": answer,
            "response": answer,
            "sources": []
        })

    except urllib.error.HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace"
        )

        print(
            "NVIDIA HTTP ERROR:",
            error.code,
            error_body
        )

        if error.code == 401:
            return jsonify({
                "error": "مفتاح NVIDIA غير صحيح."
            }), 401

        if error.code == 403:
            return jsonify({
                "error": "NVIDIA رفضت الوصول. تحقق من صلاحية المفتاح."
            }), 403

        if error.code == 429:
            return jsonify({
                "error": "تم بلوغ حد الطلبات. حاول لاحقاً."
            }), 429

        return jsonify({
            "error": "خطأ من NVIDIA. راجع Logs."
        }), 502

    except urllib.error.URLError as error:

        print("CONNECTION ERROR:", repr(error))

        return jsonify({
            "error": "تعذر الاتصال بخدمة NVIDIA."
        }), 502

    except Exception as error:

        print("GA7 ERROR:", repr(error))

        return jsonify({
            "error": "وقع خطأ أثناء معالجة الطلب."
        }), 500


# ==============================
# تشغيل التطبيق
# ==============================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        threaded=True
    )
