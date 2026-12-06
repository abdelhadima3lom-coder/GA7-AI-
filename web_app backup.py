import os
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
from google import genai

load_dotenv()

app = Flask(__name__, static_folder="static")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY غير موجود في ملف .env")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"

@app.route("/")
def home():
    return send_from_directory("static", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        message = data.get("message", "").strip()

        if not message:
            return jsonify({"error": "اكتب رسالة أولا"}), 400

        prompt = f"""
أنت GA7 AI، مساعد ذكي شخصي.
اسمك GA7 AI، وصانعك هو عبد الهادي.
أجب بوضوح وبأسلوب ودود، وافهم اللغة العربية والدارجة المغربية.

رسالة المستخدم:
{message}
"""

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        return jsonify({"reply": response.text})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)