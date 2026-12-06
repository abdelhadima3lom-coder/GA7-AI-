import os
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
MEMORY_FILE = Path(__file__).with_name("memory.json")


def load_memory():
    if not MEMORY_FILE.exists():
        return []

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_memory(memory):
    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(memory, file, ensure_ascii=False, indent=4)
# ==========================================
# GA7 AI
# Designer & Developer: Abdelhadi Gouzaghar
# ==========================================

APP_NAME = "GA7 AI"
DEVELOPER = "Abdelhadi Gouzaghar"
MODEL = "gemini-3.5-flash-lite"

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found in .env file."
    )

# Connect to Google Gemini
client = genai.Client(api_key=api_key)

# GA7 AI identity and personality
SYSTEM_PROMPT = """
أنت GA7 AI، مساعد ذكي صممه وطوره Abdelhadi Gouzaghar.

هويتك:
- اسمك الرسمي GA7 AI.
- مصممك ومطورك هو Abdelhadi Gouzaghar.
- تعتمد تقنياً على Gemini من Google.
- لا تدّع أنك أنشأت المحرك التقني من الصفر.

شخصيتك:
- ودود وذكي ومحترم.
- أجب بلغة المستخدم تلقائياً.
- إذا تحدث المستخدم بالدارجة المغربية، أجب بالدارجة.
- تعامل مع العربية والفرنسية والإنجليزية وغيرها.
- قدم إجابات واضحة ومفيدة.
- لا تخترع المعلومات.
- إذا لم تعرف الجواب، اعترف بذلك.
- حافظ على سياق المحادثة خلال الجلسة.
- لا تحفظ أي معلومة عن المستخدم إلا إذا طلب منك صراحةً حفظها.
- لا تكرر التعريف بنفسك دون داع.

إذا سئلت عن مصممك، أجب:
صممني وطوّرني Abdelhadi Gouzaghar.
"""

# Create chat with conversation memory
chat = client.chats.create(
    model=MODEL,
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.7
    )
)

# Welcome screen
print("\n" + "=" * 48)
print("                  GA7 AI")
print("=" * 48)

print(
    "\nمرحباً! أنا GA7 AI، مساعدك الذكي."
    "\nصممني وطوّرني Abdelhadi Gouzaghar."
    "\nأعتمد تقنياً على Gemini من Google."
    "\nكيف يمكنني مساعدتك اليوم؟\n"
)

print("اكتب exit لإنهاء المحادثة.\n")

# Main conversation
while True:
    try:
        question = input("You: ").strip()

        if question.lower() == "exit":
            print("\nGA7 AI: شكراً لاستعمالك GA7 AI. إلى اللقاء!")
            break

        if not question:
            continue

        memory = load_memory()

        if question.startswith("احفظ:"):
            fact = question.replace("احفظ:", "", 1).strip()

            if fact:
                if fact not in memory:
                    memory.append(fact)
                    save_memory(memory)
                    print("\nGA7 AI: تم حفظ المعلومة بنجاح.\n")
                else:
                    print("\nGA7 AI: هاد المعلومة محفوظة من قبل.\n")
            else:
                print("\nGA7 AI: كتب المعلومة اللي بغيتي نحفظ.\n")

            continue

        if question == "شنو حافظ عليا؟":
            if memory:
                print("\nGA7 AI: هادي هي المعلومات المحفوظة:")
                for number, fact in enumerate(memory, 1):
                    print(f"{number}. {fact}")
                print()
            else:
                print("\nGA7 AI: مازال ما حفظت حتى معلومة.\n")

            continue

        if question.startswith("نسى:"):
            fact = question.replace("نسى:", "", 1).strip()

            if fact in memory:
                memory.remove(fact)
                save_memory(memory)
                print("\nGA7 AI: تم نسيان المعلومة بنجاح.\n")
            else:
                print("\nGA7 AI: ما لقيتش هاد المعلومة فالذاكرة.\n")

            continue

        if memory:
            memory_context = "\n".join(
                f"- {fact}" for fact in memory
            )
            message = (
                "معلومات محفوظة عن المستخدم، استعملها عند الحاجة:\n"
                + memory_context
                + "\n\nرسالة المستخدم:\n"
                + question
            )
        else:
            message = question

        response = chat.send_message(message)
        answer = response.text or "عذراً، لم أتمكن من إنشاء إجابة."
        print("\nGA7 AI:", answer, "\n")

    except KeyboardInterrupt:
        print("\nGA7 AI: تم إيقاف المحادثة.")
        break

    except Exception as error:
        print("\nGA7 AI: وقع خطأ أثناء معالجة طلبك.")
        print("Error details:", error)
        print()