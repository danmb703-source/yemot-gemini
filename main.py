import os
import re
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from google import genai
from google.genai import types

app = FastAPI(title="Yemot HaMashiach Gemini Voice Server")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# זיכרון זמני לשיחות פעילות לפי מזהה שיחה (ApiCallId)
conversations: dict[str, list[types.Content]] = {}

SYSTEM_PROMPT = (
    "אתה עוזר קולי בשיחת טלפון בעברית. "
    "ענה בקצרה, בצורה טבעית וברורה להקראה. "
    "אל תשתמש בכוכביות, מרקדאון, רשימות או סימנים מיוחדים."
)


def clean_for_yemot(text: str) -> str:
    """ניקוי תווים שעלולים לשבור את תחביר התשובה של ימות המשיח."""
    text = re.sub(r"[*#_`~\[\]=&]", " ", text)
    text = text.replace("\n", ". ").strip()
    return text[:800]


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok"}


@app.api_route("/yemot", methods=["GET", "POST"])
async def yemot_handler(request: Request):
    if client is None:
        return PlainTextResponse(
            "id_list_message=t-חסר מפתח גמיני בהגדרות השרת"
        )

    params = dict(request.query_params)
    call_id = params.get("ApiCallId", "default")
    user_text = params.get("user_text", "").strip()

    # כניסה ראשונה לשלוחה
    if not user_text:
        conversations[call_id] = []
        return PlainTextResponse(
            "read=t-שלום, כאן גמיני. במה אפשר לעזור?=user_text,no,voice"
        )

    history = conversations.setdefault(call_id, [])
    history.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_text)])
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=250,
            ),
        )
        reply = clean_for_yemot(response.text or "לא הצלחתי להבין, נסה שוב.")
    except Exception:
        reply = "אירעה שגיאה בחיבור לגמיני, נסה לשאול שוב."

    history.append(
        types.Content(role="model", parts=[types.Part.from_text(text=reply)])
    )

    # שמירה על היסטוריה קצרה כדי לחסוך בזיכרון ובתגובה מהירה
    if len(history) > 20:
        conversations[call_id] = history[-20:]

    return PlainTextResponse(f"read=t-{reply}=user_text,no,voice")