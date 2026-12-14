import os
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from google import genai
from google.genai import types

app = FastAPI(title="Yemot Gemini Voice Bot")

# שמירת היסטוריית שיחה לפי מזהה שיחה (ApiCallId)
sessions: dict[str, list[types.Content]] = {}

SYSTEM_INSTRUCTION = (
    "אתה עוזר קולי חכם וברור בעברית עבור מערכת טלפון של ימות המשיח. "
    "ענה תמיד בקצרה, בטבעיות ובפשטות, בלי סימני פיסוק מיוחדים, בלי כוכביות ובלי רשימות ארוכות, "
    "כדי שהקראה קולית בטלפון תהיה ברורה ונוחה להאזנה."
)

# פורמט תקני של פקודת read בימות המשיח: read=t-טקסט=שם_משתנה,פרמטרים
READ_SUFFIX = "user_text,no,voice"
GEMINI_TIMEOUT_SECONDS = 75


def get_gemini_client() -> genai.Client | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


@app.get("/")
@app.head("/")
async def root():
    return PlainTextResponse("ok", status_code=200)


@app.get("/health")
@app.head("/health")
async def health():
    return PlainTextResponse('{"status":"ok"}', media_type="application/json", status_code=200)


async def ask_gemini(call_id: str, user_text: str) -> str:
    client = get_gemini_client()
    if client is None:
        return "חסר מפתח גמיני בהגדרות השלוחה"

    history = sessions.setdefault(call_id, [])
    history.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_text)],
        )
    )

    if len(history) > 12:
        history[:] = history[-12:]

    def _call_model() -> str:
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.7,
            ),
        )
        return (response.text or "").strip()

    try:
        reply = await asyncio.wait_for(
            asyncio.to_thread(_call_model),
            timeout=GEMINI_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return "המערכת נדרשה לזמן ארוך יותר מהרגיל להתעורר. אנא אמור שוב את שאלתך."
    except Exception:
        return "אירעה תקלה זמנית בפנייה לבינה המלאכותית. אנא נסה שוב."

    if not reply:
        reply = "לא הצלחתי להבין. אנא אמור שוב."

    history.append(
        types.Content(
            role="model",
            parts=[types.Part.from_text(text=reply)],
        )
    )
    return reply


@app.api_route("/yemot", methods=["GET", "POST"])
async def yemot_webhook(request: Request):
    params = dict(request.query_params)
    if request.method == "POST":
        try:
            form_data = await request.form()
            for key, value in form_data.items():
                params[str(key)] = str(value)
        except Exception:
            pass

    call_id = (
        params.get("ApiCallId")
        or params.get("ApiYFCallId")
        or params.get("ApiPhone")
        or "default_call"
    )

    # טיפול בניתוק השיחה או יציאה מהשלוחה לפי פרמטרי ימות המשיח
    if params.get("hangup") == "yes" or (params.get("ApiHangupExtension") or "").strip():
        sessions.pop(call_id, None)
        return PlainTextResponse("ok", status_code=200)

    if get_gemini_client() is None:
        return PlainTextResponse("id_list_message=t-חסר מפתח גמיני בהגדרות השלוחה", status_code=200)

    user_text = (params.get("user_text") or "").strip()

    # כניסה ראשונה לשלוחה: פתיח וקבלת קלט קולי בפקודת read אחת
    if not user_text:
        greeting = "שלום כאן גמיני. במה אפשר לעזור?"
        return PlainTextResponse(
            f"read=t-{greeting}={READ_SUFFIX}",
            status_code=200,
        )

    reply = await ask_gemini(call_id=call_id, user_text=user_text)
    return PlainTextResponse(
        f"read=t-{reply}={READ_SUFFIX}",
        status_code=200,
    )
