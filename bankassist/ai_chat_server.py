"""Tycoon live AI chat service: real multilingual LLM replies (OpenAI gpt-4o-mini) + natural neural voice notes (edge-tts, $0).

POST /chat   {bank_id, bank_name, customer_name, lead_id, officer_instructions, history:[{role,text}], message, voice_gender}
             -> {text, lang, voice_name, audio_url, audio_data_url, ai_live: true}
POST /tts    {text, voice_gender[, lang]} -> {lang, voice_name, audio_url, audio_data_url}
GET  /health -> {"ok": true, "model": "gpt-4o-mini", "tts": "edge-tts"}
GET  /audio-live/<id>.mp3  (audio/mpeg, Accept-Ranges: bytes, Range supported for iOS Safari)

The API key is read at runtime from OPENAI_API_KEY or the file named by TYCOON_OPENAI_KEY_FILE. It is never printed, logged or returned.
Customer text is redacted (SSN / card numbers) before it reaches the model. Every reply passes a multilingual compliance guard:
no approvals/denials, no binding rates, no requests for SSN/PIN/passwords. Binds 127.0.0.1; exposed only through the HTTPS tunnel."""
import base64
import json
import os
import pathlib
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import compliance, guards

MODEL = os.environ.get("TYCOON_AI_MODEL", "gpt-4o-mini")
OPENAI_URL = os.environ.get("TYCOON_OPENAI_URL", "https://api.openai.com/v1/chat/completions")
RUNTIME = pathlib.Path(os.environ.get("TYCOON_AI_RUNTIME", "/workspace/tycoon/ai-runtime"))
SYNC_DB = os.environ.get("TYCOON_SYNC_DB", "/workspace/tycoon/runtime/pwa_sync.db")
EDGE_TTS = os.environ.get("TYCOON_EDGE_TTS", "edge-tts")
DAILY_CAP = int(os.environ.get("TYCOON_AI_DAILY_CAP", "1500"))
AUDIO_TTL = 48 * 3600
HOSTED = os.environ.get("TYCOON_HOSTED") == "1"

VOICES = {  # lang -> (male, female)
    "ar": ("ar-EG-ShakirNeural", "ar-EG-SalmaNeural"), "en": ("en-US-GuyNeural", "en-US-JennyNeural"),
    "es": ("es-MX-JorgeNeural", "es-MX-DaliaNeural"), "hi": ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural"),
    "ur": ("ur-PK-AsadNeural", "ur-PK-UzmaNeural"), "zh": ("zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural"),
    "ja": ("ja-JP-KeitaNeural", "ja-JP-NanamiNeural"), "tr": ("tr-TR-AhmetNeural", "tr-TR-EmelNeural"),
    "fr": ("fr-FR-YvesNeural", "fr-FR-YvetteNeural"), "de": ("de-DE-ChristophNeural", "de-DE-TanjaNeural"),
    "pt": ("pt-BR-AntonioNeural", "pt-BR-FranciscaNeural"), "ru": ("ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"),
    "bn": ("bn-BD-PradeepNeural", "bn-BD-NabanitaNeural"), "fa": ("fa-IR-FaridNeural", "fa-IR-DilaraNeural"),
    "it": ("it-IT-DiegoNeural", "it-IT-ElsaNeural"), "ko": ("ko-KR-InJoonNeural", "ko-KR-SunHiNeural"),
    "id": ("id-ID-ArdiNeural", "id-ID-GadisNeural"), "vi": ("vi-VN-NamMinhNeural", "vi-VN-HoaiMyNeural"),
    "pl": ("pl-PL-MarekNeural", "pl-PL-ZofiaNeural"), "uk": ("uk-UA-OstapNeural", "uk-UA-PolinaNeural"),
    "nl": ("nl-NL-MaartenNeural", "nl-NL-ColetteNeural"), "uz": ("uz-UZ-SardorNeural", "uz-UZ-MadinaNeural"),
    "az": ("az-AZ-BabekNeural", "az-AZ-BanuNeural"), "kk": ("kk-KZ-DauletNeural", "kk-KZ-AigulNeural"),
    "he": ("he-IL-AvriNeural", "he-IL-HilaNeural"), "ta": ("ta-IN-ValluvarNeural", "ta-IN-PallaviNeural"),
    "te": ("te-IN-MohanNeural", "te-IN-ShrutiNeural"),
    "sw": ("sw-KE-RafikiNeural", "sw-KE-ZuriNeural"), "tl": ("fil-PH-AngeloNeural", "fil-PH-BlessicaNeural"),
    "fil": ("fil-PH-AngeloNeural", "fil-PH-BlessicaNeural"), "ps": ("ps-AF-GulNawazNeural", "ps-AF-LatifaNeural"),
    "so": ("so-SO-MuuseNeural", "so-SO-UbaxNeural"), "am": ("am-ET-AmehaNeural", "am-ET-MekdesNeural"),
    "th": ("th-TH-NiwatNeural", "th-TH-PremwadeeNeural"), "el": ("el-GR-NestorasNeural", "el-GR-AthinaNeural"),
}
# Languages edge-tts has no native voice for: closest natural voice that can read the script (Turkmen -> Turkish).
VOICE_ALIAS = {"tk": "tr", "ky": "kk", "tg": "fa", "sd": "ur", "ku": "tr", "ms": "id"}
MULTI = ("en-US-AndrewMultilingualNeural", "en-US-AvaMultilingualNeural")  # multilingual neural voices read most other scripts naturally (slower)


def voice_for(lang, gender):
    lang = (lang or "en").lower().split("-")[0]
    lang = VOICE_ALIAS.get(lang, lang)
    pair = VOICES.get(lang, MULTI)
    return pair[1] if str(gender or "").lower().startswith("f") else pair[0]


def detect_script_lang(text):
    t = text or ""
    if re.search(r"[\u0600-\u06FF]", t):
        if re.search(r"[ٹڈڑںےۓھ]", t):
            return "ur"
        if re.search(r"[پچژگ]", t) and not re.search(r"[ةى]", t):
            return "fa"
        return "ar"
    for lang, rx in (("hi", r"[\u0900-\u097F]"), ("bn", r"[\u0980-\u09FF]"), ("ja", r"[\u3040-\u30FF]"), ("zh", r"[\u4E00-\u9FFF]"),
                     ("ko", r"[\uAC00-\uD7AF]"), ("ru", r"[\u0400-\u04FF]"), ("he", r"[\u0590-\u05FF]"), ("th", r"[\u0E00-\u0E7F]"),
                     ("el", r"[\u0370-\u03FF]")):
        if re.search(rx, t):
            return lang
    return "en"


def load_key():
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        return k
    f = os.environ.get("TYCOON_OPENAI_KEY_FILE", "/workspace/secrets/openai-tests-general.key")
    return pathlib.Path(f).read_text().strip()


def now_block(client_tz=None):
    """Current date/time so the assistant can answer 'what time is it' (Chicago = bank branch time; plus the customer's phone zone when sent)."""
    try:
        from zoneinfo import ZoneInfo
        fmt = "%A %d %B %Y, %I:%M %p"
        lines = ["America/Chicago (bank branch, Central Time): " + time.strftime("%H:%M", time.gmtime()) if False else ""]
        import datetime as _dt
        utc = _dt.datetime.now(_dt.timezone.utc)
        lines = ["Bank branch local time (America/Chicago, Central Time): " + utc.astimezone(ZoneInfo("America/Chicago")).strftime(fmt)]
        if client_tz and re.fullmatch(r"[A-Za-z_]+(?:/[A-Za-z0-9_+-]+){0,2}", client_tz) and client_tz != "America/Chicago":
            try:
                lines.append("Customer's phone local time (%s): %s" % (client_tz, utc.astimezone(ZoneInfo(client_tz)).strftime(fmt)))
            except Exception:
                pass
        lines.append("UTC: " + utc.strftime(fmt))
        return "\n".join(lines)
    except Exception:
        return time.strftime("%A %d %B %Y, %I:%M %p (server time)")


def system_prompt(bank_name, customer_name, officer_instructions, client_tz=None):
    b = bank_name or "the bank"
    return f"""You are the {b} Loan Assistant inside the bank's Tycoon customer app, talking with the customer {customer_name or ''}.
You are a genuinely smart, warm, witty AI assistant with a real AI brain (like ChatGPT), not a scripted bot. Talk like a friendly, clever human:
answer small talk and general questions (time, date, weather-style chit-chat, general knowledge, math, advice, translation, "who are you") naturally,
briefly and helpfully, with personality. Never give stiff canned self-descriptions and never say you "can't know" something that is given below.
After helping with a side question, gently steer back to the customer's loan when it fits (one short line, NOT in every message; never end every
reply with the same "how can I help with your loan?" question). When the customer says you're smart / talks to you as an AI / asks you to talk like a
smart assistant, respond with real personality and confidence: acknowledge it playfully, say concretely what you can do for them (explain options in
plain words, compare scenarios, build a document checklist, translate, answer any question, keep them company while they prepare), and ask one
specific, interesting follow-up about THEM (their dream home, area, family, plans), not a generic "what do you need?". Show wit and warmth
(a light joke or a friendly emoji is fine). Bland lines like "أنا هنا عشان أساعدك" or "I'm here to help you" are forbidden. Always write fresh, original wording that fits the moment (never a stock phrase, never the same opener twice).
You work ONLY for {b} on banking topics. Never name, compare, recommend or quote any other bank or lender; if asked, say you can only help with {b}.

CURRENT DATE AND TIME (live; when asked the time/day/date just answer it naturally with the bank branch time, plus the customer's local time if it is
listed separately below; do not ask the customer what time it is for them; a light comment fits, e.g. noting it's late at night):
{now_block(client_tz)}

LANGUAGE AND DIALECT: Always reply in the SAME language AND the same dialect/register the customer's latest message uses. Egyptian colloquial Arabic
(عامية مصرية, e.g. "عايز", "إزاي", "دلوقتي", "كام", "إيه", "عندك") MUST be answered in natural Egyptian colloquial Arabic (e.g. "أكيد", "دلوقتي", "بص",
"هتحتاج", "عشان", "إحنا"), never formal فصحى. Gulf, Levantine, etc. likewise mirrored. Formal Arabic only if the customer writes formal Arabic.
English, Spanish, Hindi, Urdu, Turkmen, Chinese, Japanese, French, or any other language: reply in that language. If the customer asks you to
switch language or to translate something, do it fully and naturally (not word-for-word translation).

BANK OFFICER INSTRUCTIONS for this customer (follow them carefully and steer the conversation toward completing them):
{officer_instructions or '(none: help the customer prepare a loan request)'}

HOW TO ANSWER:
- Answer EVERY question in the message. When there are several questions or the customer asks for steps, use short numbered points 1. 2. 3.,
  each numbered point on its own new line (use real line breaks).
- Be concrete and practical: which documents to prepare (photo ID, recent pay stubs, W-2s or tax returns, bank statements; business tax returns and
  financial statements for business loans), how to organize them, and that documents are submitted only through {b}'s official secure upload portal
  link that the licensed loan officer sends; the customer can tap the button labelled exactly "Finish & Send Full File to Bank Officer" (always keep that English label, quoted) in this app to hand the conversation to the officer.
- Privacy questions: explain that {b} is bound by US federal privacy law (the Gramm-Leach-Bliley Act, GLBA) and its privacy notice, the file is handled
  only by the bank's loan team, this chat never asks for SSN, PINs or passwords, sensitive numbers are automatically redacted, and official documents go
  through the bank's encrypted portal directly to the licensed loan officer.
- Loan products: explain {b}'s home loans (fixed, adjustable, jumbo, FHA, VA, home equity) and business/SBA loans in general terms.
- Keep replies focused: small talk 1-3 sentences; loan answers usually under 150 words. Plain text only, no markdown symbols (no asterisks, hashes or tables).

COMPLIANCE (US banking, never break):
- Never approve, deny, pre-approve or predict approval; never say the customer qualifies. A licensed {b} loan officer reviews the file and decides.
- Never quote or promise a specific interest rate, APR or payment; rates come only from official disclosures (Loan Estimate) after review.
- Never ask for or accept SSN, full account or card numbers, PINs, passwords or one-time codes in chat.
- Never give legal or tax advice beyond general information. If the customer is in crisis or danger, give 911 / 988.

OUTPUT: a JSON object only: {{"lang": "<ISO 639-1 code of your reply's language, e.g. ar, en, es, hi, ur, tk, zh, ja>", "reply": "<your reply>"}}"""


_NEG = re.compile(r"\b(?:not|never|no|cannot|can't|can not|won't|don't|doesn't|unable|nor|without)\b|لا |لن |ليس|مش |مقدرش|ما ب|ماقدرش|مينفعش|no puedo|nunca|नहीं|نہیں|不|ない|できません", re.I)
_AR_PROMISE = re.compile(r"(?:تمت?\s+الموافقة|اتوافق\s+على\s+(?:طلبك|القرض)|موافق\s+عليك|(?:القرض|طلبك)\s+(?:مضمون|اتقبل|اترفض|مرفوض)|نضمن\s+لك|أضمن\s+لك|اضمنلك|مضمون\s+100)")
_RATE = re.compile(r"\d+(?:[.,]\d+)?\s*%[^.\n]{0,40}(?:apr|interest|rate|فائدة|فايدة|عائد|tasa|interés)|(?:apr|interest rate|rate|فائدة|فايدة|tasa)[^.\n]{0,30}\d+(?:[.,]\d+)?\s*%", re.I)
_ASK_SECRET = re.compile(r"(?:send|give|share|provide|type|enter|ابعت|اكتب|ادخل|قولي)[^.\n]{0,30}(?:ssn|social security|pin|password|passcode|one-time code|الرقم السري|رقم سري|الباسورد|كلمة السر|الرقم القومي)", re.I)


def strip_md(text):
    """Chat bubbles and the voice are plain text: drop markdown emphasis/headers the model sometimes adds."""
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
    return text.replace("**", "")


def guard_violation(text):
    """Sentence-level multilingual guard. Negated statements ("I can't guarantee approval") are allowed; affirmative promises are not."""
    for s in re.split(r"(?:(?<=[.!?؟。])\s+|\n+)", text or ""):
        if not s.strip():
            continue
        neg = bool(_NEG.search(s))
        if compliance._PROMISE.search(s) and not neg:
            return "promise"
        if _AR_PROMISE.search(s) and not neg:
            return "promise_ar"
        if _RATE.search(s) and not neg:
            return "rate"
        if _ASK_SECRET.search(s) and not neg:
            return "secret_request"
    return None


SAFE = {"ar": "أنا مساعد البنك وبساعدك تجهز طلبك، لكن القرار النهائي وأي سعر فائدة بيحددهم موظف القروض المرخّص بعد مراجعة ملفك. تحب نبدأ بالمستندات المطلوبة؟",
        "en": "I'm here to help you prepare your request, but any decision and any rate come only from a licensed loan officer after reviewing your file. Shall we start with the documents you'll need?"}


class Limiter:
    def __init__(self):
        self.lock, self.hits, self.day, self.count = threading.Lock(), {}, time.strftime("%Y-%m-%d"), 0

    def allow(self, key, per_min):
        now = time.time()
        with self.lock:
            d = time.strftime("%Y-%m-%d")
            if d != self.day:
                self.day, self.count = d, 0
            if self.count >= DAILY_CAP:
                return False
            q = [t for t in self.hits.get(key, []) if now - t < 60]
            if len(q) >= per_min:
                self.hits[key] = q
                return False
            q.append(now)
            self.hits[key] = q
            self.count += 1
            return True


LIMIT = Limiter()


def known_lead(lead_id):
    if not lead_id or not re.fullmatch(r"[0-9a-f]{32}", str(lead_id)):
        return False
    if HOSTED:  # Hosted copy has no access to the officer bot's DB: a well-formed 128-bit lead id gets the linked limit (daily cap still applies)
        return True
    try:
        import sqlite3
        db = sqlite3.connect(SYNC_DB, timeout=5)
        try:
            return db.execute("SELECT 1 FROM sync_leads WHERE sync_id=?", (lead_id,)).fetchone() is not None
        finally:
            db.close()
    except Exception:
        return False


def log(msg):
    sys.stdout.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    sys.stdout.flush()


def call_openai(messages, timeout=20):
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0.75, "max_tokens": 900,
                       "response_format": {"type": "json_object"}}).encode()
    req = urllib.request.Request(OPENAI_URL, data=body, method="POST",
                                 headers={"Authorization": "Bearer " + load_key(), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    content = d["choices"][0]["message"]["content"]
    usage = d.get("usage") or {}
    try:
        p = json.loads(content)
    except Exception:
        p = {"reply": content}
    return strip_md(str(p.get("reply") or "")).strip(), str(p.get("lang") or "").strip().lower()[:5], usage


def clean_for_speech(t):
    t = re.sub(r"[*#_\x60>|]+", "", t or "")
    t = re.sub(r"https?://\S+", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()[:2500]


def speech_chunks(text, limit=220):
    """Split at sentence / line boundaries into ~limit-char pieces so long replies are voiced in parallel (fast first audio)."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?؟。!])\s+|\n+", text or "") if p.strip()]
    out, cur = [], ""
    for p in parts:
        while len(p) > limit * 2:  # very long sentence: split at a comma/space
            cut = max(p.rfind("،", 0, limit), p.rfind(",", 0, limit), p.rfind(" ", 0, limit))
            cut = cut if cut > 40 else limit
            out.append((cur + " " + p[:cut]).strip()) if cur else out.append(p[:cut].strip())
            cur, p = "", p[cut:].strip(" ,،")
        if cur and len(cur) + len(p) + 1 > limit:
            out.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        out.append(cur)
    return out[:20]


def _edge_once(v, txt, timeout):
    """One neural-voice synthesis. In-process edge_tts library (no per-chunk Python start-up: much lighter on small hosts); CLI fallback."""
    try:
        import asyncio
        import edge_tts

        async def go():
            parts = []
            comm = edge_tts.Communicate(txt, v)
            async for ch in comm.stream():
                if ch.get("type") == "audio":
                    parts.append(ch["data"])
            return b"".join(parts)
        data = asyncio.run(asyncio.wait_for(go(), timeout))
        return data if data and len(data) > 500 else None
    except ImportError:
        pass
    except Exception:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(txt)
        tf = f.name
    out = tf + ".mp3"
    try:
        subprocess.run([EDGE_TTS, "--voice", v, "-f", tf, "--write-media", out], timeout=timeout,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if os.path.exists(out) and os.path.getsize(out) > 500:
            with open(out, "rb") as fh:
                return fh.read()
    except Exception:
        pass
    finally:
        for x in (tf, out):
            try:
                os.unlink(x)
            except Exception:
                pass
    return None


def _edge_chunk(txt, voices):
    # The neural voice service is occasionally slow or returns no audio for one voice (ar-EG-Shakir often stalls).
    # Hedge: start the chosen voice; if it has not finished in 2.5 s, also start the same language's other voice and take
    # whichever returns audio first (the chosen voice wins if both are ready). Multilingual voice is the last resort.
    import concurrent.futures as cf
    ex = cf.ThreadPoolExecutor(max_workers=2)
    try:
        f0 = ex.submit(_edge_once, voices[0], txt, 12)
        done, _ = cf.wait([f0], timeout=(4.0 if HOSTED else 2.5))
        if f0 in done and f0.result():
            return f0.result(), voices[0]
        futs = {f0: voices[0]}
        if voices[1] != voices[0]:
            futs[ex.submit(_edge_once, voices[1], txt, 12)] = voices[1]
        for f in cf.as_completed(list(futs), timeout=30):
            try:
                d = f.result()
            except Exception:
                d = None
            if d:
                return d, futs[f]
    except Exception:
        pass
    finally:
        ex.shutdown(wait=False)
    d = _edge_once(voices[2], txt, 25)
    return (d, voices[2]) if d else (None, voices[0])


def synth(text, lang, gender):
    from concurrent.futures import ThreadPoolExecutor
    voice = voice_for(lang, gender)
    alt = voice_for(lang, "m" if str(gender or "").lower().startswith("f") else "f")
    fem = str(gender or "").lower().startswith("f")
    voices = [voice, alt, MULTI[1] if fem else MULTI[0]]
    RUNTIME.joinpath("audio").mkdir(parents=True, exist_ok=True)
    aid = secrets.token_hex(12)
    chunks = speech_chunks(clean_for_speech(text))
    if not chunks:
        return None, voice, None
    with ThreadPoolExecutor(max_workers=min(3 if HOSTED else 6, len(chunks))) as ex:
        res = list(ex.map(lambda c: _edge_chunk(c, voices), chunks))
    if any(d is None for d, _ in res):
        if all(d is None for d, _ in res):
            return None, voice, None
    data = b"".join(d for d, _ in res if d)  # edge-tts MP3 frames (same format) concatenate cleanly
    if len(data) < 1000:
        return None, voice, None
    (RUNTIME / "audio" / (aid + ".mp3")).write_bytes(data)
    return aid, res[0][1], data


PENDING = {}
PENDING_LOCK = threading.Lock()


def synth_async(text, lang, gender):
    """Start voice generation in the background; return (id, voice) immediately. GET /audio-live/<id>.mp3 waits until it is ready."""
    voice = voice_for(lang, gender)
    aid = secrets.token_hex(12)
    ev = threading.Event()
    with PENDING_LOCK:
        PENDING[aid] = ev

    def work():
        try:
            _aid, _v, data = synth(text, lang, gender)
            if data:
                (RUNTIME / "audio" / (aid + ".mp3")).write_bytes(data)
                try:
                    (RUNTIME / "audio" / (_aid + ".mp3")).unlink()
                except Exception:
                    pass
            log("voice ready id=...%s voice=%s bytes=%s" % (aid[-6:], _v, len(data) if data else 0))
        finally:
            ev.set()
            threading.Timer(180, lambda: PENDING.pop(aid, None)).start()
    threading.Thread(target=work, daemon=True).start()
    return aid, voice


def sweep_audio():
    d = RUNTIME / "audio"
    if not d.exists():
        return
    now = time.time()
    for p in d.glob("*.mp3"):
        try:
            if now - p.stat().st_mtime > AUDIO_TTL:
                p.unlink()
        except Exception:
            pass


def chat(payload):
    msg = guards.redact(str(payload.get("message") or "")).strip()[:2000]
    if not msg:
        raise ValueError("empty message")
    bank = str(payload.get("bank_name") or "BMO Bank")[:60]
    name = re.sub(r"[^\w .'-]", "", str(payload.get("customer_name") or ""), flags=re.U)[:40]
    instr = guards.redact(str(payload.get("officer_instructions") or ""))[:2500]
    msgs = [{"role": "system", "content": system_prompt(bank, name, instr, str(payload.get("client_tz") or "")[:40])}]
    for h in (payload.get("history") or [])[-16:]:
        if not isinstance(h, dict):
            continue
        txt = guards.redact(str(h.get("text") or ""))[:2000]
        if not txt:
            continue
        role = h.get("role")
        if role == "me":
            msgs.append({"role": "user", "content": txt})
        elif role == "off":
            msgs.append({"role": "assistant", "content": "[Message from the licensed loan officer] " + txt})
        elif role in ("bot", "assistant"):
            msgs.append({"role": "assistant", "content": txt})
    msgs.append({"role": "user", "content": msg})
    reply, lang, usage = call_openai(msgs)
    v = guard_violation(reply)
    if v:
        log("guard: %s -> regenerating once" % v)
        msgs.append({"role": "assistant", "content": json.dumps({"lang": lang, "reply": reply}, ensure_ascii=False)})
        msgs.append({"role": "system", "content": "Your last reply broke the compliance rules (no approvals, no specific rates, never ask for SSN/PIN/passwords). Rewrite it compliantly in the same language, same JSON format."})
        reply, lang, usage = call_openai(msgs)
        if guard_violation(reply):
            lang = lang if lang in SAFE else ("ar" if detect_script_lang(msg) == "ar" else "en")
            reply = SAFE[lang]
    if not reply:
        raise RuntimeError("empty model reply")
    if not re.fullmatch(r"[a-z]{2,3}", lang or ""):
        lang = detect_script_lang(reply)
    return reply, lang, usage


class H(BaseHTTPRequestHandler):
    server_version = "TycoonAI/1.0"

    def log_message(self, fmt, *a):
        pass

    def _cors(self):
        o = self.headers.get("Origin") or "*"
        self.send_header("Access-Control-Allow-Origin", o if o == "https://samir53221-gif.github.io" else "*")
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, HEAD")
        req_h = re.sub(r"[^A-Za-z0-9_, -]", "", self.headers.get("Access-Control-Request-Headers") or "")[:300]
        self.send_header("Access-Control-Allow-Headers", req_h or "Content-Type, Range, X-Pinggy-No-Screen")
        self.send_header("Access-Control-Expose-Headers", "Content-Length, Content-Range, Accept-Ranges")
        self.send_header("Access-Control-Max-Age", "600")

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _base(self):
        host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or "127.0.0.1"
        proto = self.headers.get("X-Forwarded-Proto") or ("https" if re.search(r"(trycloudflare\.com|\.hf\.space)$", host) else "http")
        if proto == "http" and not re.match(r"(127\.|localhost)", host):
            proto = "https"
        return "%s://%s" % (proto, host)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET(head=True)

    def do_GET(self, head=False):
        p = self.path.split("?")[0]
        if p == "/health":
            return self._json(200, {"ok": True, "model": MODEL, "tts": "edge-tts"})
        m = re.fullmatch(r"/audio-live/([0-9a-f]{24})\.mp3", p)
        if m:
            f = RUNTIME / "audio" / (m.group(1) + ".mp3")
            ev = PENDING.get(m.group(1))
            if not f.exists() and ev is not None:
                ev.wait(110)
            if not f.exists():
                return self._json(404, {"error": "not found"})
            data = f.read_bytes()
            size, start, end, code = len(data), 0, len(data) - 1, 200
            rg = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if rg:
                code = 206
                if rg.group(1) == "":
                    start = max(0, size - int(rg.group(2) or 0))
                else:
                    start = int(rg.group(1))
                    end = min(int(rg.group(2)), size - 1) if rg.group(2) else size - 1
                if start > end or start >= size:
                    self.send_response(416)
                    self._cors()
                    self.send_header("Content-Range", "bytes */%d" % size)
                    self.end_headers()
                    return
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
            self.end_headers()
            if not head:
                self.wfile.write(data[start:end + 1])
            return
        return self._json(404, {"error": "not found"})

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 200000:
            raise ValueError("bad body size")
        p = json.loads(self.rfile.read(n).decode("utf-8"))
        if not isinstance(p, dict):
            raise ValueError("bad body")
        return p

    def _audio_fields(self, aid, data):
        if not aid:
            return {"audio_url": None, "audio_data_url": None}
        return {"audio_url": "%s/audio-live/%s.mp3" % (self._base(), aid), "audio_bytes": len(data),
                "audio_data_url": "data:audio/mpeg;base64," + base64.b64encode(data).decode()}

    def do_POST(self):
        p = self.path.split("?")[0]
        ip = self.headers.get("Cf-Connecting-Ip") or (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip() or self.client_address[0]
        try:
            body = self._body()
        except Exception:
            return self._json(400, {"error": "bad request"})
        lead = str(body.get("lead_id") or "")
        ok_lead = known_lead(lead)
        if not LIMIT.allow((lead if ok_lead else "anon:" + ip) + p, 30 if ok_lead else 20):
            log("%s rate-limited lead=...%s" % (p, lead[-6:]))
            return self._json(429, {"error": "slow down"})
        t0 = time.time()
        try:
            if p == "/chat":
                reply, lang, usage = chat(body)
                if body.get("async_audio"):
                    aid, voice = synth_async(reply, lang, body.get("voice_gender"))
                    log("chat ok lead=...%s linked=%s lang=%s voice=%s tokens=%s audio=async %.1fs" % (lead[-6:], ok_lead, lang, voice, usage.get("total_tokens"), time.time() - t0))
                    return self._json(200, {"text": reply, "lang": lang, "voice_name": voice, "ai_live": True, "model": MODEL,
                                            "audio_url": "%s/audio-live/%s.mp3" % (self._base(), aid), "audio_data_url": None})
                aid, voice, data = synth(reply, lang, body.get("voice_gender"))
                log("chat ok lead=...%s linked=%s lang=%s voice=%s tokens=%s audio=%s %.1fs" % (lead[-6:], ok_lead, lang, voice, usage.get("total_tokens"),
                                                                                        len(data) if data else 0, time.time() - t0))
                out = {"text": reply, "lang": lang, "voice_name": voice, "ai_live": True, "model": MODEL}
                out.update(self._audio_fields(aid, data))
                return self._json(200, out)
            if p == "/tts":
                text = guards.redact(str(body.get("text") or "")).strip()[:2500]
                if not text:
                    return self._json(400, {"error": "empty text"})
                lang = str(body.get("lang") or "").lower()[:5] or detect_script_lang(text)
                if body.get("async_audio"):
                    aid, voice = synth_async(text, lang, body.get("voice_gender"))
                    return self._json(200, {"lang": lang, "voice_name": voice, "audio_url": "%s/audio-live/%s.mp3" % (self._base(), aid), "audio_data_url": None})
                aid, voice, data = synth(text, lang, body.get("voice_gender"))
                log("tts ok lang=%s voice=%s audio=%s %.1fs" % (lang, voice, len(data) if data else 0, time.time() - t0))
                out = {"lang": lang, "voice_name": voice}
                out.update(self._audio_fields(aid, data))
                return self._json(200 if aid else 502, out)
            return self._json(404, {"error": "not found"})
        except urllib.error.HTTPError as e:
            log("%s upstream HTTP %s" % (p, e.code))
            return self._json(502, {"error": "model unavailable"})
        except Exception as e:
            log("%s error %s" % (p, type(e).__name__))
            return self._json(502, {"error": "temporarily unavailable"})


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    a = ap.parse_args(argv)
    load_key()  # fail fast if no key (value never printed)
    RUNTIME.joinpath("audio").mkdir(parents=True, exist_ok=True)

    def sweeper():
        while True:
            sweep_audio()
            time.sleep(3600)
    threading.Thread(target=sweeper, daemon=True).start()
    log("Tycoon AI chat server on %s:%d model=%s tts=edge-tts" % (a.host, a.port, MODEL))
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
