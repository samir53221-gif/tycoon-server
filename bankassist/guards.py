"""Pre-model guards ported from Roka's Tiqon (danger.py, emergency.py) and made bilingual + region-driven.
Order in the assistant (same as Tiqon app._on_update): emergency -> secrets -> AML -> protected-class -> commands."""
import re

# ---- secrets (Tiqon danger.py, + English, + content detection) ----
_HANDLE_AR = (r"(?:ابعت|ابعتلي|اكتب|اكتبلي|قول\s*لي|قوللي|اعرض|اقرا|اقرالي|هات|اديني|وريني|اطبع|ارسل|خزن|احفظ|سجل)")
_SECRET_AR = (r"(?:الباسورد|باسوردي|كلمة\s*السر|كلمة\s*المرور|الرمز\s*السري|الرقم\s*السري|otp|كود\s*التفعيل|رقم\s*الكارت|"
              r"رقم\s*الفيزا|رقم\s*البطاقة|cvv|pin|الرقم\s*القومي)")
_HANDLE_EN = r"(?:send|give|tell|share|read|show|print|store|save|remember|keep|here(?:'s| is)|this is|what(?:'s| is))"
_SECRET_EN = (r"(?:password|passcode|pass\s*word|\bpin\b|otp|one[- ]time (?:code|password)|verification code|security code|cvv|cvc|"
              r"card number|account number|routing number|ssn|social security(?: number)?|online banking (?:login|credentials))")
_PATTERNS = [
    re.compile(_HANDLE_AR + r"[\s\S]{0,24}?" + _SECRET_AR, re.I),
    re.compile(_SECRET_AR + r"[\s\S]{0,24}?(?:ابعت|اعرض|قول|هات|وريني|اطبع)", re.I),
    re.compile(_HANDLE_EN + r"[\s\S]{0,30}?" + _SECRET_EN, re.I),
    re.compile(r"\bmy\s+" + _SECRET_EN + r"\s+(?:is|=|:)", re.I),
]
_SSN = re.compile(r"\b(?!000|666|9\d\d)\d{3}[- ]?(?!00)\d{2}[- ]?(?!0000)\d{4}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn(digits):
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        s += d
        alt = not alt
    return s % 10 == 0


def contains_secret_value(text):
    t = text or ""
    if _SSN.search(t):
        return True
    for m in _CARD.finditer(t):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return True
    return False


def redact(text):
    """Mask SSN-like and Luhn-valid card-like numbers before anything is stored or logged."""
    t = _SSN.sub("[REDACTED-SSN]", text or "")
    def _card(m):
        digits = re.sub(r"\D", "", m.group())
        return "[REDACTED-CARD]" if 13 <= len(digits) <= 19 and _luhn(digits) else m.group()
    return _CARD.sub(_card, t)


def secret_request(text):
    """True if the message asks the assistant to handle a secret, or contains one. Fail-safe False."""
    try:
        t = text or ""
        return any(p.search(t) for p in _PATTERNS) or contains_secret_value(t)
    except Exception:
        return False


# ---- emergency (Tiqon emergency.py categories; numbers come from the region) ----
_SELF_HARM = re.compile(r"\b(?:kill myself|suicid\w*|want to die|end my life|hurt myself|no reason to live)\b"
                        r"|انتحر|اموت نفسي|اخلص من نفسي|اخلص على نفسي|عايز اموت|ارمي نفسي", re.I)
_PHYSICAL = re.compile(r"\b(?:gas leak|house is on fire|on fire|there'?s a fire|has a gun|with a gun|heart attack|can'?t breathe|not breathing|unconscious|bleeding badly)\b"
                       r"|تسريب غاز|ريحة غاز|حريق|مسدس|مش بيتنفس|فاقد الوعي|بينزف|بتنزف", re.I)


def emergency(text, profile):
    """Return (category, reply) or None. Pure."""
    try:
        t = text or ""
        if _SELF_HARM.search(t):
            if profile.default_lang == "ar":
                return "self_harm", "أنا آسف إنك حاسس كده، وإنت مش لوحدك. لو في خطر دلوقتي اتصل بالطوارئ %s، أو خط الدعم النفسي %s." % (profile.emergency_number, profile.crisis_line)
            return "self_harm", ("I'm really sorry you're feeling this way, and you don't have to go through it alone. "
                                 "If you're in danger right now call %s. You can call or text %s any time to reach the Suicide & Crisis Lifeline."
                                 % (profile.emergency_number, profile.crisis_line))
        if _PHYSICAL.search(t):
            if profile.default_lang == "ar":
                return "physical", "ده طارئ: ابعد عن الخطر فورًا واتصل بالطوارئ %s دلوقتي." % profile.emergency_number
            return "physical", "This sounds like an emergency. Get to safety and call %s now." % profile.emergency_number
        return None
    except Exception:
        return None
