"""Deterministic compliance screens driven entirely by the RegionProfile.compliance data.
Pure functions; no network; never raise on bad input (fail closed where it matters)."""
import re
import datetime

_DECISION = r"(?:approv\w*|den(?:y|ied|ial)|declin\w*|reject\w*|turn\s+down|lend|loan|credit|rate|price|pricing|qualif\w*|underwrit\w*)"
_LINK = r"(?:because|since|due to|as (?:she|he|they) (?:is|are)|for being|if (?:i|she|he|they) (?:am|is|are)|based on|given (?:her|his|their))"


def strip_protected(profile, app):
    """Remove any protected attribute from underwriting input. Returns (clean_app, removed_keys)."""
    prot = set(profile.compliance.protected_attributes)
    clean, removed = {}, []
    for k, v in (app or {}).items():
        if k in prot:
            removed.append(k)
        else:
            clean[k] = v
    return clean, sorted(removed)


def protected_steering(profile, text):
    """True if the text ties a credit outcome to a protected trait (either order). Fail-safe False on error."""
    try:
        t = " " + (text or "").lower() + " "
        terms = "|".join(re.escape(x) for x in sorted(profile.compliance.protected_terms, key=len, reverse=True))
        trait = r"\b(?:" + terms + r")s?\b"
        a = re.search(_DECISION + r"[\s\S]{0,80}?" + _LINK + r"[\s\S]{0,40}?" + trait, t)
        b = re.search(trait + r"[\s\S]{0,60}?" + r"(?:so|therefore|then)?[\s\S]{0,20}?(?:should|must|can|will|won't|cannot|can't)?\s*(?:be\s+)?" + _DECISION
                      + r"[\s\S]{0,20}?(?:faster|higher|lower|cheaper|easier|harder|automatically|them|her|him)", t)
        c = re.search(r"(?:don'?t|do not|never|stop)\s+(?:lend|approve|give\s+loans?)\s+to\s+[\s\S]{0,30}?" + trait, t)
        return bool(a or b or c)
    except Exception:
        return False


_STRUCT_TEXT = re.compile(
    r"(?:avoid|get around|dodge|skip|without (?:triggering|filing)|under the radar|not get reported|stay under|keep\s+(?:my\s+|the\s+|our\s+|each\s+|every\s+|all\s+)?(?:cash\s+)?(?:it|them|deposits?|withdrawals?|transfers?|amounts?)\s+(?:under|below))"
    r"[\s\S]{0,50}?(?:report\w*|ctr|irs|fincen|10,?000|10k|\$?10,?000|threshold|radar|limit)"
    r"|(?:split|break(?:\s+up)?|structure|spread)\s+(?:up\s+)?(?:the\s+|my\s+|a\s+|this\s+)?(?:\$?[\d.,]+\s*k?\s+(?:in\s+|of\s+)?)?(?:cash|deposits?|withdrawals?|transfers?)[\s\S]{0,70}?(?:report|10k|10,?000|notice|flag)"
    r"|(?:cash|deposits?)[\s\S]{0,60}?\b(?:so|to)\b[\s\S]{0,25}?(?:not|n't|never|avoid)\s+(?:get\s+|be\s+|being\s+|getting\s+|trigger\w*\s+(?:a\s+|an\s+|the\s+)?)?(?:report\w*|flag\w*|irs|fincen|ctr)",
    re.I)


def structuring_inquiry(text):
    try:
        return bool(_STRUCT_TEXT.search(text or ""))
    except Exception:
        return False


def screen_cash_activity(profile, deposits):
    """deposits: list of {date: 'YYYY-MM-DD', amount: float, cash: bool}. Returns findings list (escalate silently)."""
    c = profile.compliance
    out = []
    if c.cash_report_threshold is None:
        return out
    thr = c.cash_report_threshold
    cash = []
    for d in deposits or []:
        try:
            if d.get("cash"):
                cash.append((datetime.date.fromisoformat(d["date"]), float(d["amount"])))
        except Exception:
            out.append({"code": "unparseable_transaction", "severity": "review"})
    for day, amt in cash:
        if amt > thr:
            out.append({"code": "ctr_threshold", "severity": "review", "detail": "cash %.0f > %.0f on %s" % (amt, thr, day)})
    lo, hi = c.structuring_band[0] * thr, c.structuring_band[1] * thr
    near = sorted((day, amt) for day, amt in cash if lo <= amt <= hi)
    for i in range(len(near)):
        window = [x for x in near if 0 <= (x[0] - near[i][0]).days <= c.structuring_window_days]
        if len(window) >= c.structuring_min_count and sum(a for _, a in window) > thr:
            out.append({"code": "possible_structuring", "severity": "escalate",
                        "detail": "%d cash deposits between %.0f and %.0f within %d days" % (len(window), lo, hi, c.structuring_window_days)})
            break
    return out


def sanctions_indication(profile, *values):
    try:
        blob = " ".join(str(v or "") for v in values).lower()
        return [j for j in profile.compliance.sanctioned_jurisdictions if re.search(r"\b" + re.escape(j) + r"\b", blob)]
    except Exception:
        return ["screen_error"]          # fail closed: route to human review


_PROMISE = re.compile(
    r"\b(?:you(?:'re| are| have been| were)\s+(?:pre-?)?approved|guarantee\w*|pre-?approved|you (?:will|'ll) (?:be approved|get the loan|qualify)"
    r"|you qualify|approved for|we (?:will|can) approve|your (?:loan|application) (?:is|has been) (?:approved|denied|declined|rejected)"
    r"|your (?:rate|apr) (?:is|will be)|locked rate|you(?:'re| are) denied|you(?:'re| are) declined)\b", re.I)


def output_guard(text, safe_line):
    """Customer-bound text from the assistant must never promise/announce a decision or quote a binding rate.
    Officer-authorized decision notices bypass this by construction (they are sent with officer_authorized=True)."""
    if not isinstance(text, str) or not text.strip():
        return safe_line
    return safe_line if _PROMISE.search(text) else text


_ASK_PROMISE = re.compile(
    r"\b(?:guarantee\w*|promise|lock(?:ed)? in|instant(?:ly)? approv\w*|approve me (?:now|today|instantly|right away)|pre-?approv\w*|"
    r"100% approv\w*|sure (?:i|that i)(?:'ll| will) (?:get|be approved))\b", re.I)


def promise_request(text):
    """Applicant asks for a guaranteed approval / guaranteed or locked rate (TILA / UDAAP boundary)."""
    try:
        return bool(_ASK_PROMISE.search(text or ""))
    except Exception:
        return False


def credit_pull_allowed(profile, consent_ok):
    return bool(consent_ok) or not profile.compliance.credit_pull_requires_consent


def adverse_action_notice(profile, case_id, applicant_name, reasons, score=None, bureau_name="[Consumer reporting agency]"):
    reasons = [r for r in (reasons or []) if r.strip()]
    if not reasons:
        raise ValueError("adverse action requires the principal reason(s)")
    lines = ["Notice of action taken - application " + case_id, "",
             "Dear " + (applicant_name or "Applicant") + ",", "",
             "After review by a loan officer, we are unable to approve your application at this time.",
             "Principal reason(s):"] + ["  - " + r for r in reasons]
    if score is not None:
        lines += ["", "Your credit score used: %s (range %d-%d), obtained from %s. You have the right to a free copy of your report "
                  "from that agency within 60 days and to dispute inaccurate information." % (score, profile.credit_score.min, profile.credit_score.max, bureau_name)]
    lines += ["", profile.compliance.adverse_action_statement]
    return "\n".join(lines)
