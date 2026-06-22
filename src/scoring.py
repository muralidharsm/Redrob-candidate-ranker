"""
scoring.py
==========
Combine features into a final score.

    final = core(profile_fit) * behavioral_modifier        (honeypots := 0)

`core` is a transparent weighted sum of fit components minus the JD's explicit
anti-signals. It is intentionally NOT clamped at the top so that the strongest
candidates separate from one another (important for NDCG@10) -- final scores are
min-max normalised for display in rank.py.

`behavioral_modifier` is a *multiplicative* adjustment built from the 23 Redrob
signals: the JD says a perfect-on-paper candidate who is inactive and
unresponsive is, for hiring purposes, not actually available -- so behaviour
modulates fit rather than adding to it.
"""

import math
from datetime import date
from . import jd_profile as J

_TODAY = date(2026, 6, 1)   # signals in the released pool are dated up to ~mid-2026


def _days_since(d):
    try:
        y, m, dd = int(d[:4]), int(d[5:7]), int(d[8:10])
        return (_TODAY - date(y, m, dd)).days
    except Exception:
        return 365


def behavioral_modifier(sig):
    """Multiplicative modifier, continuous, roughly [0.5, 1.25]. (mod, notes)."""
    mod = 1.0
    notes = {}

    days = _days_since(sig.get("last_active_date", ""))
    if days <= 30:      r = 1.08
    elif days <= 90:    r = 1.00
    elif days <= 180:   r = 0.86
    else:               r = 0.66          # >6 months dormant
    mod *= r; notes["recency_days"] = days

    rr = float(sig.get("recruiter_response_rate", 0) or 0)
    mod *= (0.78 + 0.34 * rr)             # 0% -> .78, 100% -> 1.12
    notes["recruiter_response_rate"] = rr

    mod *= 1.05 if sig.get("open_to_work_flag") else 0.94

    icr = float(sig.get("interview_completion_rate", 0) or 0)
    if icr > 0:
        mod *= (0.90 + 0.12 * icr)

    # Recruiter pull (continuous, log-shaped) -- others find them worth saving.
    saved = sig.get("saved_by_recruiters_30d", 0) or 0
    mod *= 1.0 + 0.05 * math.tanh(saved / 4.0)

    # Profile reach (continuous, mild).
    views = sig.get("profile_views_received_30d", 0) or 0
    mod *= 1.0 + 0.03 * math.tanh(views / 25.0)

    pc = float(sig.get("profile_completeness_score", 0) or 0) / 100.0
    mod *= (0.95 + 0.06 * pc)

    gh = sig.get("github_activity_score", -1)
    if gh is not None and gh >= 0:
        mod *= (1.0 + 0.06 * min(gh, 100) / 100.0)

    mod = max(0.5, min(1.25, mod))
    return mod, notes


def location_adjust(f):
    if f["in_hub"]:
        return +0.05
    if f["in_india"]:
        return +0.02
    if f["willing_relocate"]:
        return 0.0
    return -0.05            # outside India, not relocating -> JD: case-by-case


def core_score(f):
    """Transparent weighted core. NOT upper-clamped (normalised later)."""
    w = J.WEIGHTS
    base = (
        w["role_fit"]      * f["title_pos"]
        + w["evidence"]      * f["evidence_score"]
        + w["semantic"]      * f.get("semantic", 0.0)
        + w["skills_trust"]  * f["skills_trust"]
        + w["experience"]    * f["experience_fit"]
        + w["nlp_ir_domain"] * f["nlp_ir_domain"]
    )

    # Decisive, transparent evidence bumps: a candidate who *built a recsys at a
    # product company* should beat a keyword-perfect non-engineer.
    if f["built_rank_system"]:
        base += 0.06
    if f["has_eval"] and f["has_retrieval"]:
        base += 0.04
    # Fine separator among the strongest: depth of corroborated evidence.
    base += 0.012 * f.get("evidence_depth", 0)

    # Anti-signal penalties (the JD's "things we do NOT want").
    P = J.PENALTIES
    pen = 0.0
    if f["is_decoy_title"] and not f["built_rank_system"] and f["evidence_score"] < 0.25:
        pen += P["non_ic_title"]
    if f["services_only"]:
        pen += P["services_only"]
    if f["research_only"]:
        pen += P["research_only"]
    if f["llm_wrapper_only"]:
        pen += P["llm_wrapper_only"]
    if f["cv_speech_only"]:
        pen += P["cv_speech_only"]
    if f["title_chaser"]:
        pen += P["title_chaser"]
    if f["tech_lead_no_code"]:
        pen += P["tech_lead_no_code"]

    return max(0.0, base - pen + location_adjust(f))


def score_candidate(f, is_hp):
    if is_hp:
        return 0.0, 1.0, {"honeypot": True}
    core = core_score(f)
    mod, notes = behavioral_modifier(f["signals"])
    return core * mod, mod, notes
