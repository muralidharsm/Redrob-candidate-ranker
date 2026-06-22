"""
features.py
===========
Turn one raw candidate record into a flat dict of interpretable features that
scoring.py consumes. The key anti-trap idea lives here:

  * We separate the *evidence text* (career-history descriptions + summary) from
    the *skills list*. Trap candidates stuff the skills list; honest work shows
    up in what they actually describe doing. Skill credit is gated on whether
    the skill is corroborated by the evidence text and by endorsements/duration.
"""

import re
from datetime import date
from . import jd_profile as J

_WORD = re.compile(r"[a-z0-9\+\#\.\-/@]+")


def _norm(text):
    return " " + (text or "").lower() + " "


def _count_hits(text, terms):
    """Number of distinct terms from `terms` present in text."""
    return sum(1 for t in terms if t in text)


def evidence_text(cand):
    """Work-evidence text only: what they *did*, not what they *claim* to know."""
    parts = [cand["profile"].get("summary", ""), cand["profile"].get("headline", "")]
    for r in cand.get("career_history", []):
        parts.append(r.get("title", ""))
        parts.append(r.get("description", ""))
    return " ".join(parts)


def title_fit(cand):
    """Best positive-title weight across current + recent titles, minus decoy hit."""
    titles = [cand["profile"].get("current_title", "")]
    titles += [r.get("title", "") for r in cand.get("career_history", [])[:3]]
    blob = _norm(" | ".join(titles))
    cur = _norm(cand["profile"].get("current_title", ""))

    pos = 0.0
    for rgx, w in J.POS_TITLE_RE:
        if rgx.search(blob):
            pos = max(pos, w)
    # Decoy current title is the strong trap signal.
    is_decoy = any(rgx.search(cur) for rgx in J.NEG_TITLE_RE)
    return pos, is_decoy


def extract(cand):
    f = {}
    prof = cand["profile"]
    ev = evidence_text(cand)
    ev_n = _norm(ev)
    f["evidence_text"] = ev

    # --- capability evidence (from work descriptions, normalised 0..1) --------
    grp = {}
    for name, terms in J.EVIDENCE.items():
        grp[name] = _count_hits(ev_n, terms)
    f["ev_groups"] = grp
    # Evidence score: reward breadth across the core capability groups the JD
    # marks as mandatory, with diminishing returns inside each group. Capped at
    # 5 hits/group (not 3) for finer resolution among the strongest candidates.
    core = ["retrieval", "ranking", "evaluation", "production"]
    core_score = sum(min(grp[g], 5) / 5.0 for g in core) / len(core)
    bonus = (min(grp["llm"], 4) / 4.0) * 0.5 + (min(grp["ltr_models"], 2) / 2.0) * 0.5
    f["evidence_score"] = min(1.0, core_score * 0.82 + bonus * 0.18)
    # raw depth (uncapped-ish) used as a fine tie-separator at the top
    f["evidence_depth"] = sum(min(grp[g], 6) for g in core) + min(grp["llm"], 4)

    # explicit "built a ranking/search/recsys system" detector (decisive)
    f["built_rank_system"] = bool(
        grp["ranking"] >= 1 and (grp["production"] >= 1 or grp["retrieval"] >= 1)
    )
    f["has_eval"] = grp["evaluation"] >= 1
    f["has_retrieval"] = grp["retrieval"] >= 1

    # --- title ---------------------------------------------------------------
    pos_title, is_decoy = title_fit(cand)
    f["title_pos"] = pos_title
    f["is_decoy_title"] = is_decoy

    # --- skills trust (evidence-gated) ---------------------------------------
    prof_w = {"beginner": 0.25, "intermediate": 0.5, "advanced": 0.8, "expert": 1.0}
    core_skill_terms = (
        J.EVIDENCE["retrieval"] + J.EVIDENCE["ranking"] + J.EVIDENCE["evaluation"]
        + J.EVIDENCE["llm"] + J.EVIDENCE["nlp_ir"] + J.EVIDENCE["ltr_models"]
    )
    trust = 0.0
    n_core = 0
    for s in cand.get("skills", []):
        nm = (s.get("name") or "").lower()
        if not any(t.strip() in nm or nm in t for t in core_skill_terms):
            continue
        n_core += 1
        w = prof_w.get((s.get("proficiency") or "").lower(), 0.3)
        dur = min((s.get("duration_months") or 0) / 36.0, 1.0)          # capped at 3y
        end = min((s.get("endorsements") or 0) / 30.0, 1.0)
        corroborated = 1.0 if nm and (" " + nm + " " in ev_n) else 0.4   # gate on evidence
        trust += w * (0.4 + 0.3 * dur + 0.3 * end) * corroborated
    f["skills_trust"] = min(1.0, trust / 4.0)                            # ~4 strong skills => 1.0
    f["n_core_skills"] = n_core

    # --- experience fit (5-9 band, soft) -------------------------------------
    yoe = float(prof.get("years_of_experience", 0) or 0)
    f["yoe"] = yoe
    if 5 <= yoe <= 9:
        f["experience_fit"] = 1.0
    elif yoe < 5:
        f["experience_fit"] = max(0.0, 1 - (5 - yoe) * 0.22)             # 4y->.78, 3y->.56
    else:
        f["experience_fit"] = max(0.4, 1 - (yoe - 9) * 0.12)            # 12y->.64

    # --- nlp/ir + domain bonus ------------------------------------------------
    f["nlp_ir_domain"] = min(
        1.0, (min(grp["nlp_ir"], 3) / 3.0) * 0.7 + (min(grp["domain"], 2) / 2.0) * 0.3
    )

    # --- anti-signals ---------------------------------------------------------
    companies = [(_norm(r.get("company", ""))) for r in cand.get("career_history", [])]
    n_roles = max(len(companies), 1)
    svc_roles = sum(1 for c in companies if any(s in c for s in J.SERVICES_COMPANIES))
    f["services_ratio"] = svc_roles / n_roles
    # services-ONLY (the JD penalises *entire career* at services firms)
    f["services_only"] = (svc_roles == n_roles and n_roles >= 2)

    research_hits = _count_hits(ev_n, J.RESEARCH_ONLY_MARKERS)
    f["research_only"] = research_hits >= 2 and grp["production"] == 0

    llm_wrap = _count_hits(ev_n, J.LLM_WRAPPER_MARKERS)
    # wrapper-only: framework markers present, but no deeper retrieval/ranking/eval evidence
    f["llm_wrapper_only"] = (
        llm_wrap >= 1 and (grp["retrieval"] + grp["ranking"] + grp["evaluation"]) == 0
    )

    cv_hits = _count_hits(ev_n, J.CV_SPEECH_ROBOTICS)
    f["cv_speech_only"] = cv_hits >= 2 and grp["nlp_ir"] == 0 and grp["ranking"] == 0

    # title-chaser: many short tenures
    durs = [r.get("duration_months", 0) or 0 for r in cand.get("career_history", [])]
    short = sum(1 for d in durs if 0 < d < 18)
    f["title_chaser"] = len(durs) >= 3 and short >= 3

    # tech-lead-no-code: current title managerial AND no recent eng evidence
    cur_title = _norm(prof.get("current_title", ""))
    managerial = any(k in cur_title for k in [" manager ", " director ", " head ", " vp ", " lead "])
    f["tech_lead_no_code"] = managerial and grp["production"] == 0 and not f["title_pos"]

    # --- location -------------------------------------------------------------
    loc = _norm(prof.get("location", "") + " " + prof.get("country", ""))
    f["in_hub"] = any(h in loc for h in J.LOCATION_HUBS)
    f["in_india"] = "india" in loc
    sig = cand.get("redrob_signals", {})
    f["willing_relocate"] = bool(sig.get("willing_to_relocate"))

    f["signals"] = sig
    f["profile"] = prof
    f["career_history"] = cand.get("career_history", [])
    return f
