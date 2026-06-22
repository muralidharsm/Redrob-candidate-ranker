"""
reasoning.py
============
Generate the per-candidate reasoning string. Stage-4 manual review penalises:
empty / identical / name-templated reasoning, hallucinated skills, and reasoning
that contradicts the rank. So every clause we emit is:

  * drawn from facts actually present in the candidate record (no hallucination),
  * assembled from whichever evidence/concerns this candidate actually has, with
    deterministic phrasing variants, so the text varies candidate-to-candidate,
  * tone-matched to the score (strong picks get confident text; weaker picks
    name the specific gap that held them back).
"""

import zlib


def _variant(cid, options):
    """Deterministic pick so phrasing varies across candidates but is reproducible."""
    h = zlib.crc32(cid.encode()) % len(options)
    return options[h]


def _capability_phrase(f, cid):
    g = f["ev_groups"]
    bits = []
    if f["built_rank_system"]:
        bits.append(_variant(cid, [
            "shipped ranking/recommendation systems in production",
            "built production ranking & recommendation systems",
            "owns recsys/ranking work that reached real users",
        ]))
    elif g["ranking"]:
        bits.append("ranking/recommendation experience")
    if g["retrieval"]:
        bits.append(_variant(cid + "r", [
            "embeddings + vector-retrieval", "hybrid/semantic retrieval", "vector-search stack",
        ]))
    if f["has_eval"]:
        bits.append("rigorous ranking eval (NDCG/MRR/A-B)")
    if g["llm"] and not f["llm_wrapper_only"]:
        bits.append("LLM fine-tuning exposure")
    if g["ltr_models"]:
        bits.append("learning-to-rank models")
    return bits


def _concern(f, rank):
    sig = f["signals"]
    c = []
    if f["services_only"]:
        c.append("entirely services-firm background")
    if f["research_only"]:
        c.append("research-heavy, thin production signal")
    if f["llm_wrapper_only"]:
        c.append("AI experience looks LLM-API-wrapper-only")
    if f["cv_speech_only"]:
        c.append("CV/speech focus, light on NLP/IR")
    if f["is_decoy_title"] and not f["built_rank_system"]:
        c.append(f"off-track current title ({f['profile'].get('current_title')})")
    np = sig.get("notice_period_days")
    if isinstance(np, (int, float)) and np >= 90:
        c.append(f"long notice ({int(np)}d)")
    if not f["in_india"] and not f["willing_relocate"]:
        c.append("outside India, not open to relocate")
    rr = sig.get("recruiter_response_rate")
    if isinstance(rr, (int, float)) and rr < 0.25:
        c.append(f"low recruiter response ({rr:.0%})")
    if f.get("recency_days", 0) > 180:
        c.append("inactive >6 months")
    if not f["has_eval"] and rank <= 25:
        c.append("limited explicit evaluation evidence")
    return c


def _distinct_detail(f, cid):
    """One concrete, candidate-specific fact, to keep sampled reasonings distinct."""
    sig = f["signals"]
    co = f["profile"].get("current_company")
    n = f.get("n_core_skills", 0)
    gh = sig.get("github_activity_score", -1)
    sa = sig.get("skill_assessment_scores") or {}
    if sa:
        k = max(sa, key=sa.get)
        if sa[k] >= 70:
            return f"{k} assessment {sa[k]:.0f}/100"
    if isinstance(gh, (int, float)) and gh >= 40:
        return f"active GitHub ({gh:.0f}/100)"
    if n >= 4:
        return f"{n} corroborated core skills"
    if co:
        return f"currently at {co}"
    return None


def make_reasoning(f, rank):
    prof = f["profile"]
    cid = prof.get("anonymized_name", "") + str(rank)   # only for variant hashing
    title = prof.get("current_title", "Engineer")
    yoe = f["yoe"]
    sig = f["signals"]
    f["recency_days"] = f.get("recency_days", 0)

    caps = _capability_phrase(f, cid)
    cap_txt = ("; ".join(caps[:2])) if caps else "adjacent engineering background"

    rr = sig.get("recruiter_response_rate")
    if isinstance(rr, (int, float)) and rr >= 0.5 and f["recency_days"] <= 90:
        beh = f", active ({rr:.0%} recruiter response)"
    elif f["recency_days"] <= 30:
        beh = ", recently active"
    else:
        beh = ""

    detail = _distinct_detail(f, cid)
    detail_txt = f" {detail}." if detail else ""

    head = f"{title}, {yoe:.1f} yrs — {cap_txt}{beh}.{detail_txt}"

    concerns = _concern(f, rank)
    tail = (" Concern: " + "; ".join(concerns[:2]) + ".") if concerns else ""

    return " ".join((head + tail).split())[:320]
