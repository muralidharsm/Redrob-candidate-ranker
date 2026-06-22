"""Sanity tests: honeypot detection + the anti-keyword-stuffer property."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.honeypot import is_honeypot
from src.features import extract
from src.scoring import score_candidate


def _base(**over):
    c = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "Test User", "headline": "x", "summary": "",
            "location": "Pune", "country": "India", "years_of_experience": 6.0,
            "current_title": "ML Engineer", "current_company": "Acme",
            "current_company_size": "201-500", "current_industry": "Software",
        },
        "career_history": [{
            "company": "Acme", "title": "ML Engineer", "start_date": "2023-02-01",
            "end_date": None, "duration_months": 40, "is_current": True,
            "industry": "Software", "company_size": "201-500",
            "description": "Built a production recommendation and ranking system with "
                           "embeddings and FAISS; ran A/B tests and tracked NDCG.",
        }],
        "education": [], "skills": [], "certifications": [], "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 90, "signup_date": "2024-01-01",
            "last_active_date": "2026-05-20", "open_to_work_flag": True,
            "profile_views_received_30d": 20, "applications_submitted_30d": 2,
            "recruiter_response_rate": 0.8, "avg_response_time_hours": 10,
            "skill_assessment_scores": {}, "connection_count": 200,
            "endorsements_received": 30, "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 20, "max": 40},
            "preferred_work_mode": "hybrid", "willing_to_relocate": True,
            "github_activity_score": 60, "search_appearance_30d": 100,
            "saved_by_recruiters_30d": 4, "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.5, "verified_email": True,
            "verified_phone": True, "linkedin_connected": True,
        },
    }
    c["profile"].update(over.get("profile", {}))
    if "career_history" in over:
        c["career_history"] = over["career_history"]
    if "skills" in over:
        c["skills"] = over["skills"]
    return c


def test_honeypot_expert_zero_months():
    c = _base(skills=[{"name": "RAG", "proficiency": "expert",
                       "endorsements": 5, "duration_months": 0}])
    assert is_honeypot(c)


def test_honeypot_role_longer_than_career():
    c = _base()
    c["profile"]["years_of_experience"] = 3.0
    c["career_history"][0]["duration_months"] = 120  # 10y role on a 3y career
    assert is_honeypot(c)


def test_clean_profile_is_not_honeypot():
    assert not is_honeypot(_base())


def test_real_engineer_beats_keyword_stuffer():
    # Real engineer: ML Engineer title + built-in-production evidence, no skills listed.
    real = extract(_base())
    real["semantic"] = 0.5
    real_score, _, _ = score_candidate(real, False)

    # Keyword stuffer: Marketing Manager, AI skills listed, but no real evidence.
    stuffer_c = _base(
        profile={"current_title": "Marketing Manager"},
        career_history=[{
            "company": "Acme", "title": "Marketing Manager", "start_date": "2021-01-01",
            "end_date": None, "duration_months": 40, "is_current": True,
            "industry": "Marketing", "company_size": "201-500",
            "description": "Ran campaigns, managed budgets, grew brand awareness.",
        }],
        skills=[{"name": n, "proficiency": "expert", "endorsements": 9, "duration_months": 24}
                for n in ["RAG", "Pinecone", "NDCG", "Fine-tuning LLMs", "Embeddings"]],
    )
    stuffer = extract(stuffer_c)
    stuffer["semantic"] = 0.2
    stuffer_score, _, _ = score_candidate(stuffer, False)

    assert real_score > stuffer_score, (real_score, stuffer_score)


def test_dormant_unresponsive_is_downweighted():
    active = extract(_base())
    active["semantic"] = 0.5
    s_active, _, _ = score_candidate(active, False)

    dormant_c = _base()
    dormant_c["redrob_signals"]["last_active_date"] = "2025-08-01"  # ~10 months stale
    dormant_c["redrob_signals"]["recruiter_response_rate"] = 0.05
    dormant = extract(dormant_c)
    dormant["semantic"] = 0.5
    s_dormant, _, _ = score_candidate(dormant, False)

    assert s_active > s_dormant
