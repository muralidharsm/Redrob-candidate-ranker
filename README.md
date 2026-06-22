# Redrob — Intelligent Candidate Discovery & Ranking

Rank the top-100 candidates from a 100,000-profile pool for the **Senior AI
Engineer (Founding Team)** job description — a transparent, CPU-only,
network-free ranker that reasons about what the JD *means*, not which profile
contains the most AI buzzwords.

```bash
# 1. install (CPU only, no GPU, no network needed at ranking time)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. produce the submission CSV (single command — Stage-3 reproduction)
python rank.py --candidates ./candidates.jsonl --out ./submission.csv

# 3. validate the format before uploading
python validate_submission.py submission.csv
```

`candidates.jsonl` or the gzipped `candidates.jsonl.gz` both work.

**Measured on the released 100k pool:** ~70–95 s wall-clock, ~2.5 GB peak RAM,
CPU-only, no network — comfortably inside the 5 min / 16 GB / CPU-only / no-GPU
/ no-network budget. **0 honeypots in the top 100.**

---

## The problem in one line

The dataset is full of **traps**: ~12 non-engineering job families (HR Manager,
Marketing Manager, Accountant, Mechanical Engineer, …) are deliberately
**stuffed with AI skills**, and ~80 **honeypots** have arithmetically impossible
profiles. A naive "embed the profile, match to the JD" ranker walks straight
into them. The JD itself says so: *"The right answer involves reasoning about the
gap between what the JD says and what the JD means."*

## How we beat the traps

1. **Title + career evidence is decisive, the skills list is not.** Capability
   credit comes from what a candidate *describes doing* in their career history
   (built a recommendation system, ran an A/B test, deployed retrieval to
   production), corroborated by endorsements and usage duration. A "Marketing
   Manager" who lists `RAG`, `Pinecone`, `NDCG` as skills earns almost nothing,
   because none of it shows up in their actual work.
2. **A semantic channel rescues the genuine "Tier-5" candidates.** A classical
   TF-IDF cosine between the JD and each candidate's *work-evidence text* surfaces
   people who built the right systems without using the fashionable vocabulary.
3. **Behavioural signals modulate fit multiplicatively.** A perfect-on-paper
   candidate who's been dormant 6 months with a 5% recruiter-response rate is, per
   the JD, *not actually available* — so they're down-weighted, not boosted.
4. **Honeypots are gated out structurally.** We detect arithmetic
   impossibilities (expert in a skill with 0 months used; a role longer than the
   whole career; stated duration that disagrees with its own dates) and force
   those profiles to score 0. Calibrated to fire on ~0.05 % of the pool — precise,
   not greedy.

## Architecture

```
candidates.jsonl ──► features.extract ──► [evidence text] ──► text_match (TF-IDF cosine vs JD)
        │                  │                                            │
        │            honeypot.is_honeypot                               │
        ▼                  ▼                                            ▼
   (one streaming pass)  gate=0                              scoring.score_candidate
                                                       core(title+evidence+semantic+skills+exp)
                                                                × behavioural_modifier(23 signals)
                                                                          │
                                                          sort (score desc, candidate_id asc)
                                                                          │
                                              top-100 ─► reasoning.make_reasoning ─► submission.csv
```

| Module | Responsibility |
|---|---|
| `src/jd_profile.py` | Structured JD: positive/decoy titles, capability lexicons, anti-signals, weights |
| `src/features.py` | Per-candidate features (evidence-gated, separates work-evidence from skills list) |
| `src/honeypot.py` | Arithmetic impossibility detection (calibrated, low false-positive) |
| `src/text_match.py` | TF-IDF semantic channel (JD vs evidence text) |
| `src/scoring.py` | Continuous weighted core × multiplicative behavioural modifier |
| `src/reasoning.py` | Specific, varied, non-hallucinated 1–2 sentence justifications |
| `rank.py` | Single entrypoint / orchestration |
| `app.py` | Streamlit sandbox: rank a ≤100-candidate sample end-to-end |

## Scoring weights (transparent, hand-set from the JD — not learned)

| Component | Weight | Why |
|---|---|---|
| role_fit (title) | 0.30 | The JD's central instruction: title/career over keywords |
| capability evidence | 0.30 | Retrieval / ranking / evaluation / production, from work descriptions |
| semantic (TF-IDF) | 0.18 | Rescues plain-language Tier-5 candidates |
| skills_trust | 0.09 | Small + evidence-gated (this is the field traps stuff) |
| experience fit | 0.08 | Soft 5–9y band (JD: "range, not a requirement") |
| nlp/ir + domain | 0.05 | JD wants NLP/IR depth; HR-tech a plus |

Plus explicit **penalties** for the JD's "things we do NOT want": services-only
careers, research-only with no production, LLM-wrapper-only, CV/speech-only,
title-chasing, and tech-lead-no-code.

## Reproducibility & constraints

- **Deterministic.** No randomness; same input → same output.
- **No network at ranking time.** TF-IDF is fit locally; no model downloads, no
  API calls. No GPU.
- **Single command** produces `submission.csv` (see top). No manual edits, no
  hidden steps.
- **No pre-computation required** — embeddings/index are computed in-process in
  the same sub-2-minute run.

## Tests

```bash
python -m pytest tests/ -q      # honeypot + scoring sanity checks
```

## Repo layout

```
rank.py                     # entrypoint
validate_submission.py      # bundle format validator (run before upload)
submission_metadata.yaml    # mirrors portal metadata
app.py                      # Streamlit sandbox (small-sample reproduction)
Dockerfile                  # alternative sandbox: docker build + run
requirements.txt
data/job_description.txt    # the JD the ranker reads
data/sample_candidates.json # 50-candidate sample for the sandbox
src/                        # the modules above
tests/
```
