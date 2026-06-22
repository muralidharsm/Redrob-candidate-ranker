"""
jd_profile.py
=============
A *structured* encoding of the Senior AI Engineer JD.

The whole point of this challenge is to rank on what the JD *means*, not on
which profile contains the most AI buzzwords. So instead of throwing the raw JD
text at an embedding model and hoping, we read the JD like a hiring manager and
turn it into explicit, inspectable signals:

  - POSITIVE_TITLE_PATTERNS : individual-contributor engineering roles the JD wants
  - NEGATIVE_TITLE_PATTERNS : decoy / non-engineering roles (the keyword-stuffer trap)
  - EVIDENCE                 : grouped lexicons for the capabilities the JD calls
                               "things you absolutely need" + "nice to have"
  - ANTI                     : the JD's explicit "things we do NOT want" section
  - LOCATION_HUBS            : Pune / Noida / NCR / etc.

Every weight and pattern here is a design decision we can defend in the Stage-5
interview. Nothing is learned from hidden labels (we have none); this is a
transparent, rule-grounded prior over the JD.
"""

import re

# The JD text itself (kept verbatim for the TF-IDF semantic channel).
JD_PATH = "data/job_description.txt"

# --- Titles the JD explicitly wants (IC engineers who ship) -------------------
POSITIVE_TITLE_PATTERNS = [
    (r"\b(senior |staff |principal |lead |sr\.? )?(ai|ml|machine learning|applied)\b.*\bengineer\b", 1.00),
    (r"\bapplied (ml |ai )?scientist\b", 0.95),
    (r"\brecommendation systems? engineer\b", 1.00),
    (r"\bsearch engineer\b", 0.98),
    (r"\b(nlp|information retrieval|ir|relevance) engineer\b", 0.96),
    (r"\bresearch engineer\b", 0.80),          # OK *if* production evidence exists
    (r"\b(data scientist)\b", 0.72),           # adjacent; needs eng/production evidence
    (r"\b(backend|data|analytics|platform|software|full[- ]?stack) engineer\b", 0.60),
    (r"\b(software|backend) developer\b", 0.45),
    (r"\bmlops? engineer\b", 0.70),
]

# --- Decoy / non-engineering titles (the trap) --------------------------------
# These roles are stuffed with AI skills in the dataset but are NOT a fit.
NEGATIVE_TITLE_PATTERNS = [
    r"\bbusiness analyst\b", r"\bhr manager\b", r"\bhuman resources?\b",
    r"\bmechanical engineer\b", r"\bcivil engineer\b", r"\belectrical engineer\b",
    r"\baccountant\b", r"\bproject manager\b", r"\bprogram manager\b",
    r"\bcustomer support\b", r"\bsupport (engineer|specialist|executive)\b",
    r"\boperations? manager\b", r"\bcontent writer\b", r"\bcopywriter\b",
    r"\bsales (executive|manager|representative)\b", r"\baccount manager\b",
    r"\bgraphic designer\b", r"\bui/?ux designer\b", r"\bmarketing manager\b",
    r"\bdigital marketing\b", r"\brecruiter\b", r"\bteacher\b", r"\bprofessor\b",
    r"\bproduct manager\b",   # PM, not the IC eng role this JD is for
]

# --- Capability evidence (grouped). Matched against career *descriptions* +
#     summary, i.e. evidence of work done, not a self-reported skills list. ----
EVIDENCE = {
    # JD: "Production experience with embeddings-based retrieval / vector DBs"
    "retrieval": [
        "embedding", "embeddings", "sentence-transformer", "sentence transformers",
        "bge", " e5 ", "bm25", "faiss", "pinecone", "weaviate", "qdrant", "milvus",
        "opensearch", "elasticsearch", "elastic search", "vector database", "vector db",
        "vector search", "semantic search", "dense retrieval", "hybrid retrieval",
        "hybrid search", "approximate nearest neighbor", " ann ", "hnsw", "nearest neighbor",
        "knn", "two-tower", "two tower", "bi-encoder", "cross-encoder",
    ],
    # JD: ranking / recsys / matching is the literal job
    "ranking": [
        "ranking", "re-rank", "rerank", "learning to rank", "learning-to-rank", " ltr ",
        "recommendation", "recommender", "recsys", "recommendation system",
        "search relevance", "relevance", "matching", "match", "personalization",
        "personalisation", "candidate ranking", "feed ranking", "ad ranking",
    ],
    # JD: "designing evaluation frameworks for ranking systems"
    "evaluation": [
        "ndcg", " mrr ", " map ", "mean average precision", "precision@", "recall@",
        "a/b test", "ab test", "a/b testing", "online experiment", "offline eval",
        "offline metric", "offline-to-online", "holdout", "ctr", "engagement metric",
        "experiment", "uplift",
    ],
    # JD: "embeddings, retrieval, ranking, LLMs, fine-tuning"; nice-to-have LoRA/PEFT
    "llm": [
        " llm ", "llms", "large language model", "fine-tune", "fine tuning", "finetune",
        "lora", "qlora", "peft", " rag ", "retrieval augmented", "retrieval-augmented",
        "transformer", "bert", "gpt", "prompt", "distillation", "quantization",
    ],
    # JD: production deployment to real users at scale is mandatory
    "production": [
        "production", "in production", "deployed", "deployment", "real users", "live",
        "at scale", "scale", "latency", "throughput", "serving", "inference",
        "pipeline", "on-call", "on call", "sla", "p99", "qps", "millions of",
        "high traffic", "low latency",
    ],
    # JD: wants NLP / IR depth (explicitly down-weights CV/speech/robotics-only)
    "nlp_ir": [
        " nlp ", "natural language", "information retrieval", "text classification",
        "language model", "named entity", "text mining", "query understanding",
        "tokeniz", "semantic",
    ],
    # XGBoost / neural LTR nice-to-have
    "ltr_models": [
        "xgboost", "lightgbm", "gradient boosted", "gbdt", "learning to rank",
    ],
    # HR-tech / marketplace domain nice-to-have
    "domain": [
        "recruit", "hiring", "talent", "candidate", "marketplace", "two-sided",
        "hr-tech", "hr tech", "job matching", "applicant",
    ],
}

# --- The JD's explicit "things we do NOT want" --------------------------------
SERVICES_COMPANIES = [
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "tech mahindra", "hcl", "ltimindtree", "mindtree", "mphasis",
    "igate", "larsen & toubro infotech", "lti", "deloitte", "ibm services",
]

RESEARCH_ONLY_MARKERS = [
    "research scientist", "postdoc", "post-doctoral", "phd student", "doctoral",
    "academic", "university research", "research lab", "research assistant",
    "publication", "published", "thesis",
]

LLM_WRAPPER_MARKERS = [
    "langchain", "llamaindex", "openai api", "chatgpt api", "called openai",
    "gpt-4 api", "wrapper around", "prompt chaining",
]

CV_SPEECH_ROBOTICS = [
    "computer vision", "opencv", "image classification", "object detection",
    "image segmentation", "speech recognition", " asr ", "text-to-speech",
    "robotics", " slam ", "lidar", "autonomous", "point cloud",
]

# --- Location ----------------------------------------------------------------
LOCATION_HUBS = [
    "pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram", "ncr",
    "hyderabad", "mumbai", "bangalore", "bengaluru",
]

# --- Component weights (sum of positive components ~1.0). Documented rationale:
#   role_fit + evidence dominate because the JD's central instruction is
#   "reason about title/career vs keyword list". semantic is a supporting
#   channel that rescues plain-language (Tier-5) candidates. skills_trust is
#   deliberately small and *evidence-gated* because the skills list is the
#   exact field the trap candidates stuff.
WEIGHTS = {
    "role_fit":      0.30,
    "evidence":      0.30,
    "semantic":      0.18,
    "skills_trust":  0.09,
    "experience":    0.08,
    "nlp_ir_domain": 0.05,
}

# Penalty magnitudes (subtracted from the core score, then clamped to >=0).
PENALTIES = {
    "services_only":     0.45,
    "research_only":     0.40,
    "llm_wrapper_only":  0.30,
    "cv_speech_only":    0.30,
    "title_chaser":      0.12,
    "tech_lead_no_code": 0.18,
    "non_ic_title":      0.55,   # decoy title with no engineering evidence
}


def _compile(patterns):
    return [(re.compile(p, re.I), w) for p, w in patterns]


POS_TITLE_RE = _compile(POSITIVE_TITLE_PATTERNS)
NEG_TITLE_RE = [re.compile(p, re.I) for p in NEGATIVE_TITLE_PATTERNS]


def load_jd_text(base_dir="."):
    import os
    path = os.path.join(base_dir, JD_PATH)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return JD_FALLBACK_TEXT


# A compact JD summary used for the TF-IDF semantic channel if the full text
# file is unavailable. (The full JD is shipped in data/job_description.txt.)
JD_FALLBACK_TEXT = (
    "Senior AI Engineer founding team. Own the intelligence layer: ranking, "
    "retrieval and matching systems that decide what recruiters see. Production "
    "experience with embeddings-based retrieval (sentence-transformers, BGE, E5), "
    "vector databases and hybrid search (FAISS, Pinecone, Weaviate, Qdrant, "
    "OpenSearch, Elasticsearch). Strong Python. Designing evaluation frameworks "
    "for ranking systems: NDCG, MRR, MAP, A/B testing, offline-to-online "
    "correlation. LLM fine-tuning LoRA QLoRA PEFT, learning-to-rank XGBoost or "
    "neural, recommendation and search at scale to real users. Product engineer "
    "who ships, not pure researcher. Not consulting-only, not LLM-wrapper-only, "
    "not computer-vision or speech only. Pune or Noida, India."
)
