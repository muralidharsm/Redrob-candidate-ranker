"""
text_match.py
=============
The semantic channel. A CPU-only, network-free TF-IDF cosine between the JD and
each candidate's *evidence text* (career descriptions + summary). This is what
rescues genuine "Tier-5" candidates who built the right systems but never use
the fashionable vocabulary in a skills list — their work descriptions still land
near the JD in TF-IDF space.

We deliberately use classical TF-IDF rather than a neural encoder so the whole
ranker runs in seconds on CPU with no model download and no network — matching
the challenge's compute constraints and reproducibility requirement.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def semantic_scores(jd_text, evidence_texts):
    """Return a list of cosine similarities (0..1) of each evidence text to the JD."""
    corpus = [jd_text] + evidence_texts
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=60000,
        sublinear_tf=True,
        min_df=2,
    )
    X = vec.fit_transform(corpus)           # row 0 = JD
    sims = linear_kernel(X[0:1], X[1:]).ravel()   # cosine (tf-idf is L2-normalised)
    # Light contrast stretch so the channel is usable as a 0..1 component.
    mx = float(sims.max()) if sims.size else 1.0
    if mx <= 0:
        return [0.0] * len(evidence_texts)
    return [float(s) / mx for s in sims]
