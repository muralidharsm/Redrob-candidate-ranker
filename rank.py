#!/usr/bin/env python3
"""
rank.py — Intelligent Candidate Discovery & Ranking
===================================================
Single entrypoint. Produces the top-100 submission CSV from candidates.jsonl.

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Pipeline (all CPU-only, no network, deterministic):
    1. Stream candidates -> extract interpretable features + evidence text,
       flag honeypots (impossible profiles) in the same pass.
    2. TF-IDF semantic channel: cosine(JD, evidence_text) for every candidate.
    3. Score: transparent weighted core (title + capability evidence + semantic
       + evidence-gated skills + experience) MINUS the JD's explicit anti-signals,
       times a multiplicative behavioural modifier from the 23 Redrob signals.
       Honeypots are forced to 0.
    4. Rank by (score desc, candidate_id asc); take top 100; write CSV with
       monotonic non-increasing scores and per-candidate reasoning.

Reproducibility: see README.md. Runs in ~1-2 min on a 16 GB CPU machine for the
full 100k pool. Gzipped (.jsonl.gz) input is supported transparently.
"""

import argparse
import csv
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import jd_profile as J
from src import features as F
from src import scoring as S
from src import reasoning as R
from src.honeypot import is_honeypot
from src.text_match import semantic_scores


def _open(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_and_featurize(path, limit=None):
    feats, ids, ev_texts, hp_flags = [], [], [], []
    n_hp = 0
    with _open(path) as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            hp = is_honeypot(c)
            f = F.extract(c)
            feats.append(f)
            ids.append(c["candidate_id"])
            ev_texts.append(f["evidence_text"])
            hp_flags.append(hp)
            if hp:
                n_hp += 1
    return ids, feats, ev_texts, hp_flags, n_hp


def rank(candidates_path, out_path, base_dir=".", limit=None, verbose=True):
    t0 = time.time()
    jd_text = J.load_jd_text(base_dir)

    ids, feats, ev_texts, hp_flags, n_hp = load_and_featurize(candidates_path, limit)
    if verbose:
        print(f"[rank] loaded {len(ids)} candidates "
              f"({n_hp} honeypots gated) in {time.time()-t0:.1f}s")

    # Semantic channel
    sem = semantic_scores(jd_text, ev_texts)
    for f, s in zip(feats, sem):
        f["semantic"] = s

    # Score
    scored = []
    for cid, f, hp in zip(ids, feats, hp_flags):
        sc, mod, notes = S.score_candidate(f, hp)
        f["recency_days"] = notes.get("recency_days", 0)
        scored.append((sc, cid, f))

    # Rank: score desc, candidate_id asc (validator's required tie-break)
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = scored[:100]

    # Normalise display scores into (0, 1]: divide by the top score so rank 1 is
    # ~1.0 and the rest scale down smoothly. Then enforce strictly non-increasing
    # printed values (clamp to <= previous) to satisfy the validator.
    top_max = top[0][0] if top and top[0][0] > 0 else 1.0
    rows = []
    prev = None
    for rank_i, (sc, cid, f) in enumerate(top, start=1):
        disp = round(sc / top_max, 6) if top_max > 0 else 0.0
        if prev is not None and disp > prev:
            disp = prev
        prev = disp
        reasoning = R.make_reasoning(f, rank_i)
        rows.append((cid, rank_i, f"{disp:.6f}", reasoning))

    with open(out_path, "w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])
        for cid, rk, sc, rs in rows:
            w.writerow([cid, rk, sc, rs])

    # Honeypot rate in the produced top-100 (Stage-3 disqualifier if >10%).
    top_ids = {cid for _, cid, _ in top}
    hp_in_top = sum(1 for cid, hp in zip(ids, hp_flags) if hp and cid in top_ids)
    if verbose:
        print(f"[rank] wrote {out_path} ({len(rows)} rows) in {time.time()-t0:.1f}s total")
        print(f"[rank] honeypots in top-100: {hp_in_top} "
              f"({hp_in_top/ max(len(rows),1):.1%})")
    return rows, hp_in_top


def main():
    ap = argparse.ArgumentParser(description="Redrob Intelligent Candidate Ranker")
    ap.add_argument("--candidates", required=True, help="path to candidates.jsonl(.gz)")
    ap.add_argument("--out", default="submission.csv", help="output CSV path")
    ap.add_argument("--base-dir", default=os.path.dirname(os.path.abspath(__file__)),
                    help="repo base dir (for data/job_description.txt)")
    ap.add_argument("--limit", type=int, default=None, help="debug: cap candidates")
    args = ap.parse_args()
    rank(args.candidates, args.out, base_dir=args.base_dir, limit=args.limit)


if __name__ == "__main__":
    main()
