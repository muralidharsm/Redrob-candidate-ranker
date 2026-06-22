"""
app.py — Sandbox demo (HuggingFace Spaces / Streamlit Cloud)
============================================================
Satisfies the challenge's mandatory sandbox requirement (Section 10.5): a hosted
environment where the ranker runs end-to-end on a small (<=100) candidate sample
and produces a ranked CSV, within the CPU/time budget.

Run locally:
    streamlit run app.py
"""

import io
import json
import streamlit as st

import rank as ranker

st.set_page_config(page_title="Redrob Candidate Ranker", layout="wide")
st.title("Redrob — Intelligent Candidate Ranking (sandbox)")
st.caption("Upload up to 100 candidate records (JSONL or JSON array) — the ranker "
           "runs end-to-end on CPU and returns a ranked CSV. No network, no GPU.")

up = st.file_uploader("Candidate sample (.jsonl or .json)", type=["jsonl", "json"])
use_sample = st.checkbox("Use bundled 50-candidate sample instead", value=not up)


def _load(file_or_path):
    if hasattr(file_or_path, "read"):
        raw = file_or_path.read().decode("utf-8")
    else:
        raw = open(file_or_path, encoding="utf-8").read()
    raw = raw.strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(l) for l in raw.splitlines() if l.strip()]


if st.button("Rank candidates", type="primary"):
    cands = _load("data/sample_candidates.json") if use_sample else _load(up)
    cands = cands[:100]
    # write a temp jsonl and reuse the exact production pipeline
    tmp = "/tmp/_sandbox_input.jsonl"
    with open(tmp, "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c) + "\n")
    rows, hp = ranker.rank(tmp, "/tmp/_sandbox_out.csv", base_dir=".", verbose=False)
    st.success(f"Ranked {len(cands)} candidates · {hp} honeypots in output.")
    table = [{"rank": r[1], "candidate_id": r[0], "score": r[2], "reasoning": r[3]}
             for r in rows]
    st.dataframe(table, use_container_width=True, hide_index=True)
    csv_bytes = open("/tmp/_sandbox_out.csv", "rb").read()
    st.download_button("Download ranked CSV", csv_bytes,
                       file_name="submission_sample.csv", mime="text/csv")
