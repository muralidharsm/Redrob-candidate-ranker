# Alternative sandbox: build + run reproduces the ranker on a sample with no network.
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir scikit-learn numpy scipy
COPY . .
# Default: rank the bundled 50-candidate sample (swap --candidates for the full pool)
CMD ["python", "rank.py", "--candidates", "data/sample_candidates.json", "--out", "submission_sample.csv"]
