import hashlib
import os
import pickle
import re
import time
from pathlib import Path

import networkx as nx
import pandas as pd
from groq import APIConnectionError, Groq, RateLimitError
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
GRAPH_PATH = PROJECT_DIR / "results" / "graph.gpickle"
load_dotenv(PROJECT_DIR / ".env")

with open(GRAPH_PATH, "rb") as f:
    G = pickle.load(f)
if not G.is_multigraph():
    raise RuntimeError("Rebuild the graph by running step1_setup.py first.")
with open(GRAPH_PATH, "rb") as f:
    GRAPH_FINGERPRINT = hashlib.file_digest(f, "sha256").hexdigest()
NODE_SET = set(G.nodes())
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Set GROQ_API_KEY in the environment or .env file.")
    return Groq(api_key=api_key, max_retries=0)


groq_client = None


def _rate_limit_retry_delay(error, retry_number):
    response = getattr(error, "response", None)
    retry_after = response.headers.get("retry-after") if response else None
    if retry_after:
        try:
            return max(float(retry_after), 0.0)
        except ValueError:
            pass

    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", str(error), re.I)
    if match:
        return float(match.group(1))
    return min(2**retry_number, 30)


def extract_subgraph(seed_entity, max_hops=2, max_edges=50):
    if seed_entity not in NODE_SET:
        return "NO_ENTITY_FOUND_IN_GRAPH"
    edges = list(nx.bfs_edges(G, seed_entity, depth_limit=max_hops))[:max_edges]
    triples = []
    for u, v in edges:
        edge_data = G.get_edge_data(u, v)
        edge_attributes = edge_data.values() if G.is_multigraph() else [edge_data]
        triples.extend(
            f"({u}) -[{data['relation']}]-> ({v})" for data in edge_attributes
        )
    return "\n".join(triples)


def call_llm(prompt):
    global groq_client
    if groq_client is None:
        groq_client = get_groq_client()

    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except (RateLimitError, APIConnectionError) as exc:
            if attempt == max_retries:
                raise
            if isinstance(exc, RateLimitError):
                delay = _rate_limit_retry_delay(exc, attempt) + 0.2
                reason = "rate limit"
            else:
                delay = min(2**attempt, 8)
                reason = "connection failure; check internet/DNS"
            print(
                f"Groq {reason}; retrying in {delay:.1f}s "
                f"(retry {attempt + 1}/{max_retries})."
            )
            time.sleep(delay)

    if not response.choices or response.choices[0].message.content is None:
        raise RuntimeError("Groq returned an empty response.")

    answer = response.choices[0].message.content.strip()
    tokens = response.usage.total_tokens if response.usage else 0
    return answer, int(tokens)


def run_baseline():
    df = pd.read_csv(PROJECT_DIR / "results" / "test_queries.csv")
    records = []

    for _, row in df.iterrows():
        t0 = time.time()
        subgraph = extract_subgraph(row["seed_entity"])
        prompt = f"""Use ONLY the Knowledge Graph triples below to answer the question. If the answer cannot be found in the triples, reply with UNANSWERABLE.

Triples:
{subgraph}

Question: {row['query']}"""

        answer, tokens = call_llm(prompt)
        latency_ms = round((time.time() - t0) * 1000, 2)

        records.append({
            "query": row["query"],
            "graph_fingerprint": GRAPH_FINGERPRINT,
            "category": row["category"],
            "is_answerable": row["is_answerable"],
            "subgraph_found": subgraph != "NO_ENTITY_FOUND_IN_GRAPH",
            "tokens_used": tokens,
            "latency_ms": latency_ms,
            "llm_output": answer,
        })

    res_df = pd.DataFrame(records)
    res_df.to_csv(PROJECT_DIR / "results" / "baseline_results.csv", index=False)

    print("\n--- BASELINE SUMMARY ---")
    print(f"Total Queries Run: {len(res_df)}")
    print(f"Total Tokens Consumed: {res_df['tokens_used'].sum()}")
    print(
        "Tokens Wasted on Unanswerable Queries:"
        f" {res_df[res_df['is_answerable'] == 0]['tokens_used'].sum()}"
    )
    print(f"Average Latency: {res_df['latency_ms'].mean():.2f} ms")


if __name__ == "__main__":
    run_baseline()
