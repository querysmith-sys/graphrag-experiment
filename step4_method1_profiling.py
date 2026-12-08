import hashlib
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
GRAPH_PATH = PROJECT_DIR / "results" / "graph.gpickle"

with open(GRAPH_PATH, "rb") as f:
    G = pickle.load(f)
if not G.is_multigraph():
    raise RuntimeError("Rebuild the graph by running step1_setup.py first.")
with open(GRAPH_PATH, "rb") as f:
    GRAPH_FINGERPRINT = hashlib.file_digest(f, "sha256").hexdigest()

NODE_SET = set(G.nodes())
QUERIES_DF = pd.read_csv(PROJECT_DIR / "results" / "test_queries.csv")

RELATION_PATTERNS = {
    "directed_by": re.compile(r"\b(?:directed|director|directors|directs|directing)\b"),
    "written_by": re.compile(
        r"\b(?:write|writes|wrote|written|writer|writers|screenwriter|"
        r"screenwriters|screenplay|screenplays)\b"
    ),
    "starred_actors": re.compile(
        r"\b(?:starred|stars|star|actors?|acted|acting|cast|appear|"
        r"appears|appeared)\b"
    ),
    "release_year": re.compile(r"\b(?:release|released|year|years|when)\b"),
    "has_genre": re.compile(r"\b(?:genre|genres|type|types)\b"),
    "in_language": re.compile(r"\blanguages?\b"),
    "has_tags": re.compile(
        r"\b(?:about|describe|describes|described|terms?|applicable|words?)\b"
    ),
    "has_imdb_rating": re.compile(r"\bratings?\b"),
    "has_imdb_votes": re.compile(r"\bvotes?\b"),
}

SINGLE_RELATION_PATTERNS = {
    "release_year",
    "has_genre",
    "in_language",
    "has_tags",
    "has_imdb_rating",
    "has_imdb_votes",
}

SHARED_RELATION_PATTERNS = {
    "directed_by": re.compile(
        r"\b(?:share|shares|shared|same)\b(?:\s+\w+){0,2}\s+directors?\b"
    ),
    "written_by": re.compile(
        r"\b(?:share|shares|shared|same)\b(?:\s+\w+){0,2}\s+"
        r"(?:writers?|screenwriters?|screenplays?)\b"
    ),
    "starred_actors": re.compile(
        r"\b(?:share|shares|shared|same)\b(?:\s+\w+){0,2}\s+actors?\b"
    ),
}

NON_MOVIE_DOMAIN_PATTERN = re.compile(
    r"\b(?:novel|book|video game|games?|world cup|fifa|country|capital|"
    r"boiling point|chemical|symbol|mountain|painted|painting|moon landing|"
    r"founded|founder)\b"
)

RELATION_ADJACENCY = defaultdict(lambda: defaultdict(set))
SUPPORTED_RELATIONS = set()
for source, target, edge_data in G.edges(data=True):
    relation = edge_data["relation"]
    base_relation = relation.removeprefix("rev_")
    SUPPORTED_RELATIONS.add(base_relation)
    RELATION_ADJACENCY[base_relation][source].add(target)


def _required_relations(query, seed_entity):
    query_without_seed = re.sub(
        re.escape(str(seed_entity)), " ", query, flags=re.IGNORECASE
    )
    normalized_query = query_without_seed.lower()

    if NON_MOVIE_DOMAIN_PATTERN.search(normalized_query):
        return [], "non_movie_domain"

    required = []
    for relation, pattern in RELATION_PATTERNS.items():
        if relation not in SUPPORTED_RELATIONS:
            continue

        occurrences = len(pattern.findall(normalized_query))
        if relation in SINGLE_RELATION_PATTERNS:
            occurrences = int(occurrences > 0)
        elif (
            occurrences == 1
            and SHARED_RELATION_PATTERNS.get(relation)
            and SHARED_RELATION_PATTERNS[relation].search(normalized_query)
        ):
            occurrences = 2
        required.extend([relation] * occurrences)

    if not required:
        return [], "no_supported_relation_detected"
    if len(required) > 3:
        return required, "relation_path_exceeds_three_hops"
    return required, ""


def _has_relation_path(seed_entity, required_relations):
    def search(node, remaining, visited):
        if not remaining:
            return True

        tried_relations = set()
        for index, relation in enumerate(remaining):
            if relation in tried_relations:
                continue
            tried_relations.add(relation)
            for neighbor in RELATION_ADJACENCY[relation].get(node, ()):
                if neighbor in visited:
                    continue
                next_remaining = remaining[:index] + remaining[index + 1 :]
                if search(neighbor, next_remaining, visited | {neighbor}):
                    return True
        return False

    return search(seed_entity, tuple(required_relations), {seed_entity})


def kg_profile_gate(query, seed_entity):
    started_at = time.perf_counter()
    if seed_entity not in NODE_SET:
        reason = "seed_entity_missing"
        required_relations = []
        allow = False
    else:
        required_relations, reason = _required_relations(query, seed_entity)
        allow = not reason and _has_relation_path(seed_entity, required_relations)
        if not allow and not reason:
            reason = "required_relation_path_missing"
        elif allow:
            reason = "matching_relation_path_found"

    gate_ms = round((time.perf_counter() - started_at) * 1000, 4)
    return allow, gate_ms, required_relations, reason


def run_method1():
    baseline_df = pd.read_csv(PROJECT_DIR / "results" / "baseline_results.csv")
    if "graph_fingerprint" not in baseline_df:
        raise ValueError(
            "Baseline results do not record the current graph version. "
            "Rerun step3_baseline.py before step4_method1_profiling.py."
        )
    if set(baseline_df["graph_fingerprint"]) != {GRAPH_FINGERPRINT}:
        raise ValueError(
            "Baseline results were generated with a different graph. "
            "Rerun step3_baseline.py before step4_method1_profiling.py."
        )
    if QUERIES_DF["query"].duplicated().any() or baseline_df["query"].duplicated().any():
        raise ValueError("Queries must be unique to align baseline results safely.")
    if set(QUERIES_DF["query"]) != set(baseline_df["query"]):
        raise ValueError(
            "Baseline results and test queries must contain the same queries. "
            "Rerun step 3 if the benchmark changed."
        )

    baseline_by_query = baseline_df.set_index("query")
    records = []
    for row in QUERIES_DF.itertuples(index=False):
        baseline = baseline_by_query.loc[row.query]
        allow, gate_ms, required, reason = kg_profile_gate(
            row.query, row.seed_entity
        )
        tokens = float(baseline["tokens_used"]) if allow else 0
        latency = (
            round(gate_ms + float(baseline["latency_ms"]), 2)
            if allow
            else gate_ms
        )

        records.append({
            "query": row.query,
            "seed_entity": row.seed_entity,
            "category": row.category,
            "is_answerable": int(row.is_answerable),
            "predicted_answerable": int(allow),
            "required_relations": "|".join(required),
            "gate_reason": reason,
            "tokens_used": tokens,
            "latency_ms": latency,
        })

    results = pd.DataFrame(records)
    results.to_csv(PROJECT_DIR / "results" / "method1_results.csv", index=False)

    answerable = results["is_answerable"] == 1
    predicted_answerable = results["predicted_answerable"] == 1
    true_positive = int((answerable & predicted_answerable).sum())
    false_negative = int((answerable & ~predicted_answerable).sum())
    true_negative = int((~answerable & ~predicted_answerable).sum())
    false_positive = int((~answerable & predicted_answerable).sum())
    accuracy = (results["is_answerable"] == results["predicted_answerable"]).mean()
    unanswerable_count = int((~answerable).sum())
    wasted_tokens = results.loc[~answerable, "tokens_used"].sum()
    baseline_tokens = baseline_df["tokens_used"].sum()
    gated_tokens = results["tokens_used"].sum()
    token_savings = (
        (1 - gated_tokens / baseline_tokens) * 100 if baseline_tokens else 0
    )

    print("--- METHOD 1 (KG RELATION-PATH GATE) RESULTS ---")
    print(f"Gate Accuracy: {accuracy * 100:.1f}%")
    print(f"Answerable Queries Allowed (True Positives): {true_positive}/{int(answerable.sum())}")
    print(f"Answerable Queries Blocked (False Negatives): {false_negative}/{int(answerable.sum())}")
    print(f"Unanswerable Queries Blocked (True Negatives): {true_negative}/{unanswerable_count}")
    print(f"Unanswerable Queries Allowed (False Positives): {false_positive}/{unanswerable_count}")
    print(f"Baseline Tokens: {baseline_tokens:.0f}")
    print(f"Estimated Tokens After Gate: {gated_tokens:.0f}")
    print(f"Estimated Token Savings: {token_savings:.1f}%")
    print(f"Tokens Wasted on Unanswerable Queries: {wasted_tokens:.0f}")
    print(f"Average Estimated Latency: {results['latency_ms'].mean():.2f} ms")


if __name__ == "__main__":
    run_method1()
