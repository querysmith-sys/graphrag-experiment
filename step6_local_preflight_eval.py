import json
import pickle
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd

from step4_method1_profiling import GRAPH_FINGERPRINT, G, kg_profile_gate, _required_relations

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
QUERIES_PATH = RESULTS_DIR / "experiment_queries.csv"
GRAPH_PATH = RESULTS_DIR / "graph.gpickle"
DECISIONS_PATH = RESULTS_DIR / "local_preflight_decisions.csv"
SUMMARY_PATH = RESULTS_DIR / "local_preflight_comparison.csv"
MAX_HOPS = 2
MAX_EDGES = 50


def _retrieved_context(seed_entity):
    if seed_entity not in G:
        return [], set()

    bfs_edges = list(nx.bfs_edges(G, seed_entity, depth_limit=MAX_HOPS))[:MAX_EDGES]
    triples = []
    retrieved_nodes = {seed_entity}
    for source, target in bfs_edges:
        retrieved_nodes.add(source)
        retrieved_nodes.add(target)
        edge_data = G.get_edge_data(source, target)
        for attributes in edge_data.values():
            triples.append((source, attributes["relation"], target))
    return triples, retrieved_nodes


def _has_bounded_relation_path(seed_entity, required_relations, triples):
    adjacency = defaultdict(lambda: defaultdict(set))
    for source, relation, target in triples:
        base_relation = relation.removeprefix("rev_")
        adjacency[base_relation][source].add(target)
        adjacency[base_relation][target].add(source)

    def search(node, remaining, visited):
        if not remaining:
            return True

        tried_relations = set()
        for index, relation in enumerate(remaining):
            if relation in tried_relations:
                continue
            tried_relations.add(relation)
            for neighbor in adjacency[relation].get(node, ()):
                if neighbor in visited:
                    continue
                next_remaining = remaining[:index] + remaining[index + 1 :]
                if search(neighbor, next_remaining, visited | {neighbor}):
                    return True
        return False

    return search(seed_entity, tuple(required_relations), {seed_entity})


def _bounded_preflight(query, seed_entity, triples):
    if seed_entity not in G:
        return False, "seed_entity_missing"
    required, reason = _required_relations(query, seed_entity)
    if reason:
        return False, reason
    if not _has_bounded_relation_path(seed_entity, required, triples):
        return False, "required_path_missing_from_retrieved_context"
    return True, "path_found_within_retrieval_budget"


def _confusion_metrics(actual, predicted):
    actual = pd.Series(actual, dtype=bool)
    predicted = pd.Series(predicted, dtype=bool)
    tp = int((actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / len(actual) if len(actual) else 0.0
    return {
        "accuracy_pct": round(accuracy * 100, 2),
        "precision_pct": round(precision * 100, 2),
        "answerable_recall_pct": round(recall * 100, 2),
        "unanswerable_specificity_pct": round(specificity * 100, 2),
        "true_positive": tp,
        "false_negative": fn,
        "true_negative": tn,
        "false_positive": fp,
    }


def _evaluate():
    if not QUERIES_PATH.is_file():
        raise FileNotFoundError(f"Missing benchmark: {QUERIES_PATH}")
    if not GRAPH_PATH.is_file():
        raise FileNotFoundError(f"Missing graph: {GRAPH_PATH}")

    queries = pd.read_csv(QUERIES_PATH)
    required_columns = {
        "query",
        "seed_entity",
        "ground_truth",
        "is_answerable",
        "category",
        "hop",
    }
    missing_columns = required_columns - set(queries.columns)
    if missing_columns:
        raise ValueError(f"Benchmark is missing columns: {sorted(missing_columns)}")
    if queries["query"].duplicated().any():
        raise ValueError("Benchmark queries must be unique.")

    with GRAPH_PATH.open("rb") as file:
        graph = pickle.load(file)
    with (RESULTS_DIR / "summary_map.json").open(encoding="utf-8") as file:
        capability_summary = json.load(file)

    if not graph.is_multigraph():
        raise RuntimeError("Graph must be a MultiDiGraph; rebuild with step1_setup.py.")
    if graph.number_of_nodes() != G.number_of_nodes():
        raise RuntimeError("Loaded graph does not match the graph used by Idea 1.")

    records = []
    for row in queries.itertuples(index=False):
        full_allow, full_gate_ms, full_required, full_reason = kg_profile_gate(
            row.query, row.seed_entity
        )
        triples, retrieved_nodes = _retrieved_context(row.seed_entity)
        bounded_allow, bounded_reason = _bounded_preflight(
            row.query, row.seed_entity, triples
        )
        answers = (
            []
            if int(row.is_answerable) == 0
            else [answer.strip() for answer in str(row.ground_truth).split("|")]
        )
        all_gold_answers_retrieved = bool(answers) and all(
            answer in retrieved_nodes for answer in answers
        )
        records.append({
            "query": row.query,
            "seed_entity": row.seed_entity,
            "category": row.category,
            "hop": int(row.hop),
            "dataset_answerable": int(row.is_answerable),
            "retriever_answerable": int(
                int(row.is_answerable) == 1 and all_gold_answers_retrieved
            ),
            "all_gold_answers_in_retrieved_context": int(all_gold_answers_retrieved),
            "retrieved_triple_count": len(triples),
            "idea1_allow": int(full_allow),
            "idea1_reason": full_reason,
            "idea1_required_relations": "|".join(full_required),
            "idea1_gate_ms": full_gate_ms,
            "bounded_preflight_allow": int(bounded_allow),
            "bounded_preflight_reason": bounded_reason,
        })

    decisions = pd.DataFrame(records)
    decisions["graph_fingerprint"] = GRAPH_FINGERPRINT
    decisions.to_csv(DECISIONS_PATH, index=False)

    baseline_triples = int(decisions["retrieved_triple_count"].sum())
    rows = []
    for method, prediction_column in (
        ("Idea 1: full-KG relation path", "idea1_allow"),
        ("Budget-matched bounded preflight", "bounded_preflight_allow"),
    ):
        predicted = decisions[prediction_column]
        dataset_metrics = _confusion_metrics(decisions["dataset_answerable"], predicted)
        operational_metrics = _confusion_metrics(
            decisions["retriever_answerable"], predicted
        )
        blocked = int((predicted == 0).sum())
        blocked_triples = int(
            decisions.loc[predicted == 0, "retrieved_triple_count"].sum()
        )
        rows.append({
            "method": method,
            "dataset_label_accuracy_pct": dataset_metrics["accuracy_pct"],
            "dataset_label_precision_pct": dataset_metrics["precision_pct"],
            "dataset_answerable_recall_pct": dataset_metrics["answerable_recall_pct"],
            "dataset_unanswerable_specificity_pct": dataset_metrics[
                "unanswerable_specificity_pct"
            ],
            "dataset_false_negatives": dataset_metrics["false_negative"],
            "dataset_false_positives": dataset_metrics["false_positive"],
            "retriever_label_accuracy_pct": operational_metrics["accuracy_pct"],
            "retriever_label_precision_pct": operational_metrics["precision_pct"],
            "retriever_answerable_recall_pct": operational_metrics[
                "answerable_recall_pct"
            ],
            "retriever_unanswerable_specificity_pct": operational_metrics[
                "unanswerable_specificity_pct"
            ],
            "retriever_false_negatives": operational_metrics["false_negative"],
            "retriever_false_positives": operational_metrics["false_positive"],
            "queries_blocked": blocked,
            "query_calls_potentially_avoided_pct": round(
                blocked / len(decisions) * 100, 2
            ),
            "retrieved_triples_in_all_contexts": baseline_triples,
            "retrieved_triples_not_sent_to_answer_llm": blocked_triples,
            "retrieved_context_triple_proxy_savings_pct": round(
                blocked_triples / baseline_triples * 100, 2
            )
            if baseline_triples
            else 0.0,
            "accounting_note": (
                "Call and triple-context proxies only; no tokenizer or LLM usage "
                "was invoked. Retriever answerability requires every gold answer "
                "for positive queries to occur in the current 2-hop/50-edge context."
            ),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False)
    print("Gold-answer coverage in current retriever context:")
    print(
        decisions.loc[decisions["dataset_answerable"] == 1]
        .groupby("hop")["all_gold_answers_in_retrieved_context"]
        .agg(["sum", "count", "mean"])
        .to_string()
    )
    print("\nGate comparison:")
    print(
        summary[
            [
                "method",
                "dataset_label_accuracy_pct",
                "dataset_answerable_recall_pct",
                "dataset_unanswerable_specificity_pct",
                "retriever_label_accuracy_pct",
                "retriever_answerable_recall_pct",
                "queries_blocked",
                "query_calls_potentially_avoided_pct",
                "retrieved_context_triple_proxy_savings_pct",
            ]
        ].to_string(index=False)
    )
    print(f"\nDetailed decisions: {DECISIONS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(
        f"Capability map checked: {capability_summary.get('dataset', 'unknown')}; "
        f"retriever budget: {MAX_HOPS} hops / {MAX_EDGES} edges."
    )


if __name__ == "__main__":
    _evaluate()
