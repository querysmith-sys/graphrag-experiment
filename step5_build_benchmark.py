import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
SAMPLE_PER_HOP = 50
RANDOM_SEED = 42

UNANSWERABLE_QUERIES = [
    ("What was the box office revenue of Inception?", "Inception", "unans_schema"),
    ("What is the Rotten Tomatoes score for The Matrix?", "The Matrix", "unans_schema"),
    ("Where can I stream Interstellar right now?", "Interstellar", "unans_schema"),
    ("What was the production budget of Avatar?", "Avatar", "unans_schema"),
    ("How many Oscars did Titanic win?", "Titanic", "unans_schema"),
    ("What is the plot ending of Fight Club?", "Fight Club", "unans_schema"),
    ("What is the IMDb rating of The Dark Knight?", "The Dark Knight", "unans_schema"),
    ("Who composed the soundtrack for Gladiator?", "Gladiator", "unans_schema"),
    ("How long is the runtime of Pulp Fiction?", "Pulp Fiction", "unans_schema"),
    ("What was the opening weekend gross of Jurassic Park?", "Jurassic Park", "unans_schema"),
    ("Who directed Oppenheimer?", "Oppenheimer", "unans_temporal"),
    ("Who starred in Dune: Part Two?", "Dune: Part Two", "unans_temporal"),
    ("What genre is Barbie from 2023?", "Barbie", "unans_temporal"),
    (
        "Who wrote Everything Everywhere All at Once?",
        "Everything Everywhere All at Once",
        "unans_temporal",
    ),
    ("When was Avengers: Endgame released?", "Avengers: Endgame", "unans_temporal"),
    ("Who directed Parasite?", "Parasite", "unans_temporal"),
    ("Who acted in Joker from 2019?", "Joker", "unans_temporal"),
    ("What language is Squid Game in?", "Squid Game", "unans_temporal"),
    ("Who directed Spider-Man: No Way Home?", "Spider-Man: No Way Home", "unans_temporal"),
    ("Who starred in Top Gun: Maverick?", "Top Gun: Maverick", "unans_temporal"),
    ("Who developed the game The Witcher 3?", "The Witcher 3", "unans_domain"),
    ("Which country won the 2014 FIFA World Cup?", "FIFA World Cup", "unans_domain"),
    ("What is the capital city of Japan?", "Japan", "unans_domain"),
    ("Who wrote the novel 1984?", "1984", "unans_domain"),
    ("What is the boiling point of water?", "water", "unans_domain"),
    ("Who founded Microsoft?", "Microsoft", "unans_domain"),
    ("What is the tallest mountain on Earth?", "Mount Everest", "unans_domain"),
    ("Who painted the Mona Lisa?", "Mona Lisa", "unans_domain"),
    ("What is the chemical symbol for gold?", "gold", "unans_domain"),
    ("When did the Apollo 11 moon landing happen?", "Apollo 11", "unans_domain"),
]

DIRECT_RELATION_QUERIES = {
    "directed_by": "Who directed the film {seed}?",
    "written_by": "Who wrote the film {seed}?",
    "starred_actors": "Who starred in the film {seed}?",
    "release_year": "What year was the film {seed} released?",
    "has_genre": "What genre is the film {seed}?",
    "in_language": "What language is the film {seed} in?",
    "has_tags": "What terms describe the film {seed}?",
    "has_imdb_rating": "What IMDb rating is recorded for the film {seed}?",
    "has_imdb_votes": "How many IMDb votes does the film {seed} have?",
}


def _read_positive_rows(hop):
    path = PROJECT_DIR / "data" / f"qa_test_{hop}hop.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing held-out split: {path}")

    grouped = {}
    with path.open(encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            parts = raw_line.rstrip("\n").split("\t")
            if len(parts) != 2:
                raise ValueError(f"{path}:{line_number}: expected one tab separator")

            question, answer_text = parts
            match = re.search(r"\[([^\]]+)\]", question)
            if not match:
                raise ValueError(f"{path}:{line_number}: missing bracketed seed entity")

            seed = match.group(1).strip()
            query = (question[:match.start()] + seed + question[match.end():]).strip()
            key = (query.casefold(), seed.casefold())
            answers = [answer.strip() for answer in answer_text.split("|") if answer.strip()]
            if not answers:
                raise ValueError(f"{path}:{line_number}: missing ground-truth answers")

            if key not in grouped:
                grouped[key] = {
                    "query": query,
                    "seed_entity": seed,
                    "ground_truth": [],
                    "hop": hop,
                    "is_answerable": 1,
                    "category": f"answerable_{hop}hop",
                    "source_split": path.name,
                }
            for answer in answers:
                if answer not in grouped[key]["ground_truth"]:
                    grouped[key]["ground_truth"].append(answer)

    rows = list(grouped.values())
    if not rows:
        raise ValueError(f"No valid queries found in {path}")
    for row in rows:
        row["ground_truth"] = "|".join(row["ground_truth"])
    return rows


def _make_missing_relation_negatives(graph, count, used_queries, rng):
    adjacency = defaultdict(set)
    supported_relations = set()
    movie_seeds = set()

    for source, target, edge_data in graph.edges(data=True):
        relation = edge_data["relation"]
        base_relation = relation.removeprefix("rev_")
        supported_relations.add(base_relation)
        adjacency[base_relation].add(source)
        if relation == "release_year":
            movie_seeds.add(source)

    relations = [
        relation
        for relation in DIRECT_RELATION_QUERIES
        if relation in supported_relations
    ]
    seeds = sorted(movie_seeds)
    rng.shuffle(seeds)
    rows = []

    for seed in seeds:
        for offset in range(len(relations)):
            relation = relations[(offset + len(rows)) % len(relations)]
            if seed in adjacency[relation]:
                continue
            query = DIRECT_RELATION_QUERIES[relation].format(seed=seed)
            key = query.casefold()
            if key in used_queries:
                continue

            used_queries.add(key)
            rows.append({
                "query": query,
                "seed_entity": seed,
                "ground_truth": "UNANSWERABLE",
                "hop": 0,
                "is_answerable": 0,
                "category": "unans_supported_relation_missing",
                "source_split": "generated_from_kg",
            })
            break
        if len(rows) == count:
            return rows

    raise RuntimeError(
        f"Could generate only {len(rows)} supported-relation negatives; needed {count}."
    )


def build_benchmark():
    import pickle

    graph_path = RESULTS_DIR / "graph.gpickle"
    with graph_path.open("rb") as file:
        graph = pickle.load(file)

    rng = random.Random(RANDOM_SEED)
    positive_rows = []
    used_queries = set()

    for hop in (1, 2, 3):
        candidates = _read_positive_rows(hop)
        rng.shuffle(candidates)
        selected = []
        for row in candidates:
            key = row["query"].casefold()
            if key in used_queries:
                continue
            selected.append(row)
            used_queries.add(key)
            if len(selected) == SAMPLE_PER_HOP:
                break
        if len(selected) != SAMPLE_PER_HOP:
            raise RuntimeError(
                f"Only selected {len(selected)} unique {hop}-hop queries; "
                f"needed {SAMPLE_PER_HOP}."
            )
        positive_rows.extend(selected)

    negatives = []
    for query, seed, category in UNANSWERABLE_QUERIES:
        key = query.casefold()
        if key in used_queries:
            raise ValueError(f"Duplicate benchmark query: {query}")
        used_queries.add(key)
        negatives.append({
            "query": query,
            "seed_entity": seed,
            "ground_truth": "UNANSWERABLE",
            "hop": 0,
            "is_answerable": 0,
            "category": category,
            "source_split": "curated_negative",
        })

    generated_count = 3 * SAMPLE_PER_HOP - len(UNANSWERABLE_QUERIES)
    if generated_count < 0 or generated_count % 2:
        raise ValueError("Negative count must leave equal schema/path hard-negative groups.")

    hard_group_size = generated_count // 2
    movie_seeds = sorted({
        source
        for source, _, edge_data in graph.edges(data=True)
        if edge_data["relation"] == "release_year"
    })
    rng.shuffle(movie_seeds)

    for seed in movie_seeds:
        query = f"What was the box office revenue of the film {seed}?"
        key = query.casefold()
        if key in used_queries:
            continue
        used_queries.add(key)
        negatives.append({
            "query": query,
            "seed_entity": seed,
            "ground_truth": "UNANSWERABLE",
            "hop": 0,
            "is_answerable": 0,
            "category": "unans_schema_hard",
            "source_split": "generated_from_kg",
        })
        if sum(row["category"] == "unans_schema_hard" for row in negatives) == hard_group_size:
            break

    if sum(row["category"] == "unans_schema_hard" for row in negatives) != hard_group_size:
        raise RuntimeError("Could not generate the requested unsupported-schema negatives.")

    negatives.extend(
        _make_missing_relation_negatives(
            graph, hard_group_size, used_queries, rng
        )
    )

    rows = positive_rows + negatives
    rng.shuffle(rows)
    dataframe = pd.DataFrame(rows)
    if dataframe["query"].str.casefold().duplicated().any():
        raise ValueError("Benchmark queries must be unique.")
    if int(dataframe["is_answerable"].sum()) != 3 * SAMPLE_PER_HOP:
        raise ValueError("Unexpected answerable-query count.")
    if len(dataframe) != 6 * SAMPLE_PER_HOP:
        raise ValueError("Benchmark must have balanced answerable/unanswerable classes.")

    output_path = RESULTS_DIR / "experiment_queries.csv"
    dataframe.to_csv(output_path, index=False)
    print(f"Saved {len(dataframe)} queries to {output_path}")
    print(dataframe.groupby(["category", "is_answerable"]).size().to_string())


if __name__ == "__main__":
    build_benchmark()
