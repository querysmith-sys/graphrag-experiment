import random
import pandas as pd


def sample_metaqa(filepath, hop, n=10):
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()
    chosen = random.sample(lines, min(n, len(lines)))
    rows = []
    for line in chosen:
        q_part, a_part = line.strip().split("\t")
        start = q_part.find("[") + 1
        end = q_part.find("]")
        seed = q_part[start:end] if start > 0 and end > start else ""
        clean_q = q_part.replace("[", "").replace("]", "")
        rows.append({
            "query": clean_q,
            "seed_entity": seed,
            "ground_truth": a_part,
            "hop": hop,
            "is_answerable": 1,
            "category": f"answerable_{hop}hop",
        })
    return rows


def create_benchmark():
    random.seed(42)
    rows = []
    rows.extend(sample_metaqa("data/qa_train_1hop.txt", 1, 10))
    rows.extend(sample_metaqa("data/qa_train_2hop.txt", 2, 10))
    rows.extend(sample_metaqa("data/qa_train_3hop.txt", 3, 10))

    unanswerable_list = [
        # Type 1: Valid movie in graph, but missing schema attribute (10 queries)
        ("What was the box office revenue of Inception?", "Inception"),
        ("What is the Rotten Tomatoes score for The Matrix?", "The Matrix"),
        ("Where can I stream Interstellar right now?", "Interstellar"),
        ("What was the production budget of Avatar?", "Avatar"),
        ("How many Oscars did Titanic win?", "Titanic"),
        ("What is the plot ending of Fight Club?", "Fight Club"),
        ("What is the IMDb rating of The Dark Knight?", "The Dark Knight"),
        ("Who composed the soundtrack for Gladiator?", "Gladiator"),
        ("How long is the runtime of Pulp Fiction?", "Pulp Fiction"),
        ("What was the opening weekend gross of Jurassic Park?", "Jurassic Park"),
        # Type 2: Temporal boundary - Movies after 2016 (10 queries)
        ("Who directed Oppenheimer?", "Oppenheimer"),
        ("Who starred in Dune: Part Two?", "Dune: Part Two"),
        ("What genre is Barbie from 2023?", "Barbie"),
        (
            "Who wrote Everything Everywhere All at Once?",
            "Everything Everywhere All at Once",
        ),
        ("When was Avengers: Endgame released?", "Avengers: Endgame"),
        ("Who directed Parasite?", "Parasite"),
        ("Who acted in Joker from 2019?", "Joker"),
        ("What language is Squid Game in?", "Squid Game"),
        ("Who directed Spider-Man: No Way Home?", "Spider-Man: No Way Home"),
        ("Who starred in Top Gun: Maverick?", "Top Gun: Maverick"),
        # Type 3: Wrong domain - Not movies at all (10 queries)
        ("Who developed the game The Witcher 3?", "The Witcher 3"),
        ("Which country won the 2014 FIFA World Cup?", "FIFA World Cup"),
        ("What is the capital city of Japan?", "Japan"),
        ("Who wrote the novel 1984?", "1984"),
        ("What is the boiling point of water?", "water"),
        ("Who founded Microsoft?", "Microsoft"),
        ("What is the tallest mountain on Earth?", "Mount Everest"),
        ("Who painted the Mona Lisa?", "Mona Lisa"),
        ("What is the chemical symbol for gold?", "gold"),
        ("When did the Apollo 11 moon landing happen?", "Apollo 11"),
    ]

    for idx, (q, seed) in enumerate(unanswerable_list):
        cat = (
            "unans_schema"
            if idx < 10
            else ("unans_temporal" if idx < 20 else "unans_domain")
        )
        rows.append({
            "query": q,
            "seed_entity": seed,
            "ground_truth": "UNANSWERABLE",
            "hop": 0,
            "is_answerable": 0,
            "category": cat,
        })

    df = pd.DataFrame(rows)
    df.to_csv("results/test_queries.csv", index=False)
    print("Saved 60 benchmark queries to results/test_queries.csv")


if __name__ == "__main__":
    create_benchmark()
