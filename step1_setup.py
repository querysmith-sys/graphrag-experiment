import json
import os
import pickle
import networkx as nx

os.makedirs("results", exist_ok=True)


def build_graph(kb_path="data/kb.txt"):
    G = nx.MultiDiGraph()
    relations = set()
    years = []

    with open(kb_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) == 3:
                subj, rel, obj = parts
                G.add_edge(subj, obj, relation=rel)
                # Add reverse edge for undirected multi-hop traversal
                G.add_edge(obj, subj, relation=f"rev_{rel}")
                relations.add(rel)
                if rel == "release_year" and obj.isdigit():
                    years.append(int(obj))

    # Static offline summary map generated once from the dataset
    summary_map = {
        "dataset": "MetaQA Movie Knowledge Graph",
        "total_entities": G.number_of_nodes(),
        "total_directed_edges": G.number_of_edges(),
        "supported_relations": sorted(list(relations)),
        "release_year_range": f"{min(years)} to {max(years)}" if years else "Unknown",
        "explicit_limitations": [
            "No box office gross, budget, or financial data",
            "No Rotten Tomatoes, IMDb, or numerical review scores",
            "No streaming platform availability (Netflix, Hulu, Prime)",
            "No plot summaries or character descriptions",
            "No movies released after 2016",
        ],
    }

    with open("results/graph.gpickle", "wb") as f:
        pickle.dump(G, f)
    with open("results/summary_map.json", "w", encoding="utf-8") as f:
        json.dump(summary_map, f, indent=2)

    print(
        f"Graph ready: {G.number_of_nodes()} nodes,"
        f" {G.number_of_edges()} edges."
    )
    print("Relations:", sorted(list(relations)))


if __name__ == "__main__":
    build_graph()
