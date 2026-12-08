# GraphRAG Pre-Routing Feasibility Experiment

## Problem Statement and Research Question

GraphRAG systems may spend substantial LLM tokens and latency processing queries
that the knowledge graph cannot answer. This project investigates whether a
lightweight check can decide, before answer generation, whether a query should
be routed to a movie knowledge-graph QA pipeline.

The research question is:

> Can a pre-routing gate reduce unnecessary GraphRAG answer-generation work
> while retaining queries that the configured retriever can answer?

The experiment compares a relation-path gate against a retrieval-budget-matched
local preflight. It is an initial feasibility study, not a production evaluation.

## Dataset and Knowledge Graph

The experiment uses the MetaQA movie-question benchmark and its movie knowledge
graph. The provided held-out files are:

- `data/qa_test_1hop.txt`
- `data/qa_test_2hop.txt`
- `data/qa_test_3hop.txt`

The graph built from `data/kb.txt` is a directed multigraph with reverse edges
added for traversal. The generated `results/summary_map.json` records 43,234
entities, 269,482 directed edges, and nine supported relation types.

The fixed experiment benchmark, `results/experiment_queries.csv`, contains 300
unique queries:

- 50 positive held-out queries from each of the 1-hop, 2-hop, and 3-hop splits
  (150 total).
- 150 labeled-unanswerable queries: 30 curated domain/schema/temporal negatives,
  60 generated unsupported-schema negatives, and 60 generated
  supported-relation-but-missing negatives.

The positive examples are sampled with seed 42. The negative set is partly
constructed from templates; it should not be treated as representative of all
real user queries.

## Approaches

### Idea 1: Full-KG Relation-Path Gate

`step4_method1_profiling.py` uses keyword patterns to infer required KG
relations from the question, then checks whether those relations can form a
path from the seed entity in the full graph. It can allow a path of up to three
relations. This check is not constrained by the answer retriever's edge limit.

### Retrieval-Budget-Matched Local Preflight

`step6_local_preflight_eval.py` runs a breadth-first graph traversal using the
same limits as the current baseline retriever: at most two hops and 50 BFS
edges. It checks for a relation path in that retrieved context. It is
deterministic and makes no LLM calls.

The preflight is still a heuristic: it uses the same relation-word patterns as
Idea 1 and checks for a path, not whether the generated answer will be correct.
It is a local feasibility baseline, not a complete or semantically robust
answerability detector.

## Evaluation Method and Metrics

The benchmark has two useful answerability labels:

1. **Dataset label:** whether the MetaQA row is labeled answerable.
2. **Retriever-evidence label:** positive only when every listed gold answer
   entity appears in the current 2-hop/50-edge retrieved context; all
   dataset-negative queries remain negative.

The second label is an operational proxy for this retriever configuration, not
proof that GraphRAG will answer correctly. In particular, requiring every gold
answer to be present is strict for questions with large answer sets.

Reported metrics:

- **Accuracy:** fraction of gate decisions matching the selected label.
- **Answerable recall:** fraction of labeled-answerable queries allowed.
- **Unanswerable specificity:** fraction of labeled-unanswerable queries
  blocked.
- **Potential answer calls avoided:** blocked queries divided by all queries.
- **Retrieved-context triple proxy savings:** triples in contexts for blocked
  queries divided by triples in all query contexts.

No LLM was called in this evaluation. Call avoidance and triple-context
reduction are proxies, **not measured token savings, API cost savings, latency
improvements, or end-to-end QA quality**.

## Results

### Gold-Answer Coverage Under the Current Retriever

The current retriever is limited to two hops and 50 BFS edges. The number of
positive queries for which **all** listed gold answers appeared in its retrieved
context was:

| Hop category | Answers present in context |
|---|---:|
| 1-hop | 50/50 (100%) |
| 2-hop | 40/50 (80%) |
| 3-hop | 6/50 (12%) |

This is an important limitation: the benchmark contains 3-hop positives, but
the current retrieval configuration provides complete gold-answer coverage for
only 6 of them.

### Gate Comparison

| Gate | Accuracy vs. dataset labels | Recall vs. dataset labels | Specificity vs. dataset labels | Accuracy vs. retriever-evidence labels | Recall vs. retriever-evidence labels | Queries blocked | Potential answer calls avoided | Triple-context proxy savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Idea 1: full-KG relation path | 98.00% | 96.00% | 100.00% | 80.67% | 94.79% | 156/300 | 52.00% | 54.31% |
| Budget-matched local preflight | 81.00% | 62.00% | 100.00% | 94.33% | 89.58% | 207/300 | 69.00% | 74.23% |

On the dataset labels, Idea 1 allowed 144/150 positive queries and blocked all
150 negatives. The bounded preflight allowed 93/150 positives and blocked all
150 negatives.

Against the retriever-evidence proxy, Idea 1 allowed 91/96 queries with all
answers present, but also allowed 53 queries without complete answer coverage.
The bounded preflight allowed 86/96 with complete coverage and allowed 7
without complete coverage.

### Discussion

Idea 1's high dataset-label accuracy does not mean the existing GraphRAG
retriever can answer those queries: it reasons over paths in the full graph,
while the answer retriever only supplies up to 50 edges within two hops. The
3-hop coverage gap is especially large.

The bounded preflight blocked more queries and had stronger agreement with the
retriever-evidence proxy on this benchmark, but it also rejected 10 queries
whose complete gold answers were present in the retrieved context. It therefore
trades answerable-query recall for more aggressive filtering.

These results support further testing of retrieval-aware pre-routing, but do
not establish that either gate improves final answer quality or actual token
usage. The benchmark's constructed negative templates may also favor the
heuristics being evaluated.

## Reproducing the Offline Experiment

Run commands from this directory (`graphrag_exp/`). The graph and QA files are
expected at the paths listed above.

Install the Python dependencies used by the scripts:

```bash
python -m pip install pandas networkx groq python-dotenv
```

Build the graph only if `results/graph.gpickle` is absent or `data/kb.txt` has
changed:

```bash
python step1_setup.py
```

Build the fixed benchmark and run the local comparison:

```bash
python step5_build_benchmark.py
python step6_local_preflight_eval.py
```

The evaluator does not call an LLM and does not require API credentials.
`step2_queries.py`, `step3_baseline.py`, and `step4_method1_profiling.py` are
earlier pipeline stages for the original 60-query benchmark; their outputs are
not the source of the 300-query offline comparison above.

## Output Files

- `results/experiment_queries.csv` — fixed 300-query benchmark and labels.
- `results/local_preflight_decisions.csv` — per-query predictions, retrieval
  coverage, and gate timing.
- `results/local_preflight_comparison.csv` — aggregate comparison metrics.
- `results/graph.gpickle` — generated graph used by the experiment.
- `results/summary_map.json` — graph schema and capability summary.

## Limitations

- The experiment uses one movie KG and a 300-query sample; results may not
  generalize to other graphs, domains, or query distributions.
- Half of the benchmark is negative, and many negatives are generated from
  fixed templates.
- Relation extraction is based on regular expressions and may fail on
  paraphrases, ambiguous wording, negation, or unseen relation descriptions.
- The retriever-evidence label checks for all gold answer entities in the
  retrieved nodes. It does not evaluate answer generation or verify that the
  right relation connects each answer to the query.
- The reported savings are proxies. Actual token consumption, end-to-end
  latency, and final answer accuracy were not measured in this offline run.
- The current 2-hop/50-edge retriever is mismatched with the 3-hop benchmark.

## Future Work

1. Evaluate on a larger, independently reviewed set of naturally phrased
   answerable and unanswerable queries.
2. Align benchmark labels with the exact retrieval configuration and test
   changes to hop/edge limits separately.
3. Measure answer correctness and real prompt-token usage on a small,
   controlled LLM sample, including the cost of the gate itself if an LLM gate
   is evaluated.
4. Add paraphrased questions and report results separately by hop, query type,
   and negative category.
5. Tune any thresholds or patterns on a development split and reserve a
   separate test split for final reporting.

## References

- Zhang, Y., Dai, H., Kozareva, Z., Smola, A. J., & Song, L. (2018).
  “Variational Reasoning for Question Answering with Knowledge Graph.”
  *AAAI 2018*. [arXiv:1709.04071](https://arxiv.org/abs/1709.04071).
  Background on KG question answering and multi-hop reasoning.
- MetaQA dataset repository and documentation:
  [github.com/yuyuz/MetaQA](https://github.com/yuyuz/MetaQA). Dataset splits
  and knowledge-base provenance.
- Lewis, P. et al. (2020). “Retrieval-Augmented Generation for
  Knowledge-Intensive NLP Tasks.” [arXiv:2005.11401](https://arxiv.org/abs/2005.11401).
  General RAG background: combining retrieval from an external knowledge
  source with language-model generation.
- Edge, D. et al. (2024). “From Local to Global: A Graph RAG Approach to
  Query-Focused Summarization.” [arXiv:2404.16130](https://arxiv.org/abs/2404.16130).
  A graph-based RAG architecture; useful context, though its graph-building
  and summarization approach differs from this experiment.
- He, X. et al. (2024). “G-Retriever: Retrieval-Augmented Generation for
  Textual Graph Understanding and Question Answering.”
  [arXiv:2402.07630](https://arxiv.org/abs/2402.07630). Related work on
  retrieving relevant subgraphs for graph question answering.
- Geifman, Y. & El-Yaniv, R. (2019). “SelectiveNet: A Deep Neural Network with
  an Integrated Reject Option.” [arXiv:1901.09192](https://arxiv.org/abs/1901.09192).
  Background on abstention/reject decisions and the trade-off between coverage
  and prediction risk; related conceptually to routing versus blocking.

