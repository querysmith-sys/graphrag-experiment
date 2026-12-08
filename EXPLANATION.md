# Team Explanation: GraphRAG Pre-Routing Experiment

This document is a plain-language walkthrough of the project: the problem we
are studying, what we have implemented, what the results say, and the next
prototype we propose to build. It is intended as a handoff for teammates and
as preparation for the research presentation.

## 1. The Idea in One Minute

GraphRAG answers questions by retrieving facts from a knowledge graph and
often sending those facts to a language model (LLM) to produce an answer. That
answer-generation call costs time and tokens. It may be wasteful when the
graph does not contain the requested information.

Our idea is to add a small **pre-routing check** before answer generation:

1. Receive a question and its seed entity (the entity the question starts
   from, such as a movie or actor).
2. Check whether the graph context available to our retriever contains a
   plausible path for the requested relation or relations.
3. If there is evidence the query is supported, send it to GraphRAG.
4. If there is clear evidence it is unsupported, skip answer generation and
   report why.

The goal is not to replace GraphRAG or answer the question in the gate. The
goal is to avoid unnecessary answer-generation work **without blocking
questions that GraphRAG could answer**.

## 2. Why Pre-Routing Might Help

Imagine the graph has facts such as:

```text
Inception | directed_by | Christopher Nolan
Inception | release_year | 2010
```

The graph can answer “Who directed Inception?” and “When was Inception
released?” But it does not contain the box-office revenue for Inception. If
every question is sent to answer generation, the model still receives a
request and graph context for questions the graph cannot satisfy.

A pre-routing gate could detect that a request asks for a relation or
attribute the graph cannot provide and skip that answer-generation call.
However, a gate that blocks too aggressively can also reject valid questions.
That is why **false negatives**—answerable queries blocked by the gate—are
especially important to measure.

## 3. What the Current System Does

### Knowledge graph

The graph is built from `data/kb.txt`, whose rows are subject–relation–object
triples. For traversal in both directions, `step1_setup.py` adds reverse
edges. The generated `results/summary_map.json` reports 43,234 entities,
269,482 directed edges, and nine supported relation types.

### Existing answer retriever

`step3_baseline.py` starts from the seed entity and uses breadth-first search
(BFS) to gather at most **two hops and 50 BFS edges**. It formats the
retrieved triples with the question and sends that prompt to an LLM. This is
the current GraphRAG answer-generation path in this experiment.

The retrieval budget matters: a fact can exist somewhere in the full graph
but still not be included in the limited context sent to the model.

### Terminology note

“GraphRAG” is used broadly for graph-based retrieval-augmented QA. Microsoft’s
GraphRAG paper describes a particular approach that builds a graph and
community summaries from unstructured text for query-focused summarization.
This project instead starts from an existing structured movie KG and retrieves
bounded BFS neighborhoods. The paper is useful background, but this project
does not implement that specific GraphRAG architecture.

### Gate idea 1: relation-path check over the full graph

`step4_method1_profiling.py` uses keyword patterns to infer which relation
types a question asks for. For example, words such as “directed” indicate a
`directed_by` relation. It then checks whether those relations can form a
path from the seed entity in the full graph.

This was a useful first prototype, but it looks across the full graph and can
accept paths that the two-hop/50-edge answer retriever will not actually
retrieve.

### Gate idea 2: LLM as gatekeeper

We considered asking an LLM to decide whether the graph can answer each
question, using a graph summary and query information. We did not include
this in the final local experiment: it adds a model call, tokens, latency, and
retry behavior before the answer-generation call. A graph-wide summary alone
also cannot prove that a particular query's evidence is present in the
retrieved context.

### The alternative evaluated: bounded local preflight

`step6_local_preflight_eval.py` runs the same two-hop/50-edge BFS budget as
the answer retriever, then checks whether the inferred relation path appears
in that retrieved context. It is deterministic and requires no LLM call.

This is the most practical direction to build on for the next prototype. It
is still heuristic: it uses the same relation-keyword patterns as Idea 1 and
checks for a path, not whether the generated answer will be correct.

## 4. Benchmark: What Was Tested

The fixed benchmark is `results/experiment_queries.csv`. It has **300 unique
queries**, split evenly:

- **150 answerable examples:** 50 sampled from each MetaQA 1-hop, 2-hop, and
  3-hop test split.
- **150 unanswerable examples:** 30 curated domain/schema/temporal negatives,
  60 generated unsupported-schema negatives, and 60 generated
  supported-relation-but-missing negatives.

Positive samples are reproducibly selected with random seed 42 by
`step5_build_benchmark.py`. Some negatives are generated from templates, so
the benchmark is useful for an initial comparison but does not represent every
kind of real user query.

### Two meanings of “answerable”

We compare gate decisions against two labels:

1. **Dataset label:** the query is marked answerable in its MetaQA test file.
2. **Retriever-evidence proxy:** for a positive query, every listed gold
   answer entity appears among the nodes in the current two-hop/50-edge
   retrieved context. Dataset-negative queries remain negative.

The second label is closer to our current retriever setup, but it is still
only a proxy. The code checks whether answer **entities** occur in the
retrieved context; that does not prove that the correct supporting relation
was retrieved or that an LLM would produce the right answer. Requiring every
gold answer can also be strict for questions with long answer lists.

## 5. What the Offline Experiment Found

### Retriever coverage by hop count

The current two-hop/50-edge retriever contained all listed gold answer
entities for:

| Test query type | Complete gold-answer coverage |
|---|---:|
| 1-hop | 50/50 (100%) |
| 2-hop | 40/50 (80%) |
| 3-hop | 6/50 (12%) |

This is a central finding: the test set includes 3-hop questions, but the
current answer retriever is configured for only two hops. The benchmark's
label “answerable in the dataset” is therefore not the same as “answerable
from the context this system currently retrieves.”

### Gate results

| Gate | Accuracy vs. dataset labels | Recall vs. dataset labels | Accuracy vs. retriever-evidence proxy | Recall vs. retriever-evidence proxy | Queries blocked | Potential answer calls avoided | Retrieved-context triple proxy savings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Idea 1: full-KG relation path | 98.00% | 96.00% | 80.67% | 94.79% | 156/300 | 52.00% | 54.31% |
| Bounded local preflight | 81.00% | 62.00% | 94.33% | 89.58% | 207/300 | 69.00% | 74.23% |

On the dataset labels:

- Idea 1 allowed 144/150 positives and blocked all 150 negatives.
- The bounded preflight allowed 93/150 positives and blocked all 150
  negatives.

Against the retriever-evidence proxy:

- Idea 1 allowed 91/96 queries whose complete gold-answer lists were present,
  and also allowed 53 queries without complete gold-answer coverage.
- The bounded preflight allowed 86/96 with complete coverage and allowed 7
  without complete coverage.

The two gates make different trade-offs. Idea 1 retains more of the proxy
answerable queries, while the bounded preflight blocks more queries overall
and agrees more often with the proxy. The bounded gate also blocks 10 queries
whose complete gold answers were present.

### How to interpret the savings numbers

The evaluation did **not** call an LLM. “Potential answer calls avoided”
means the number of queries blocked by the gate, assuming one answer call
would otherwise be made for each query. “Retrieved-context triple proxy
savings” counts triples in the contexts of blocked queries.

Neither number is a measured reduction in model tokens, API cost, or
end-to-end latency. The experiment also did not score generated answers.

## 6. What We Can and Cannot Conclude

### Supported conclusion

On this particular 300-query benchmark, a local preflight can block a
substantial share of queries before answer generation. The stricter,
retrieval-budget-matched version blocked 69% of the benchmark queries and
had 89.58% recall against the retriever-evidence proxy.

### Not supported yet

The experiment does not prove that:

- Either gate works reliably on arbitrary questions or other knowledge
  graphs.
- 69% fewer tokens or 69% lower latency will occur in production.
- Queries allowed by the gate will be answered correctly.
- Queries blocked by the gate are truly impossible for every possible
  GraphRAG configuration.

The negative examples are partly templated, and the operational label checks
for answer-node presence rather than full question-specific answer evidence.
These limitations should be stated in the presentation rather than hidden.

## 7. What We Propose to Build Next

Build a small **GraphRAG Preflight Router** on top of the bounded local
preflight. Keep the scope small enough to finish and demonstrate:

```text
Question + seed entity
        |
        v
Retrieve context with the configured BFS budget (2 hops, 50 edges)
        |
        v
Check seed, requested relation pattern, and path in that context
        |
        +-- evidence found ------> ROUTE to GraphRAG answer generation
        |
        +-- clearly unsupported -> BLOCK answer generation and explain why
        |
        +-- unclear ------------> ROUTE (fail open rather than risk a false block)
```

The prototype should return a small structured result, for example:

```json
{
  "decision": "route",
  "reason": "matching_relation_path_found",
  "required_relations": ["directed_by"],
  "retrieved_triples": ["..."]
}
```

The exact output names can follow the existing code style. The important
features are:

1. **Reuse the retriever's configured budget.** The gate should not claim a
   query is routable merely because a path exists elsewhere in the full
   graph.
2. **Return a reason and evidence.** A teammate or user should be able to
   understand why the query was routed or blocked.
3. **Fail open on ambiguity.** If the question's relation cannot be
   confidently identified, route it to GraphRAG instead of blocking it.
   This favors recall and avoids silently losing answerable questions.
4. **Log each decision.** Record the query, decision, reason, retrieved
   context size, gate time, and whether answer generation was skipped.
5. **Keep the model optional.** The preflight itself should require no LLM
   call. The downstream GraphRAG call happens only for routed queries.

The offline evaluator already measures the gate on the fixed benchmark. The
next build is a usable demonstration of the preflight decision in the query
flow, followed by a small manual review of false blocks and false allows.
Do not make a token-savings claim until model usage is measured with a
tokenizer or a carefully limited end-to-end run.

## 8. Suggested Plan Need to Work Through

1. **Freeze the scope and claim.** Focus on the current two-hop/50-edge
   retriever. Report 3-hop queries as a separate stress-test category.
2. **Build the small router demo.** Add a route/block/reason output around the
   bounded local gate; keep uncertain cases routed.
3. **Review errors.** Inspect the 10 proxy-answerable queries blocked by the
   bounded preflight and representative false allows. Confirm whether the
   proxy labels reflect actual supporting relation evidence.
4. **Run a limited pilot if time and API quota permit.** Use a small,
   hand-checked set, not all 300 queries. Measure actual model-reported tokens
   and answer correctness only for that pilot, and clearly label it as small.
5. **Prepare the presentation.** Show the motivation, a gate-flow diagram,
   the comparison table, the 3-hop mismatch, the demo, and limitations.

Before any pilot, agree on a success rule. For example, decide the minimum
acceptable recall of supported queries and the minimum worthwhile reduction
in answer calls. Report the measured trade-off even if neither gate meets the
target.

## 9. Understanding the Story In this Order

When Understanding the project this order usually works:

1. **Problem:** Answer-generation calls may be wasted on questions the KG
   cannot answer.
2. **Proposal:** Check the evidence available to the actual retriever before
   invoking answer generation.
3. **Prototype comparison:** Explain the full-graph relation-path gate and
   the retrieval-budget-matched local preflight.
4. **Important system constraint:** The answer retriever is 2-hop/50-edge,
   while the benchmark includes 3-hop queries.
5. **Finding:** The bounded preflight offers more potential call avoidance,
   but misses some queries with complete gold-answer coverage.
6. **Next artifact:** Demonstrate a local preflight router that provides a
   reason, evidence, and a safe route-on-uncertainty behavior.
7. **Caveat:** These are offline feasibility results and savings proxies, not
   measured end-to-end token savings or final answer accuracy.

## 10. Files to Know

- `step1_setup.py` — builds the graph and graph capability summary.
- `step2_queries.py` — creates the earlier 60-query training-sample benchmark.
- `step3_baseline.py` — retrieves up to two hops/50 BFS edges and calls the
  answer LLM.
- `step4_method1_profiling.py` — implements the full-graph relation-path gate.
- `step5_build_benchmark.py` — creates the fixed 300-query benchmark.
- `step6_local_preflight_eval.py` — runs the local offline comparison.
- `results/experiment_queries.csv` — queries and labels used in the
  comparison.
- `results/local_preflight_decisions.csv` — per-query predictions and
  retrieval evidence coverage.
- `results/local_preflight_comparison.csv` — aggregate metrics.
- `results/graph.gpickle` and `results/summary_map.json` — generated graph
  and capability summary.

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
