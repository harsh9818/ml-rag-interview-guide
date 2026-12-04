# ML, LLM and Production RAG: Interview Prep Guide

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)
![Topics](https://img.shields.io/badge/Topics-ML%20%7C%20LLM%20%7C%20RAG-blue)

A compact guide to the core concepts behind machine learning, LLMs and production retrieval-augmented generation (RAG). It explains how each idea works, when to use it and where it fails.

**Audience:** students, fresh graduates, ML/AI interview candidates, beginners moving into ML/LLMs/RAG, and developers revising.

> **How to use this guide:** read Part 1 then Part 2 in order, or jump via the Table of Contents. At the end of each section, say the *Interview takeaway* out loud without looking, open the 🧠 **Quick check** questions, then tick the [Revision Checklist](#revision-checklist). Unfamiliar short form? See the [Glossary](#glossary-of-abbreviations).

## Table of Contents

**[Part 1: ML and LLM Fundamentals](#part-1-ml-and-llm-fundamentals)**
- [1.1 Training Basics](#11-training-basics)
- [1.2 Generalisation: Under/Overfitting, Regularisation, Validation](#12-generalisation-underoverfitting-regularisation-validation)
- [1.3 Data Leakage](#13-data-leakage)
- [1.4 Classification Metrics](#14-classification-metrics)
- [1.5 Structured vs Unstructured Data, Feature Engineering](#15-structured-vs-unstructured-data-feature-engineering)
- [1.6 Transfer Learning and Adaptation](#16-transfer-learning-and-adaptation)
- [1.7 Embeddings and Similarity](#17-embeddings-and-similarity)
- [1.8 Tokens and Context Windows](#18-tokens-and-context-windows)
- [1.9 Generation: Logits to Decoding](#19-generation-logits-to-decoding)
- [1.10 Evaluating Language Models](#110-evaluating-language-models)
- [1.11 Model Compression](#111-model-compression)
- [1.12 Positional Encoding and Long Context](#112-positional-encoding-and-long-context)
- [1.13 Alignment: SFT, RLHF, DPO](#113-alignment-sft-rlhf-dpo)
- [1.14 Prompting vs RAG vs Fine-tuning](#114-prompting-vs-rag-vs-fine-tuning)

**[Part 2: Production RAG](#part-2-production-rag)**
- [2.1 Why RAG](#21-why-rag)
- [2.2 Architecture](#22-architecture)
- [2.3 Ingestion and Complex Documents](#23-ingestion-and-complex-documents)
- [2.4 Chunking](#24-chunking)
- [2.5 Embedding Model Selection](#25-embedding-model-selection)
- [2.6 Retrieval: Dense, BM25, Hybrid, RRF](#26-retrieval-dense-bm25-hybrid-rrf)
- [2.7 Metadata Filtering](#27-metadata-filtering)
- [2.8 Reranking and ColBERT](#28-reranking-and-colbert)
- [2.9 Query Transformation and Routing](#29-query-transformation-and-routing)
- [2.10 Multi-turn Retrieval](#210-multi-turn-retrieval)
- [2.11 Grounded Generation](#211-grounded-generation)
- [2.12 Evaluation](#212-evaluation)
- [2.13 GraphRAG](#213-graphrag)
- [2.14 Long Context vs RAG](#214-long-context-vs-rag)
- [2.15 Operations: Freshness, Caching, Monitoring](#215-operations-freshness-caching-monitoring)

**[Revision Checklist](#revision-checklist)** · **[Glossary of Abbreviations](#glossary-of-abbreviations)** · **[Contributing](#contributing)**

---

# Part 1: ML and LLM Fundamentals

## 1.1 Training Basics

Learning means adjusting a model so its future predictions become more accurate.

| Term | Meaning |
|---|---|
| Loss function | A number measuring how wrong predictions are. MSE/MAE for regression; cross-entropy for classification; next-token cross-entropy for LLMs |
| Gradient | How the loss changes when a parameter changes |
| Learning rate | Step size of each update (too high: diverges; too low: slow) |
| Backpropagation | Computes the gradients |
| Gradient descent | Uses the gradients to update weights: `w ← w − lr · ∇L` |
| Epoch | One full pass over the training set |

**Loop:** forward pass → loss → backprop (gradients) → optimizer step → repeat.

**Interview takeaway:** backprop *computes* gradients; the optimizer *uses* them.

<details>
<summary>🧠 Quick check: what happens if the learning rate is too high?</summary>

Updates overshoot the minimum, so the loss oscillates or diverges. Too low, and training is very slow or stalls.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.2 Generalisation: Under/Overfitting, Regularisation, Validation

| | Underfitting | Overfitting |
|---|---|---|
| Symptom | Train and validation both poor | Train good, validation much worse |
| Causes | Model too simple, too much regularisation, too little training | Little data, excess capacity, too long training, weak regularisation |
| Fixes | More capacity, less regularisation, train longer, better features | More data, simpler model, more regularisation, early stopping |

**Regularisation** deliberately restricts learning so the model captures real patterns instead of memorising.

| Technique | How it works | Note |
|---|---|---|
| L2 (ridge) | Adds `λ·Σw²` to the loss | Shrinks weights towards zero (rarely exactly zero) |
| L1 (lasso) | Adds `λ·Σ\|w\|` | Drives some weights to exactly zero, so it acts as feature selection |
| Dropout | Randomly zeroes neurons during training | Stops neurons from co-depending on each other. At inference **all neurons are used**; activations are scaled (usually by "inverted dropout" during training) so outputs stay consistent |
| Early stopping | Stop when validation performance stops improving | Prevents fitting noise |

Adding more features does not by itself cure overfitting; it can worsen it. More *data* does help.

**K-fold cross-validation:** a single random split may give an unusually easy validation set. With k=5, split the data into 5 folds; each fold is the validation set once while the other 4 train. Average the scores. This gives a more reliable estimate and shows variance across folds. Use stratified folds for imbalanced classes and group/time-aware folds where needed (see 1.3).

**Interview takeaway:** L1 gives sparsity, L2 gives shrinkage; validation must be trustworthy before you trust any metric.

<details>
<summary>🧠 Quick check: is dropout active at inference?</summary>

No. Neurons are randomly dropped only during training. At inference the full network is used, giving deterministic predictions.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.3 Data Leakage

Leakage means information the model would not have at prediction time influences training or validation, giving falsely high scores. It is among the most common production ML failures.

| Type | Description | Prevention |
|---|---|---|
| Preprocessing | Scaling/imputation/feature selection fitted on all data before splitting | Split first; fit transforms on training data only; apply the same parameters to validation. Use pipelines inside CV |
| Temporal | Model sees the future when predicting the future | Split chronologically; build features from past data only |
| Group | Related samples (original and augmented copy, same patient/user) fall in both train and validation | Group-aware splits; augment *after* splitting |
| Target | A feature directly or indirectly reveals the label | Audit features for post-outcome information |

**SMOTE (oversampling) correct procedure:** split first → apply SMOTE **only to the training fold** (inside each CV fold) → train on resampled data → evaluate on the **untouched** validation fold, which keeps the real class distribution. Applying SMOTE before splitting puts synthetic neighbours of validation points into training.

**Interview takeaway:** anything that learns from data (scalers, SMOTE, encoders, selectors) belongs inside the training fold.

<details>
<summary>🧠 Quick check: you scaled the whole dataset, then split it. What went wrong?</summary>

Preprocessing leakage. The scaler's mean and variance included validation data. Split first, fit the scaler on the training set only, then apply it to validation.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.4 Classification Metrics

```
Precision = TP / (TP + FP)      "Of alerts raised, how many were real?"
Recall    = TP / (TP + FN)      "Of real cases, how many did we catch?"
F1        = 2PR / (P + R)       harmonic mean of precision and recall
```

**Worked example:** a fraud model gives TP = 40, FP = 10, FN = 20.
Precision = 40/50 = 0.80. Recall = 40/60 ≈ 0.67. F1 = 2·0.80·0.67 / (0.80+0.67) ≈ 0.73.

- **Threshold trade-off:** lowering the threshold raises recall and false positives (more false alarms); raising it does the reverse.
- **ROC-AUC:** plots TPR vs FPR across thresholds. It measures how well the model *separates* positives from negatives (probability that a random positive is scored above a random negative).
- **PR-AUC:** plots precision vs recall. With rare positives (e.g. fraud), FPR stays small because negatives are huge, so ROC-AUC can look great while precision is poor. PR-AUC reflects the quality of the alerts you actually raise, so it is usually more informative under heavy imbalance.
- Accuracy is misleading on imbalanced data.

**Metrics by application**

| Application | Useful metrics |
|---|---|
| Classification | Precision, recall, F1, accuracy (plus PR-AUC if imbalanced) |
| RAG | Retrieval recall/precision, groundedness, answer correctness |
| Support chatbot | Task completion, answer correctness, human satisfaction |

**Interview takeaway:** choose the metric by the cost of errors; for rare-event detection, prefer PR-AUC and precision/recall at a chosen threshold.

<details>
<summary>🧠 Quick check: why can ROC-AUC look great on a rare-fraud dataset while the model is poor?</summary>

FPR divides false positives by the huge number of negatives, so it stays tiny even with many false alarms. Precision exposes those false alarms, and PR-AUC captures it.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.5 Structured vs Unstructured Data, Feature Engineering

- **Structured/tabular:** classical ML, especially tree-based models. They do well on small tabular data, need little tuning and little data. Neural nets are generally not the first choice here, though this depends on the dataset.
- **Large unstructured data (text, images, audio):** neural networks/LLMs.
- **Hybrid:** convert unstructured data into structured features (e.g. LLM extraction), then apply classical ML.

**Feature engineering** converts raw data into more informative inputs. Deep learning reduced manual effort for unstructured data because networks learn representations. For tabular data, ratios, aggregations and time-based variables can still help a lot; gradient-boosted trees with good features remain very competitive.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.6 Transfer Learning and Adaptation

Transfer learning reuses knowledge from a pretrained model for a new task, because pretraining from scratch is very expensive.

| Method | Weights updated? | Notes |
|---|---|---|
| Full fine-tuning | All | Highest cost; risk of catastrophic forgetting |
| Parameter-efficient (e.g. LoRA) | Small added/adapter subset | Cheaper, easier to store and swap |
| In-context learning | None | Instructions and examples in the prompt |

**Interview takeaway:** transfer learning is the umbrella; in-context learning adapts *behaviour* without changing weights.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.7 Embeddings and Similarity

**What:** learned vectors that place semantically similar items close together, typically trained with contrastive learning on similar/dissimilar pairs.

| Measure | Captures | Use when |
|---|---|---|
| Cosine similarity | Direction (angle) only | Default for many text embedding models, where direction encodes meaning |
| Dot product | Direction and magnitude | The model deliberately encodes useful information in magnitude. For normalised vectors it equals cosine |
| Euclidean distance | Straight-line distance | The model was trained for it; for normalised vectors it ranks the same as cosine |

Always use the metric the embedding model was trained for.

**Where embeddings fail**
1. **Numbers and dates:** unreliable numeric/temporal comparison.
2. **Exact identifiers:** similar-looking IDs/SKUs get confused.
3. **Domain jargon:** specialised terms may be poorly understood.
4. **Long chunks:** several topics dilute one vector.
5. **Asymmetry:** short queries and long passages have different distributions.

**Mitigation:** combine vector search with BM25 and metadata filters ([2.6](#26-retrieval-dense-bm25-hybrid-rrf), [2.7](#27-metadata-filtering)).

<details>
<summary>🧠 Quick check: why might a search for "ERR-4021" return "ERR-4012" docs?</summary>

Embeddings capture meaning, not exact characters, so near-identical identifiers look similar. Use BM25 or exact-match filters for identifiers.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.8 Tokens and Context Windows

- Text is split into tokens (sub-words), and models operate on tokens, not characters or words.
- **Consequences:** weak at character-level tasks (counting letters, reversing strings); unreliable arithmetic; unusual inputs/identifiers and code-heavy text may tokenise inefficiently; **token efficiency varies by language**, so the same sentence can cost a different number of tokens in different languages, affecting cost and effective context.
- **Context window** is the maximum tokens a model can consider at once, and it covers **input + output combined**. Make sure prompt tokens plus generated tokens fit within the limit.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.9 Generation: Logits to Decoding

**Pipeline:** logits (raw scores per vocabulary token) → softmax (probabilities) → pick next token.

| Strategy | Behaviour |
|---|---|
| Greedy | Always the highest-probability token; deterministic, can be repetitive |
| Sampling | Draw randomly according to the distribution |
| Temperature | Divides logits before softmax. Low → sharper (more deterministic); high → flatter (more random) |
| Top-k | Sample only from the k most likely tokens |
| Top-p (nucleus) | Sample from the smallest set of top tokens whose cumulative probability reaches p, so the pool size adapts to the model's confidence |

**Worked example (top-p = 0.8):** next-token probabilities A = 0.50, B = 0.30, C = 0.15, D = 0.05.
Cumulative: A → 0.50, A+B → 0.80 (reaches p, stop). Keep {A, B}, renormalise to A = 0.625, B = 0.375, and sample from those two.

**Interview takeaway:** temperature reshapes the distribution; top-k/top-p truncate it.

<details>
<summary>🧠 Quick check: what does temperature → 0 approach?</summary>

Greedy decoding: the highest-probability token is picked almost every time.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)


## 1.10 Evaluating Language Models

- **Perplexity** = `exp(average negative log-probability of the actual tokens)`. It measures how well a model predicts text (lower is better). It is useful for comparing language models on the same data and tokenizer, but it **does not measure task quality**, helpfulness or factuality.
- **BLEU:** n-gram overlap between generated and reference text, precision-oriented (machine translation).
- **ROUGE:** overlap with the reference, recall-oriented (summarisation).
- Overlap metrics miss meaning: a correct paraphrase can score low.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.11 Model Compression

| Technique | What | Trade-offs / when |
|---|---|---|
| Quantisation | Store weights (sometimes activations) at lower precision, e.g. FP32 → FP16/BF16/INT8/INT4 | Less memory, fits smaller GPUs; some accuracy loss; speedup depends on hardware and implementation. Best when memory is the constraint |
| Pruning | Remove unneeded weights. *Unstructured:* individual (often small-magnitude) weights. *Structured:* neurons, channels, attention heads | Unstructured sparsity needs engineering/hardware support to speed anything up. Consider it when you can exploit sparsity or small architectures |
| Distillation | Train a smaller "student" to imitate a larger "teacher" | Good for narrow, repetitive tasks with enough representative data; lowers inference cost |

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.12 Positional Encoding and Long Context

- Self-attention has no built-in sense of order, so **positional information** must be injected: absolute encodings (added to token embeddings) or **RoPE** (rotary: rotates query/key vectors so attention depends on relative position).
- **Long-context limits:**
  - Attention cost grows roughly **O(n²)** with sequence length, increasing compute, memory and latency.
  - **Lost in the middle:** research shows models often use information near the start and end of long contexts better than the middle. The effect varies by model.
  - Models can degrade beyond lengths seen in training unless extended with position-scaling techniques.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.13 Alignment: SFT, RLHF, DPO

Pretraining (next-token prediction) teaches language, not necessarily following instructions or avoiding harm.

| | SFT | RLHF | DPO |
|---|---|---|---|
| Data | (instruction, desired response) | (prompt, response, human preference) → reward model | (prompt, preferred, rejected) |
| Learns | What a good response looks like | Which responses humans prefer | Same preference signal, directly |
| Components | One model | Policy + reward model + RL loop (e.g. PPO) | One model + reference model; no reward model or RL loop |
| Cost | Low | High, operationally complex | Simpler than RLHF |

- **SFT:** same loss as pretraining (predict next token) but on curated instruction-response pairs. Good for consistent JSON, domain formats, classification, tone/structure, and specialised instruction-following.
- **RLHF:** (1) collect human preferences, (2) train a reward model to score preferred responses higher, (3) optimise the policy (the LLM) with RL, commonly **PPO**, against the reward.
- **Reward hacking:** the policy exploits loopholes in the reward model, getting high scores without truly satisfying users. A KL penalty against the original model is commonly used to limit drift.
- **DPO** is *not* SFT on preferred answers: its objective uses both preferred and rejected responses, increasing the relative likelihood of preferred ones.

<details>
<summary>🧠 Quick check: what does DPO remove compared with RLHF?</summary>

The separate reward model and the RL loop. It optimises the language model directly on (prompt, preferred, rejected) pairs.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 1.14 Prompting vs RAG vs Fine-tuning

| Symptom | Fix |
|---|---|
| Wrong format / missing instructions | **Prompt engineering** |
| Missing knowledge (private, new, changing data) | **RAG** |
| Has knowledge but wrong behaviour/style/task skill | **Fine-tuning** (SFT/LoRA) |

- Start with prompting, add RAG for knowledge, fine-tune for behaviour. They combine well.
- Full fine-tuning: updates all weights; costs GPU time and risks catastrophic forgetting. Consider it with sufficient data and compute and evidence that lighter methods (prompting, PEFT) are not enough.
- Fine-tuning is a poor way to inject fast-changing or private knowledge: retraining per update is impractical, and you cannot easily enforce per-user permissions or cite sources.

<details>
<summary>🧠 Quick check: the bot knows the facts but answers in the wrong tone. Prompt, RAG or fine-tune?</summary>

Try prompting first. If behaviour is still inconsistent at scale, fine-tune (SFT/LoRA). RAG fixes missing knowledge, not behaviour.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

---

# Part 2: Production RAG

## 2.1 Why RAG

**What:** retrieve relevant information from your documents at query time and give it to the LLM to generate a grounded answer.

**Is it "just search"? Honest trade-offs**

| Against RAG | For RAG |
|---|---|
| Small or structured data may not need it | Documents are messy: tables, scans, attachments need correct parsing |
| Modern long-context models can take whole documents | Dense retrieval matches meaning, unlike Ctrl+F/keyword search |
| Many failure points: parsing, chunking, embeddings, fusion, reranking | Scale: finding the right passage among millions within a latency budget (often ~2 s) |
| | Synthesis across scattered fragments |
| | Freshness and hallucination control; citations |

**Key driver:** private, frequently changing data cannot be fine-tuned into the model each time; RAG separates knowledge (index) from reasoning (model) and allows permission-aware access.

**Interview takeaway:** simple search is solved; accurate, permission-aware, grounded reasoning over messy real-world data is still hard.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.2 Architecture
![RAG pipeline flowchart](https://imgs.search.brave.com/KQKl0E6POKLm0h4zj3QWCmJ7swfZ4ddQVL4Ljsn9Ggw/rs:fit:860:0:0:0/g:ce/aHR0cHM6Ly9jZG4u/cHJvZC53ZWJzaXRl/LWZpbGVzLmNvbS82/ODg0OTRiZmNiNTZj/ZTVhMWUzNDFhNDIv/NjljYTQyMWE0ZDkw/MDQxZGQ4NTBmZTI4/X0Jhc2ljJTIwUkFH/JTIwcGlwZWxpbmUl/MjBmbG93Y2hhcnQu/cG5n)

**Phase A: offline (build the knowledge base)**
1. **Ingestion:** parse and understand documents.
2. **Chunking:** split into pieces (fixed, recursive, semantic, structural); choose size, overlap, parent-child links.
3. **Embedding:** convert chunks to vectors.
4. **Indexing:** store vectors, text and metadata for efficient search.

**Phase B: online (answer the query)**
5. **Retrieval:** rewrite query if needed → BM25 + vector search → fuse with RRF → keep a wide candidate set.
6. **Reranking:** a cross-encoder scores query-chunk pairs; keep the best ~3-5.
7. **Prompt assembly:** system instructions + question + chunks + metadata/source references.
8. **Generation and post-validation:** produce the answer, then check it (groundedness, citations).

**Debugging principle:** failures compound. Bad parsing → bad chunks → bad retrieval → bad answers. Evaluate each stage separately ([2.12](#212-evaluation)).

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.3 Ingestion and Complex Documents

| Content | Goal | Approach |
|---|---|---|
| Tables | Preserve row/column relationships | Store a markdown/structured form **plus** a natural-language summary so semantic search can find it |
| Charts/images/diagrams | Capture information not in plain text | (a) Vision-model descriptions, embedded and indexed alongside the original figure; (b) multimodal embeddings (may struggle with numeric questions) |
| Scanned pages | Image → machine-readable text | OCR (e.g. Tesseract, PaddleOCR, Azure Document Intelligence, Google Document AI) |
| Complex layouts | Keep reading order, headings, columns, hierarchy | **Layout-aware parsing**: detect headings, paragraphs, tables, headers/footers, columns, captions (e.g. Docling, Unstructured, PyMuPDF, Azure Document Intelligence) |

**Parsing is fallible. Preserve provenance:** OCR confidence scores, page numbers, bounding boxes, original page images, low-confidence flags, and human review for critical or ambiguous values (amounts, dosages).

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.4 Chunking

Whole pages or long paragraphs compress into one vector and lose detail; tiny chunks lose context.

| Strategy | Idea | Use |
|---|---|---|
| Fixed-size | Split by token/character count (+ overlap) | Simple baseline |
| Recursive | Split by separators in order (sections → paragraphs → sentences) | Good general default |
| Semantic | Split where meaning shifts (embedding similarity) | Topic-diverse text; costs more, not always better |
| Structure-aware | Split along headings, tables, clauses | Manuals, contracts, reports |

**Trade-off:** smaller chunks tend to improve *precision* (focused matches) but can hurt *recall* and context (answers span chunks). Larger chunks keep context but dilute embeddings and waste prompt tokens. **Parent-child** chunking retrieves on small child chunks and returns the larger parent for context.

**Choosing a strategy empirically:** build a fixed set of queries with known source passages → chunk with each strategy → use the *same* embedding model, retrieval method and queries → compare Recall@K, MRR, NDCG@K.

<details>
<summary>🧠 Quick check: what does parent-child chunking solve?</summary>

Small chunks match precisely but lack context; large chunks give context but blur matching. Parent-child searches small chunks and returns the larger parent.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.5 Embedding Model Selection

Don't rely on public leaderboards alone. Build a **domain test set**: realistic questions, each labelled with the passage(s) that answer it (citations). Run candidate models on the same chunks and compare Recall@K/MRR/NDCG (plus latency, cost, dimension/storage, language and max-length support).

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.6 Retrieval: Dense, BM25, Hybrid, RRF

| | BM25 (sparse/keyword) | Dense (vector) |
|---|---|---|
| Matches | Exact terms, IDs, rare words | Meaning, paraphrases |
| Weak at | Vocabulary mismatch | Exact identifiers, numbers, jargon ([1.7](#17-embeddings-and-similarity)) |

**Hybrid retrieval** runs both and merges the results.

**Why not add raw scores?** BM25 scores and vector similarities are on different, non-comparable scales and distributions. A naive sum lets one dominate arbitrarily.

**Reciprocal Rank Fusion (RRF)** uses *ranks*, not scores:

```
RRF(d) = Σ over retrievers 1 / (k + rank_i(d))      (k is a constant, commonly ~60)
```

**Worked example (k = 60):** doc A is rank 1 in BM25 and rank 3 in vector search.
RRF(A) = 1/61 + 1/63 ≈ 0.0164 + 0.0159 = **0.0323**.
Doc B is rank 2 in BM25 only: 1/62 ≈ **0.0161**. A wins because both retrievers like it.

Weights can be added to favour BM25 or vector search depending on the corpus (keyword-heavy vs. semantic-heavy). Retrieve a wider candidate set here, then rerank.

<details>
<summary>🧠 Quick check: why use RRF instead of adding BM25 and vector scores?</summary>

Their scores are on different scales and distributions, so a sum is arbitrary. RRF uses ranks, which are comparable across retrievers.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.7 Metadata Filtering

**Vector similarity decides relevance; metadata decides eligibility** (tenant, permissions, date, version, document type).

| | Pre-filtering | Post-filtering |
|---|---|---|
| How | Filter, then search the subset | Search, then filter results |
| Good for | Strict requirements (permissions, tenant) | Soft preferences |
| Risk | Slow when the filter is very selective | May return too few results if the filter removes most of them |

**Why selective pre-filtering can be slow:** with HNSW graph indexes, if only ~100 of a million vectors qualify, the search may traverse many non-matching nodes to find enough valid neighbours (and recall can drop).

**Mitigations:** partition/shard by high-cardinality fields; use a vector database with native filtered ANN search (e.g. Qdrant, Pinecone, Weaviate, Milvus); use scalar indexes on metadata; no single strategy fits all, so benchmark across filter selectivity, Recall@K and p95 latency.

Permission filters should be enforced at retrieval time, never left to the LLM.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.8 Reranking and ColBERT

| Model type | How it works | Cost / use |
|---|---|---|
| **Bi-encoder** | Query and chunk embedded *separately* → one vector each | Fast, precomputable; first-stage retrieval. Single-vector compression loses detail |
| **Cross-encoder** | Query and chunk fed *together* through the model | Most accurate, but one forward pass per pair and nothing precomputed; rerank only a limited candidate set (tens to ~100+) |
| **Late interaction (ColBERT)** | One embedding **per token** for query and chunk; chunk token vectors precomputed | Preserves fine detail; more storage; scoring cost between the two |

**ColBERT scoring (MaxSim):** for each query token, take its maximum similarity over the chunk's token vectors, then sum over query tokens. This reduces the information loss of one-vector-per-chunk.

**Rule of thumb:** with a small candidate set (~100), cross-encoder reranking is usually enough; with a large retrieval set and many technical terms, ColBERT-style late interaction is worth considering. Validate on your own data.

<details>
<summary>🧠 Quick check: why not use a cross-encoder over the whole corpus?</summary>

It needs one model pass per (query, chunk) pair and nothing can be precomputed, so it is too slow at scale. Use a fast first stage, then rerank a small candidate set.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.9 Query Transformation and Routing

User wording often differs from document wording. Dense retrieval helps but isn't perfect.

| Technique | What it does |
|---|---|
| Query rewriting | Rephrase to match document vocabulary |
| **HyDE** | LLM writes a *hypothetical* answer; embed that to search. **It is a search probe, not evidence**: it may be wrong, so never use it as a source. Final answers must come from retrieved documents, often combining original-query and HyDE retrieval |
| Decomposition | Split a multi-part question into simpler sub-queries, retrieve for each, then merge |
| Step-back | Broaden the query to retrieve general context that contains the answer |

A **query router** (LLM or classifier) picks which technique, index or data source (vector, SQL, graph) to use. Each LLM step adds latency, cost and a failure point, so apply them selectively.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.10 Multi-turn Retrieval

Follow-ups like "What about the second one? Does it support refunds?" can't be searched as-is.

**History-aware retrieval (query contextualisation):** before retrieval, a small LLM rewrites the latest message into a **standalone question** using the conversation history, e.g. → "Does the Premium plan support refunds?"

**Practices:** bound the history length; detect topic changes (don't carry stale context); prevent invented details in the rewrite; ask the user to clarify when ambiguous.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.11 Grounded Generation

Ways to reduce hallucination:
1. **Retrieval confidence gate:** if retrieval signals are weak, don't answer normally. (Confidence is a signal, not proof of correctness.)
2. **Prompt contract:** answer only from provided context; otherwise say "I could not find sufficient information in the available documents."
3. **Groundedness verification:** check each claim is supported by the retrieved text (LLM judge or NLI model).
4. **Citation validation:** verify cited sources exist, were retrieved, and actually support the claim.

**Contradicting documents:** check metadata (version, date, scope) → prefer the authoritative, applicable one when justified → if conflict remains, report it explicitly with citations → fix recurring conflicts at ingestion (dedupe, versioning).

**Prompt assembly tip:** put the most relevant chunks where models use context best (not buried in the middle) and keep context short and focused.

<details>
<summary>🧠 Quick check: retrieval confidence is high but the answer is wrong. How?</summary>

Confidence measures how well chunks match the query, not whether they contain or support the correct answer. Verify groundedness and citations separately.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.12 Evaluation

**Evaluate retrieval before judging generation.**

| Metric | Definition |
|---|---|
| Recall@K | Relevant items found in top K ÷ total relevant items |
| Precision@K | Relevant items in top K ÷ K |
| MRR | Mean of `1 / rank of first relevant result` across queries |
| NDCG@K | Uses *graded* relevance with a position discount; rewards putting the most useful documents highest |

**Worked examples**
- **Recall/Precision@5:** 4 relevant docs exist; 2 of them appear in the top 5. Recall@5 = 2/4 = 0.5, Precision@5 = 2/5 = 0.4.
- **MRR:** first relevant result at rank 1, 3 and 2 for three queries → (1/1 + 1/3 + 1/2) / 3 ≈ **0.61**.
- **NDCG@3:** relevance grades (0-3) of the returned list are [2, 3, 0]. DCG = 2/log₂2 + 3/log₂3 + 0 ≈ 2 + 1.89 = 3.89. The ideal order [3, 2, 0] gives 3 + 1.26 = 4.26. NDCG ≈ 3.89 / 4.26 ≈ **0.91**.

**Generation metrics:** groundedness/faithfulness (supported by context), answer correctness, answer relevance, citation accuracy.

**Retrieval relevance ≠ answer correctness.** Relevant chunks can still yield a wrong answer, and the right answer can occur by luck.

**Diagnosing failures**

| Observation | Likely cause |
|---|---|
| Low Recall@K | Parsing, chunking, embedding model, missing hybrid search, filters |
| Good recall, poor ranking (low MRR/NDCG) | Needs reranking |
| Good retrieval, wrong answers | Chunk quality, context assembly (order, truncation, noise), prompt, generator |
| Answer unsupported by context | Weak grounding contract, no verification |

Build a labelled dataset from real or synthetic queries with their answer passages, and keep it for regression testing every time you change a component.

<details>
<summary>🧠 Quick check: Recall@K is high but MRR is low. What does that mean?</summary>

The right chunks are being found but ranked low. Add or improve a reranker.
</details>

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.13 GraphRAG

A **knowledge graph** stores entities and relationships. **GraphRAG** helps when answers require **multi-hop** reasoning across documents ("Which suppliers of component X are in regions affected by Y?").

- Cost: extraction, graph building and maintenance. It is overkill for ordinary lookup questions.
- **Lighter alternative:** structured metadata and links between chunks (references, parent/child, "see section…") let the system follow references, giving some relationship-aware retrieval without a full graph.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.14 Long Context vs RAG

Larger windows do help: RAG can retrieve richer context. But long context does not replace RAG:

1. **Cost:** sending everything costs far more input tokens per request. RAG sends only reranked top chunks. (RAG has its own costs: parsing, embedding, vector storage, reranking, infrastructure, maintenance.)
2. **Latency:** the model must process all tokens (attention cost grows roughly quadratically); RAG adds only a small retrieval step.
3. **Quality:** *lost in the middle*: information buried in long inputs is often used less reliably.

Also: corpora can exceed any window; permissions, freshness and citations are easier with retrieval. For small, static document sets, long context alone may be simpler and sufficient.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

## 2.15 Operations: Freshness, Caching, Monitoring

**Keeping the index current**
- Stable document IDs and content hashes to detect changes.
- On change: re-chunk and re-embed **only that document**; upsert vectors.
- On delete: remove chunks, vectors and related cache entries.
- **Changing the embedding model requires re-embedding the whole corpus**, because vectors from different models aren't comparable. Build a new index → evaluate on the test set → compare with the old → switch traffic once validated.
- A **stale index** no longer matches the current authoritative source of truth. Monitor index age, update lag, no-hit rate, and failed ingestion/deletion events.
- The index is living infrastructure, not a one-time upload.

**Prompt caching:** the provider temporarily stores the processed prefix of a prompt so repeated requests with the same beginning skip reprocessing it (lower input cost and latency).
- **Structure:** static content first (system instructions, tool definitions, fixed references), dynamic content last (retrieved chunks, user question).
- **Verify it works:** track cache hit rate, cached input tokens, input token cost, request latency.
- Caches have a short time-to-live; the first request after a gap pays full price.

**Common production failure points:** parsing errors, poor chunking, wrong embedding model, no hybrid search, unfiltered/over-filtered results, missing reranking, context assembly mistakes, stale or conflicting data, permission leaks, missing monitoring.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

---

# Revision Checklist

- [ ] Explain loss, gradient, backprop, learning rate, epoch.
- [ ] Diagnose under/overfitting; compare L1, L2, dropout, early stopping.
- [ ] Explain k-fold CV and the four leakage types; place preprocessing and SMOTE correctly.
- [ ] Choose among precision, recall, F1, ROC-AUC, PR-AUC for imbalanced data.
- [ ] Explain cosine vs dot vs Euclidean and five embedding failure modes.
- [ ] Explain tokenisation consequences and the context window (input + output).
- [ ] Walk through logits → softmax → temperature/top-k/top-p.
- [ ] Define perplexity and say why it isn't a task metric.
- [ ] Compare quantisation, pruning, distillation.
- [ ] Explain RoPE, O(n²) attention and lost in the middle.
- [ ] Compare SFT, RLHF (reward model, PPO, reward hacking) and DPO.
- [ ] Decide between prompting, RAG and fine-tuning.
- [ ] Draw the offline and online RAG pipelines.
- [ ] Compare chunking strategies and size trade-offs; evaluate them empirically.
- [ ] Explain BM25 vs dense, hybrid search, and why RRF uses ranks.
- [ ] Contrast bi-encoder, cross-encoder and ColBERT (MaxSim).
- [ ] Explain HyDE and why it isn't evidence; decomposition, step-back, routing.
- [ ] Compare pre- vs post-filtering and the HNSW filtering problem.
- [ ] Handle tables, images, scans, layouts; preserve OCR provenance.
- [ ] List hallucination controls and conflict handling.
- [ ] Compute Recall@K, Precision@K, MRR, NDCG; diagnose retrieval vs generation failures.
- [ ] Say when GraphRAG is justified and when it's overkill.
- [ ] Argue long context vs RAG on cost, latency, quality.
- [ ] Describe index updates, re-embedding, caching and monitoring.

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

---

# Glossary of Abbreviations

| Short form | Full form |
|---|---|
| ANN | Approximate Nearest Neighbour |
| BERT | Bidirectional Encoder Representations from Transformers |
| BF16 | Brain Floating Point (16-bit) |
| BLEU | Bilingual Evaluation Understudy |
| BM25 | Best Matching 25 (keyword ranking function) |
| ColBERT | Contextualized Late Interaction over BERT |
| CV | Cross-Validation |
| DCG / NDCG | Discounted Cumulative Gain / Normalized Discounted Cumulative Gain |
| DPO | Direct Preference Optimization |
| F1 | Harmonic mean of precision and recall (F1-score) |
| FN / FP / TN / TP | False Negative / False Positive / True Negative / True Positive |
| FP16 / FP32 | Floating Point, 16-bit / 32-bit |
| FPR / TPR | False Positive Rate / True Positive Rate |
| GPU | Graphics Processing Unit |
| GraphRAG | Graph-based Retrieval-Augmented Generation |
| HNSW | Hierarchical Navigable Small World (graph index) |
| HyDE | Hypothetical Document Embeddings |
| ID / SKU | Identifier / Stock Keeping Unit |
| INT4 / INT8 | 4-bit / 8-bit Integer |
| K / Top-K | Number of results considered (e.g. Recall@K) |
| KL | Kullback-Leibler (divergence) |
| LLM | Large Language Model |
| LoRA | Low-Rank Adaptation |
| MAE | Mean Absolute Error |
| MaxSim | Maximum Similarity (ColBERT scoring) |
| ML | Machine Learning |
| MRR | Mean Reciprocal Rank |
| MSE | Mean Squared Error |
| NLI | Natural Language Inference |
| OCR | Optical Character Recognition |
| p95 | 95th-percentile (latency) |
| PEFT | Parameter-Efficient Fine-Tuning |
| PPO | Proximal Policy Optimization |
| PR-AUC | Area Under the Precision-Recall Curve |
| RAG | Retrieval-Augmented Generation |
| RLHF | Reinforcement Learning from Human Feedback |
| ROC-AUC | Area Under the Receiver Operating Characteristic Curve |
| RoPE | Rotary Positional Embedding |
| ROUGE | Recall-Oriented Understudy for Gisting Evaluation |
| RR | Reciprocal Rank |
| RRF | Reciprocal Rank Fusion |
| SFT | Supervised Fine-Tuning |
| SMOTE | Synthetic Minority Over-sampling Technique |
| SQL | Structured Query Language |
| TTL | Time To Live |

[↑ Back to top](#ml-llm-and-production-rag-interview-prep-guide)

---

# Contributing

Found an error, an unclear explanation or a missing topic? Open an **issue** or a **pull request**. Corrections are especially welcome. Please keep explanations concise and avoid unsourced claims.

# License

Released under the [MIT License](LICENSE).
