# AI prompt and code review

I used ChatGPT to build a search engine for PostgreSQL documentation and review the code. The app compares BM25 keyword search with dense vector search. It uses a local MiniLM model to create embeddings and FAISS to search them.

## Starter prompt from the assignment

Source: *Semantic Document Search Engine & Empirical Retrieval Benchmarking*, Step 2, pages 4–5. This is the sample prompt provided in the assignment. The exact wording of the original chat request wasn't saved.

````text
You are a Staff Information Retrieval and Search Engineer. I need a modular Python 3.11+ semantic search and evaluation pipeline that indexes technical Markdown documentation, evaluates multiple chunking strategies, and benchmarks dense vector retrieval against BM25 keyword search.

Requirements:
1. Ingestion & Chunking (src/chunking.py):
- Implement `FixedSizeChunker(chunk_size: int, chunk_overlap: int)` that splits text on whitespace/tokens using `tiktoken`.
- Implement `StructureAwareChunker()` that splits on Markdown headers (#, ##, ###) while preserving code blocks (```) intact inside their parent sections.
- Each chunk must be a Pydantic model `DocumentChunk` with: chunk_id (str), content (str), metadata (dict with header hierarchy, line numbers), and parent_doc (str).

2. Dual Indexing (src/indexer.py):
- Dense Vector Store: Use ChromaDB (or LanceDB/FAISS) to embed and store chunks using OpenAI's `text-embedding-3-small` or HuggingFace `all-MiniLM-L6-v2`.
Normalize embeddings to unit length for cosine distance.
- Sparse Keyword Index: Use `rank_bm25.BM25Okapi` with tokenized, lower-cased, punctuation-stripped text.

3. Benchmark Engine (src/benchmarker.py):
- Ingest an evaluation dataset `eval_queries.json` with queries and target ground-truth chunk_ids or source header names.
- Implement retrieval evaluation computing:
- Hit Rate@K (fraction of queries where target chunk appears in top-K)
- Recall@K
- Mean Reciprocal Rank (MRR@K = average of 1 / rank of first relevant chunk)
- Latency (p50 and p95 query latency in milliseconds)
- Benchmark 4 configurations across the same dataset:
1. BM25 (Baseline)
2. Dense Vector (Small Chunks: 256 tokens)
3. Dense Vector (Large Chunks: 1024 tokens)
4. Dense Vector (Structure-Aware Chunking)

4. Clean Code Standards:
- Typed functions, clear docstrings, and decoupled search interfaces returning a standardized `SearchResult` model.

Provide production-grade, well-commented code split into `chunking.py`, `indexer.py`, and `benchmarker.py`.
````

## Two bugs found during AI-assisted review

### 1. BM25 missed an exact match for pg_dump

After the first benchmark, we found that some PostgreSQL documents stored the command as `pg\_dump`. A user would type `pg_dump`. The backslash caused the tokenizer to split the command in the document into two pieces, while the search query kept it as one. That made it harder for BM25 to find the exact command.

**Before** in `src/indexer.py`

```python
return re.findall(r"\w+", text.casefold())
```

**After**

```python
return re.findall(r"\w+", text.replace("\\_", "_").casefold())
```

The tokenizer now removes the backslash before an escaped underscore. Both versions of the command produce the same token. The original Markdown stays intact so the benchmark can still locate the exact passage.

The test `test_markdown_escaped_identifier_matches_plain_query` failed before the change and passed afterward.

### 2. The chunker split a code example in the middle

The structure-aware chunker uses Markdown headings to decide where a new section starts. It also tracks when it's inside a code block, since a line starting with `#` could be a Python comment.

The old code treated three backticks followed by the word `python` as the end of an open code block. That made the next comment look like a heading. The test produced three chunks when there should have been two.

**Before** in `src/chunking.py`

```python
elif value[0] == fence[0] and len(value) >= len(fence):
    fence = None
```

**After**

```python
elif (value[0] == fence[0] and len(value) >= len(fence)
      and not line[marker.end():].strip()):
    fence = None
```

The added condition checks what comes after the closing marker. The block closes only if the rest of the line is empty or contains just whitespace. The comment now stays inside the code example.

The test `test_fence_with_suffix_is_not_a_closing_fence` passed after the fix.

The earlier code is in `audit/indexer_before_review.py` and `audit/chunking_before_review.py`. The two failing tests are in `reports/review_failures.txt`, and the exact changes are in `audit/review_fixes.diff`.

## Two examples added on purpose to test the code

These earlier examples were introduced deliberately to check whether the tests could catch common mistakes.

### 1. Processing search terms differently from documents

In `audit/indexer_initial.py`, the code converted document text to lowercase but used `query.split()` for the search. An uppercase command followed by punctuation could get a score of zero. Checking the rank alone missed this because all the results tied at zero and the expected document happened to come first.

The fix in `src/indexer.py` uses `tokenize(query)` so both sides follow the same rules. The test `test_exact_identifier_and_case_punctuation` checks that the correct result ranks first and has a positive score.

### 2. Giving credit for results outside the top K

In `audit/benchmarker_initial.py`, the evaluator checked every result. If K was 2 and the correct answer came third, the evaluator still recorded a hit and a reciprocal rank of 1/3. Both should have been zero.

The fix in `src/benchmarker.py` checks only `matches[:k]`. The test `test_top_k_cutoff` verifies that an answer outside the cutoff gets zero credit. The evaluator also counts repeated copies of the same evidence only once when calculating recall.

The earlier test results are in `reports/initial_audit_tests.txt`. The changes are in `audit/fixes.diff`. All 11 tests passed in `reports/final_tests.txt`.

## Design choices and limitations

- **Chunk sizes.** The 256-token chunks overlap by 32 tokens. The 1,024-token chunks overlap by 128. Fixed windows can cut through code examples. The structure-aware version keeps sections together and ignores headings inside code blocks marked by backticks or tildes.
- **Answer labels.** Each expected answer uses a filename and an exact passage from the source. This lets the benchmark compare different chunk sizes even when chunk IDs change. `validate_labels` rejects missing or ambiguous passages. A result earns credit only if it contains the full passage, so an equally good answer elsewhere can be missed.
- **Search scores.** The app normalizes both query and document vectors. FAISS uses `IndexFlatIP` for exact search. With normalized vectors, the inner product equals cosine similarity, so higher scores rank first. Tests use both sample vectors and the real embedding model.
- **Long documents.** MiniLM can only read a limited number of tokens at once. The app splits long chunks into smaller windows, embeds each one, and combines them using token counts as weights. This includes the end of the chunk, although combining vectors can make individual details harder to find.
- **Evaluation questions.** AI proposed 10 keyword questions and 10 conceptual questions before the benchmark. They were kept the same across runs and received no independent human review.
- **Recall and hit rate.** Each question has one labeled answer, so Recall@K and Hit Rate@K are equal for this dataset. A separate test checks partial recall when a question has multiple answers.
- **Text boundaries.** The fixed-size chunker records the exact token positions from `tiktoken`. If a boundary falls inside a multibyte character, the displayed text can shift slightly to keep the character readable. The tests verify the exact overlap for ASCII text.
