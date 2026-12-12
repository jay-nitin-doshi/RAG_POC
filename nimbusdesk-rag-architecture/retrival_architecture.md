# NimbusDesk Retrieval Architecture

## 1. Purpose and scope

This document describes the query-time retrieval pipeline for the fictional NimbusDesk corpus. It covers query rendering, explicit context extraction, metadata filtering, multi-query expansion (MQE), vector search, Reciprocal Rank Fusion (RRF), parent-context expansion, cross-encoder reranking, grounded answer generation, and source reporting.

The corpus includes regional/year-specific access policies, service agreements, support guides, and internal memos. Applicability matters: similar text may differ by edition, region, plan, product, or product version. Retrieval therefore preserves exact identifiers and filters sources before ranking.

This is the retrieval architecture, not a document-ingestion implementation. The pipeline assumes that approved PDFs have already been reviewed, parsed, enriched, split into children and parents, embedded, and upserted into Pinecone.

## 2. System context

```text
User question
    |
    v
Render query + extract explicit scope
    |
    +--> Query scope: year, region, plan, product, version, error code, topic
    |
    v
Build metadata filter (always approval_status = Approved)
    |
    v
MQE: original question + identifier-preserving query variants
    |
    v
Embedding model --> Pinecone dense retrieval for each query
    |
    v
RRF across ranked result lists --> deduplicated candidate children
    |
    v
Child-to-parent expansion --> section text + page/source metadata
    |
    v
Cross-encoder reranking (question + extracted applicability context)
    |
    v
Bounded, source-labeled context
    |
    v
LLM answer constrained to retrieved approved context
    |
    +--> Answer with citations and structured source list
```

## 3. Data and metadata contract

The retriever expects NimbusDesk child records in Pinecone with metadata similar to:

| Field | Use |
| --- | --- |
| `text` or `original_text` / `search_text` | Embedded child content or searchable text |
| `parent_id` | Lookup key into the parent-section collection |
| `approval_status` | Governing-source filter; retrieval requires `Approved` |
| `document_type` | `access_policy`, `sla`, `support_guide`, or `memo` |
| `effective_year` | Policy/agreement edition applicability |
| `region`, `plan` | Regional/subscription applicability |
| `product`, `product_version`, `error_code` | Technical guide routing |
| `policy_topic` | Narrow routing for topics such as `service_accounts` |
| `source_file`, `source_path`, `page`, `page_end`, `section` | Evidence attribution |

Parent records are loaded from `nimbusdesk_data/parents.json` and contain the full section text and its source/page attributes. Child vectors are the retrieval units; parent text is used as the contextual unit. This preserves relevant nearby instructions and cross-page continuations without returning every chunk from a section as duplicate context.

Metadata field values and types must match those written during ingestion. For example, `effective_year` should be stored as an integer if the query filter sends an integer. Product version is distinct from document version. Missing region or plan must not be silently treated as `Global` or `All`.

## 4. Query-time stages

### 4.1 Query rendering

The user’s original question is retained unchanged as the authoritative query. Rendering adds an explicit scope summary for model prompts and search traceability; it does not rewrite user intent or invent applicability.

Example:

> SyncBridge v2.1 shows E03. What causes it and what is the ordered procedure?

### 4.2 Context extraction

Deterministic extraction identifies exact values already present in the question:

- Year(s): `effective_year`
- Region: `Americas`, `APAC`, `EMEA`, or `Global`
- Plan: `Standard` or `Enterprise`
- Product: `SyncBridge`, `SecureLogin`, or `AuditExport`
- Product version: e.g. `v2.1`
- Error code: e.g. `E03`, `SAML-104`, or `EX-409`
- Policy topic: e.g. `service_accounts`
- Likely document family based on explicit product and topic wording

The extracted context is a routing hint and a reranking feature. It is not answer evidence. No value is filled in just because it would be convenient for a filter.

### 4.3 Metadata filter and source trust

Every Pinecone query includes `approval_status = Approved`. Technical guide questions use exact product, product-version, and error-code filters when provided. Access-policy and SLA questions use the applicable year, region, plan, and document family when explicitly stated.

Questions that explicitly combine product troubleshooting and human account recovery can search both `support_guide` and `access_policy`. The filter expresses this as an OR between tightly scoped branches while retaining the approved-source condition outside the OR.

An unscoped question must not receive guessed region/year/plan filters. Where no exact source scope is stated, retrieval may return broader approved evidence, and the answer should state remaining uncertainty.

### 4.4 Multi-query expansion (MQE)

Structured LLM output generates a small set of complementary, concise retrieval queries. The original question is always included. Expansion prompts require preservation of exact product names, error codes, versions, years, regions, and plans; they ask for retrieval formulations, not answers.

### 4.5 Dense retrieval and ranking

Each query is encoded with the same SentenceTransformer model used for the indexed child vectors. Pinecone returns a top-k ranked list under the same metadata filter. Search results are normalized into a common record containing the vector score, rank, child text, parent key, and source metadata.

The index’s embedding model, vector dimension, normalization convention, and model version must match ingestion. A mismatch can produce invalid vectors or misleading ranking.

### 4.6 Reciprocal Rank Fusion

For each document `d`, RRF sums reciprocal ranks across query lists:

```text
RRF(d) = sum over query lists i of 1 / (k + rank_i(d))
```

The default constant is `k = 60`. RRF combines rank evidence without assuming raw vector scores from separate queries are directly comparable. Candidates are deduplicated by child ID, sorted by fused score, and truncated to the configured candidate count. Original search records are not mutated.

### 4.7 Parent context and reranking

Each candidate child is expanded to its parent section. Parent text is preferred for relevance assessment and generation because conditions, exceptions, and continued sections may be outside the retrieved child. Missing parent records fall back to child text; source identifiers remain attached to the candidate.

A CrossEncoder scores pairs of:

```text
[original question + extracted applicability context, parent-section text]
```

Candidates are sorted by this relevance score. This is a second-stage ranking model; it does not replace metadata filtering or source approval. Duplicate parent sections are removed during final context assembly.

### 4.8 Bounded context and answer

The final context has a maximum character budget and labels each excerpt with filename, page range, and section. The answer prompt directs the LLM to:

- Answer only from the supplied approved-source evidence.
- Preserve exact identifiers, values, conditions, exclusions, and procedure order.
- Avoid unsupported promises or invented instructions.
- Cite the supplied source labels.
- State when evidence is insufficient or conflicting.

The pipeline returns the answer, query scope, metadata filter, expanded queries, RRF candidates, reranked candidates, evidence context, and source list for inspection.

## 5. NimbusDesk-specific routing cautions

- An access recovery waiting period is not an SLA first-response target or a service-credit claim deadline.
- Global service-account controls are not interchangeable with regional human-account recovery policies.
- Technical guide product versions (e.g. `v2.1`) are not document editions.
- Similar regional SLA/policy language does not imply the same numeric values or scope.
- Draft and unverified memos must not be returned as governing operational evidence. Approval metadata, rather than a filename or phrase-only blocklist, controls source eligibility.
- A relevant child may point to a parent section continued across PDF pages; source page ranges must remain intact.
- A missing exact version (such as SyncBridge v2.0) is a coverage gap, not permission to substitute v2.1.

## 6. Configuration and operational requirements

The notebook reads provider credentials and the NimbusDesk data-folder path from `.env`:

- `OPENAI_API_KEY` or `OpenAI_API_Key`
- `PINECONE_API_KEY`
- `NIMBUSDESK_DATA_DIR` (folder containing `processing_manifest.json` and `parents.json`)

The notebook reads non-secret runtime settings from `processing_manifest.json`: Pinecone index name and namespace, embedding model, CrossEncoder model, LLM provider/model/temperature, and retrieval limits. The configured namespace is passed to every Pinecone query. API keys are never printed or stored in the notebook.

The notebook uses `python-dotenv`, `pinecone`, `sentence-transformers`, `pydantic`, `langchain-core`, and `langchain-openai`. These dependencies are listed in the project `requirements.txt`.

The configured Pinecone index must contain NimbusDesk vectors with the metadata contract above. Running the notebook performs external model/API calls and may incur costs. A syntactically valid notebook does not imply that credentials, index contents, provider availability, or retrieval quality have been validated.

## 7. Observability and validation

For each retrieval run, inspect:

1. Extracted scope and rendered query.
2. Filter branches and approved status restriction.
3. MQE outputs to ensure identifiers remain exact.
4. Candidate counts per query and whether expected source families appear.
5. RRF rank/score and de-duplication.
6. Parent section/page coverage and missing-parent fallbacks.
7. CrossEncoder scores and final ordering.
8. Final evidence text, source labels, answer claims, and citations.

Before deploying, test the 50 NimbusDesk sample questions against the instructor expectations. Measure retrieval evidence and answer behavior separately. Do not treat authored answer-key data as a record of live vector-search results.

## 8. Failure handling

- Missing credentials: stop with an explicit configuration error.
- Missing parent data: stop and ask for the correct data directory; do not silently omit expansion.
- Missing index or incompatible embedding dimensions: surface the Pinecone/model error.
- No approved matches: return no-answer / insufficient-evidence behavior instead of searching unapproved sources.
- Missing parent for a candidate: use the child's text and retain its source metadata, allowing the missing-parent condition to be inspected.
- Conflicting or incomplete applicability: state the gap; do not pick a convenient edition or broaden scope silently.
