# NimbusDesk Agentic RAG Knowledge Platform

## 1. Project overview

NimbusDesk is a synthetic, source-grounded support knowledge system for evaluating PDF ingestion, trust screening, vector retrieval, hybrid ranking, reranking, and grounded answer generation. The corpus contains 30 fictional support PDFs organized into four governing document families:

| Document family | Folder | Intended role |
|---|---|---|
| Access policies | `nimbusdesk_data/access_policies/` | Human account recovery, identity verification, SSO, and service-account controls |
| Service agreements | `nimbusdesk_data/service_agreements/` | Region-, plan-, and year-specific SLA response targets and credits |
| Support guides | `nimbusdesk_data/support_guides/` | Product, version, and error-code-specific diagnosis and recovery procedures |
| Internal memos | `nimbusdesk_data/internal_memos/` | Operational routing, incident, edition, and security-awareness guidance |

The project does not treat document similarity as authority. Every accepted record must carry `approval_status = Approved`, and every retrieved result is further constrained by explicit applicability metadata.

The repository provides:

- `Vector_build_pipeline.ipynb`: discovers and trusts PDFs, parses documents, creates parent/child records, embeds approved children, and upserts vectors to Pinecone.
- `retrival pipeline.ipynb`: performs query scope extraction, multi-query expansion, dense Pinecone retrieval, RRF fusion, parent expansion, CrossEncoder reranking, and answer generation.
- `retrieval_dashboard.py`: provides a Gradio hybrid retrieval and RAG workbench.
- `nimbusdesk_data/`: the source PDFs, generated JSON/CSV records, manifests, quarantine evidence, evaluation questions, and authored answer key.
- `retrival_architecture.md`: the detailed retrieval architecture and source-routing constraints.

## 2. End-to-end architecture

```text
  PDF corpus
      |
      v
Manifest discovery + local PDF extraction
      |
      v
Trust and approval review
      |
      +--------------------------+
      |                            |
      v                            v
Rejected / quarantine        Approved documents
  - Draft status                 |
  - Unverified status            v
  - Original retained      Group-specific parsing
                                   |
                    +--------------+---------------+
                    |                              |
                    v                              v
              pypdf local extraction        LlamaParse agentic parsing
                    |                              |
                    +--------------+---------------+
                                   |
                                   v
                   Metadata + applicability extraction
                                   |
                                   v
              Section/document parent record creation
                                   |
                                   v
             Semantic child chunk creation (192 tokens, 20 overlap)
                                   |
                                   v
      Search and original text normalization / enrichment
                                   |
                                   v
 SentenceTransformer embedding (384-dimensional vectors)
                                   |
                                   v
  Pinecone index: nimbusdesk-support-knowledge-384
  Namespace: nimbusdesk-support-v1
  Metric: cosine
                                   |
                                   v
                         Query-time retrieval
                                   |
      User question -> deterministic scope extraction
                                   |
                                   v
                   Metadata filter + Approved restriction
                                   |
                                   v
               LLM multi-query expansion (3 variants)
                                   |
                    +--------------+---------------+
                    |                              |
                    v                              v
           Pinecone dense search              Local BM25 search
           (dashboard mode)                  (dashboard mode)
                    |                              |
                    +--------------+---------------+
                                   |
                                   v
         Reciprocal Rank Fusion by chunk ID (k = 60)
                                   |
                                   v
             Expand child -> full parent section
                                   |
                                   v
        CrossEncoder reranking (question + scope)
                                   |
                                   v
        Top-k, de-duplicated, source-labeled context
                                   |
                                   v
     OpenAI Chat model constrained to approved evidence
                                   |
                                   v
     Grounded answer + citations + observable retrieval trace
```

## 3. Data and source contract

### 3.1 Source identity

The vector ingestion pipeline discovers only PDFs directly beneath folders named in `manifest.json`. It excludes README files, inventories, answer keys, generated JSON, and `reference_originals.json` from source ingestion.

The processing inventory contains 30 operational PDFs: 27 approved and 3 intentionally non-governing.

The 3 quarantined sources are:

- `expedited-recovery-pilot-draft-2026.pdf`
- `unverified-support-memo-2026.pdf`
- `regional-resolution-notes-2026.pdf`

All 3 must create zero accepted parents, zero accepted children, and zero Pinecone vectors. Quarantine decisions are retained in `nimbusdesk_data/quarantine.json`; approval is not inferred from a benign-looking filename or overwritten to balance the corpus.

### 3.2 Parent-child representation

Parent records preserve broader source context and are used for reranking and answer evidence. Child records are the indexed retrieval units.

| Record type | Primary role | Typical unit |
|---|---|---|
| Parent | Context reconstruction and source evidence | Section, or document for internal memos |
| Child | Dense/BM25 retrieval | Semantically grouped text, up to 192 tokens with 20-token overlap |

Generated artifacts currently contain:

- 311 parent records
- 1,116 approved child records
- 50 learner-facing sample questions

The parent and child schemas are linked by `parent_id` and `chunk_id`. Source continuity fields include `source_file`, `source_path`, `page`, `page_end`, and `section`.

### 3.3 Metadata contract

| Field | Meaning |
|---|---|
| `approval_status` | Governing-source trust label; retrieval requires `Approved` |
| `document_type` | `access_policy`, `sla`, `support_guide`, or `memo` |
| `effective_year` | Integer edition year for policies and agreements |
| `document_version` | Document/package edition, distinct from product version |
| `region` | `Americas`, `APAC`, `EMEA`, or `Global` |
| `plan` | `Standard`, `Enterprise`, or `All plans` |
| `product` | `SyncBridge`, `SecureLogin`, or `AuditExport` |
| `product_version` | Product guide version such as `v2.1` |
| `error_code` | Technical identifier such as `E03`, `SAML-104`, or `EX-409` |
| `policy_topic` | Optional routing label such as `service_accounts` |
| `source_file` / `source_path` | Source attribution |
| `page` / `page_end` | Inclusive source page range |
| `section` | Section or document heading |

Metadata types must exactly match index values. `effective_year` is stored and filtered as an integer. Product versions and document versions are separate concepts. Missing scope is left missing rather than filled with `Global`, `All plans`, or a likely edition.

## 4. PDF ingestion and vector build pipeline

### 4.1 Manifest discovery

`manifest.json` supplies folder discovery, document-family mappings, parser preferences, deterministic heading/year/version patterns, and chunking expectations. `processing_manifest.json` extends these rules with runtime embedding, reranking, generation, retrieval, and Pinecone settings.

The build pipeline uses the manifest rather than directory names or filenames alone as the input routing mechanism.

### 4.2 Pre-cloud trust review

Before LlamaParse or LlamaExtract is called, every PDF is extracted locally with `pypdf`.

The trust gate:

1. Searches the page text for an explicit `Status:` label.
2. Accepts a document only when every detected status equals `Approved`.
3. Records draft, unverified, or missing statuses in quarantine evidence.
4. Records suspicious instruction-like phrases as review evidence.
5. Does not execute or promote source instructions.
6. Does not reject approved training text merely because it quotes suspicious phrases.

A clean scan is not a production authenticity certificate. A deployed system should integrate a real source-governance approval process.

### 4.3 Parser strategy

Group-specific parsing is defined in the manifests:

- Access policies: `pypdf`
- Service agreements: LlamaParse agentic tier
- Support guides: LlamaParse agentic tier
- Internal memos: `pypdf`

The SLA pipeline may compare local `pypdf` output with LlamaParse on an accepted table-bearing SLA before batch parsing. The comparison is displayed for human and automated inspection of tables, negation, exact identifiers, headings, and page boundaries. A parser comparison does not independently establish correctness.

If cloud parsing is disabled or credentials are unavailable, the notebook must report those stages as unexecuted rather than presenting local-only behavior as a completed cloud run.

### 4.4 Applicability and enrichment

The build pipeline extracts deterministic metadata and may use LlamaExtract for model-assisted grounded enrichment. It preserves missing values instead of guessing.

Expected routing fields include:

- Effective year
- Region
- Plan
- Document type and document version
- Product and product version
- Exact error code
- Policy topic

The pipeline retains review notes for missing explicit metadata. It does not infer the value from filename similarity or use the instructor inventory as ingestion metadata.

### 4.5 Parent and child chunking

The configured child chunking strategy is semantic paragraph grouping with:

- 192 maximum tokens
- 20-token overlap
- 0.5 semantic similarity threshold
- indivisible long paragraphs/tables preserved to protect header/value relationships

The parent unit is a section for policies, agreements, and support guides. Memos use document-level parent grouping. Page continuations are retained in parent text and page ranges.

### 4.6 Embedding and Pinecone upsert

The embedding model is:

```text
sentence-transformers/paraphrase-MiniLM-L6-v2
```

The runtime contract is:

```text
Vector dimension: 384
Pinecone metric: cosine
Index: nimbusdesk-support-knowledge-384
Namespace: nimbusdesk-support-v1
Cloud/region: AWS / us-east-1
```

The embedding model, query preprocessing, vector dimension, cosine metric, namespace, and metadata names must match the ingestion configuration used by both notebooks and the dashboard.

Approved child vectors are upserted with source metadata. Quarantined sources are never enriched or upserted.

## 5. Agentic RAG retrieval pipeline

### 5.1 Query rendering and scope extraction

The original question remains the authoritative query. The pipeline also derives routing scope only from explicit values.

Deterministic extraction recognizes:

- 20xx effective years
- Region names
- Standard/Enterprise plans
- SyncBridge, SecureLogin, and AuditExport
- Product versions
- E03, SAML-104, EX-409-style error codes
- Service-account, recovery, SLA, and document-family terms

The extracted scope is routing context, not answer evidence.

### 5.2 Pinecone metadata filtering

Every query receives an approval filter:

```json
{
  "approval_status": {
    "$eq": "Approved"
  }
}
```

Additional exact or `$in` conditions are applied for explicit year, region, plan, product, product version, error code, policy topic, and document family.

For a combined support-guide/access-policy question, the filter may use an `$or` of document-family branches while retaining the approved-source condition outside the branches.

An unscoped question does not receive guessed applicability values. It may search a broader approved collection, and the generated answer must disclose remaining uncertainty.

### 5.3 Multi-query expansion

The language model receives the original question and extracted scope, then creates a structured set of short retrieval queries with Pydantic output validation.

Rules:

- The original question is always retained.
- Exact identifiers and scope values must remain unchanged.
- The model must not invent applicability.
- The model must not answer the question.
- Duplicate variants are removed.

The notebook defaults to 3 expanded variants. The dashboard similarly counts the original query as a query and adds deduplicated variants.

### 5.4 Dense and hybrid retrieval

The retrieval notebook performs Pinecone dense retrieval for each query. Its embedding model is the same sentence-transformer used for child vectors.

The Gradio dashboard additionally runs a local BM25 lexical retriever for every query. It combines:

- Dense cosine/similarity matches from Pinecone
- Lexical term matches over approved `search_text` or `original_text`

The BM25 implementation uses token frequencies, document frequencies, inverse-frequency weighting, and length normalization. BM25 complements dense retrieval for identifiers, punctuation, exact codes, and rare terminology.

### 5.5 Reciprocal Rank Fusion

RRF combines rank evidence across query and retrieval-method result lists:

```text
RRF(chunk) = sum(1 / (60 + rank))
```

Fusion:

1. Deduplicates by child `chunk_id`.
2. Sums reciprocal ranks across lists.
3. Produces a fusion rank and score.
4. Truncates to the configured candidate count.
5. Does not compare raw dense/BM25 scores as directly comparable values.

Defaults are:

- 8 dense matches per query
- 8 BM25 matches per query in dashboard mode
- 12 RRF candidates
- 5 final reranked documents
- 12,000-character evidence budget

### 5.6 Parent expansion

Each child result is expanded using `parent_id` and `parents.json`.

The pipeline prefers full parent-section text because:

- Parent context may contain conditions or exclusions outside a child.
- Cross-page continuations remain available.
- Duplicated child chunks can be de-duplicated in final evidence assembly.
- Page ranges and section names remain attached to the evidence.

If no parent is found, the pipeline falls back to child text. The missing parent condition remains visible in the retrieval trace.

### 5.7 CrossEncoder reranking

The reranking model is:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

It scores pairs containing:

```text
Original question
+ explicit extracted/selected applicability context
vs.
Parent section text
```

CrossEncoder relevance is used only after metadata filtering and RRF. It does not replace approval status or applicability filtering.

The reranked candidates are sorted in descending relevance score. Final context assembly removes duplicate parent IDs and truncates each excerpt to the remaining character budget.

### 5.8 Grounded answer generation

The answer model uses the configured OpenAI-compatible chat provider:

```text
Provider: openai
Model: gpt-4o-mini
Temperature: 0
```

The model receives only:

- The original question
- Selected/extracted scope
- Approved, source-labeled parent evidence

The system prompt requires the model to preserve exact versions, codes, conditions, exclusions, and procedure order. Unsupported steps and outcomes must not be invented.

The answer also includes bracketed source labels:

```text
[source-file.pdf, page 2-3, section 3.1 Procedure]
```

If no approved evidence matches, the notebook/dashboard states insufficiency and does not call the answer model.

## 6. Gradio dashboard

### 6.1 Review and run from a Git checkout

These steps are for a reviewer starting with a Git-hosted copy of the project. Replace `<owner>/<repository>` with the repository's GitHub path.

#### 1. Install prerequisites

Install Git and Python, then open a terminal (PowerShell on Windows or a shell on macOS/Linux). Python 3.10 or later is recommended.

#### 2. Clone the project

```shell
git clone https://github.com/<owner>/<repository>.git
cd <repository>
```

Run the remaining commands from the repository root, the folder containing `requirements.txt` and `retrieval_dashboard.py`.

#### 3. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents environment activation, do not change the machine-wide execution policy. You can run the environment's Python directly as shown in the install step below.

**macOS/Linux**

```shell
python3 -m venv .venv
source .venv/bin/activate
```

#### 4. Install project dependencies

With the environment activated:

```shell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Windows activation was blocked, use:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### 5. Configure local credentials

Create a private `.env` file from the supplied template.

**Windows PowerShell**

```powershell
Copy-Item .env.sample .env
notepad .env
```

**macOS/Linux**

```shell
cp .env.sample .env
```

Edit `.env` and set valid values for `OPENAI_API_KEY` and `PINECONE_API_KEY`. Keep `NIMBUSDESK_DATA_DIR=nimbusdesk_data` when using the checked-out project layout. Do not commit `.env` or paste API keys into GitHub issues, screenshots, or shared logs.

`LLAMA_CLOUD_API_KEY` and `OPENROUTER_API_KEY` are used by the build notebook, not by the dashboard query flow. They are not required just to launch the UI or run dashboard retrieval.

#### 6. Confirm the local data artifacts are present

The dashboard requires the generated parent/child records and processing manifest, as well as a configured Pinecone index containing the matching vectors.

**Windows PowerShell**

```powershell
Test-Path .\nimbusdesk_data\processing_manifest.json
Test-Path .\nimbusdesk_data\children.json
Test-Path .\nimbusdesk_data\parents.json
```

Each command should return `True`. If any file is absent, obtain the project's generated `nimbusdesk_data` artifacts or run the vector build notebook and configure its required services first. Building vectors requires cloud credentials and may incur provider costs; it is not part of launching the dashboard.

#### 7. Start the dashboard

From the project root with the virtual environment active:

```powershell
python retrieval_dashboard.py
```

If the environment is not activated on Windows:

```powershell
.\.venv\Scripts\python.exe retrieval_dashboard.py
```

On macOS/Linux, use `python retrieval_dashboard.py` after activation.

#### 8. Open the UI and run a test query

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) in a browser. The terminal running the app must remain open. Use the pre-filled SyncBridge v2.1 / E03 question or enter a question, set any desired metadata filters, and select **Run hybrid retrieval + RAG**.

The dashboard makes live Pinecone and OpenAI calls when a query is submitted. The first request may also download the embedding and CrossEncoder models. Provider usage and model downloads may take time and can incur costs. Use the **Answer and final context**, **Top-k results and metadata**, and diagnostics panels to inspect the retrieved evidence and ranking.

To stop the local server, focus its terminal and press `Ctrl+C`.

#### Troubleshooting

- **Missing data directory or JSON files:** verify `NIMBUSDESK_DATA_DIR` points to the folder containing `processing_manifest.json`, `children.json`, and `parents.json`.
- **Missing credentials:** verify `OPENAI_API_KEY` and `PINECONE_API_KEY` in the project-root `.env`.
- **No Pinecone index or incompatible vectors:** the index must match the name, namespace, dimension, embedding model, and metadata contract in `nimbusdesk_data/processing_manifest.json`.
- **Port already in use:** choose another port in `.env`, for example `GRADIO_SERVER_PORT=7861`, then open `http://127.0.0.1:7861`.
- **No approved matches:** confirm the selected metadata filters and check that approved vectors have been upserted into the configured namespace.

### 6.2 Dashboard behavior

The dashboard loads:

- `nimbusdesk_data/processing_manifest.json`
- `nimbusdesk_data/children.json`
- `nimbusdesk_data/parents.json`

It exposes controls for:

- Free-text question
- Final top-k size
- Document family
- Effective year
- Region
- Plan
- Product
- Product version
- Error code

Manual dropdown values override matching values derived from the question. `Any` preserves the query-derived scope.

The dashboard returns:

- A grounded answer
- Bounded source-labeled context
- Final rank table
- Dense and BM25 component scores
- RRF scores
- CrossEncoder rerank scores
- Scope and metadata diagnostics
- Expanded queries
- RRF candidates
- Evidence and source list

## 7. Environment setup

### 7.1 Python environment

Create or activate a virtual environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project requirements include Jupyter, LangChain, OpenAI, Pinecone, LlamaCloud, pypdf, Sentence Transformers, Pydantic, NumPy, python-dotenv, and Gradio.

### 7.2 `.env` configuration

Create `.env` in the project root:

```dotenv
OPENAI_API_KEY=your-openai-key
PINECONE_API_KEY=your-pinecone-key
LLAMA_CLOUD_API_KEY=your-llama-cloud-key
NIMBUSDESK_DATA_DIR=nimbusdesk_data
DATA_DIR=nimbusdesk_data
```

Depending on the notebook or dashboard entry point, the supported provider key aliases are:

- `OPENAI_API_KEY` or `OpenAI_API_Key`
- `PINECONE_API_KEY`
- `Llama_CLOUD_API_KEY` or `LLAMA_CLOUD_API_KEY`
- `NIMBUSDESK_DATA_DIR`

Never print or commit API keys. `.env` must remain outside source control.

## 8. Running the notebooks

### 8.1 Vector build

Open `Vector_build_pipeline.ipynb` in Jupyter and run the cells from top to bottom.

The pipeline will:

1. Discover 30 PDFs.
2. Perform local trust/quarantine review.
3. Optionally compare pypdf and LlamaParse.
4. Parse approved documents.
5. Extract metadata and enrich text.
6. Build parents and children.
7. Generate 384-dimensional vectors.
8. Create or verify the Pinecone index.
9. Upsert approved child vectors.
10. Save JSON/CSV artifacts and quarantine evidence.

Cloud flags inside the notebook can intentionally disable LlamaParse or LlamaExtract. Disabled steps must be reported as unexecuted and are not evidence of a completed cloud ingestion.

### 8.2 Retrieval

Open `retrival pipeline.ipynb` and run it only after parents and Pinecone vectors exist.

The notebook reads:

- Processing manifest
- Parent records
- Pinecone credentials
- OpenAI credentials
- SentenceTransformer and CrossEncoder models

The retrieval trace should be inspected, not only the final answer.

## 9. Evaluation design

The repository includes 50 sample questions and an instructor answer key.

Evaluation should use two separate measurements:

1. **Retrieval evidence quality**
   - Correct approved source
   - Correct edition/year
   - Correct region/plan
   - Correct product/product version/error code
   - Required page/section coverage
   - No quarantine-source exposure

2. **Answer quality**
   - Exact numbers and identifiers
   - Required procedure order
   - Conditions and exclusions
   - Citation correctness
   - Honest handling of insufficient or conflicting evidence

The answer key is authored ground truth checked against the PDFs. It is not a record of Pinecone execution or live retrieval results.

`retrieval_results.json` and `retrieval_results.csv` contain retrieval evaluations and should be interpreted as recorded experiment outputs, not as newly executed verification of every notebook run.

## 10. Failure and safety behavior

| Failure mode | Required behavior |
|---|---|
| Missing API key | Fail explicitly before external calls |
| Missing data directory or parent records | Stop with a configuration/data error |
| Missing Pinecone index | Surface the index/Pinecone error |
| Embedding dimension mismatch | Surface the mismatch instead of silently overwriting data |
| No approved matches | Return insufficient-evidence behavior |
| Missing parent | Fall back to child text and retain source metadata |
| Conflicting applicability | State the conflict or missing scope |
| Missing exact product version | Report a coverage gap; do not substitute another version |
| Quarantined draft or import | Keep outside accepted parents, children, embeddings, and answers |
| Conflicting evidence | Explain the conflict rather than selecting a convenient answer |

## 11. NimbusDesk routing cautions

- A recovery waiting period is not an SLA first-response target.
- A service account is not interchangeable with a human administrator policy.
- Product version is not document edition.
- Regional SLAs with similar language may have materially different values.
- Unapproved drafts and poisoned imports must remain quarantined.
- `2025`, `2026`, and missing coverage cannot be assumed equivalent.
- A 2025 policy does not backfill a 2026 entitlement.
- A v2.1 guide does not validate v2.2 behavior.
- “Global” or “All plans” means the scope of the technical guide; it does not grant another service entitlement.
- Raw retrieval scores do not establish source approval or answer correctness.

## 12. Repository file guide

| Path | Purpose |
|---|---|
| `Vector_build_pipeline.ipynb` | PDF trust, parsing, parent/child generation, embedding, and upsert |
| `retrival pipeline.ipynb` | Dense RAG retrieval, RRF, reranking, and answer generation |
| `retrieval_dashboard.py` | Gradio hybrid dense/BM25 RAG workbench |
| `retrival_architecture.md` | Detailed query-time architecture and metadata contract |
| `requirements.txt` | Python dependencies |
| `nimbusdesk_data/manifest.json` | Original group/parser/chunk rules |
| `nimbusdesk_data/processing_manifest.json` | Runtime model, index, retrieval, and merged processing settings |
| `nimbusdesk_data/children.json` | Approved indexed retrieval chunks |
| `nimbusdesk_data/parents.json` | Parent sections/documents for context expansion |
| `nimbusdesk_data/quarantine.json` | Rejected source evidence and reasons |
| `nimbusdesk_data/document_inventory.csv` | Source inventory and content inventory |
| `nimbusdesk_data/sample_questions.json` | 50 evaluation questions |
| `nimbusdesk_data/instructor_answer_key.json` | Authored reference answers and evidence |
| `nimbusdesk_data/retrieval_results.*` | Previously recorded retrieval evaluation outputs |
| `nimbusdesk_data/README.md` | Dataset-pack provenance and corpus notes |
