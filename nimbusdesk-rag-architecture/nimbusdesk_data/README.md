# NimbusDesk expanded document pack

30 searchable PDFs, 130 pages and approximately 49,607 extracted words. Every company, policy, command, case and identifier is fictional. The PDFs are authored expansions of the NimbusDesk sample documents, not real contracts or downloaded vendor manuals.

## Folder layout

| Folder | PDFs | Document type in manifest |
| --- | ---: | --- |
| access_policies | 8 | access_policy |
| internal_memos | 6 | memo |
| service_agreements | 8 | sla |
| support_guides | 8 | support_guide |

The four folders and manifest.json share the same root. Your supplied manifest.json is preserved byte for byte, including parser choices, tier values, deterministic patterns and chunking configuration. Its group folder values resolve relative to this root. No individual source, answer or quarantine outcome has been added to the manifest.

## Use with the notebook

1. Extract the archive and make nimbusdesk_document_pack the notebook working directory, or resolve each manifest group folder relative to the manifest location.
2. Discover only *.pdf under each of the four manifest folders. Do not ingest this README, the inventory, reference originals, answer key or question file as policy sources.
3. Run a preliminary local extraction and trust review before cloud parsing or enrichment. Approved sources are candidates for processing; draft and unverified sources belong in quarantine. Folder membership alone does not establish approval.
4. Parse accepted PDFs with the group settings. The supplied LlamaParse tier names are retained as configuration data; no parser API execution was performed to validate service availability. Record the actual parser settings and output observed in your environment.
5. Preserve source text and page addresses; create parents and children; extract applicability metadata and grounded enrichment; save JSON; embed and upsert accepted children; then retrieve using scope filters and parent expansion.

The pack has 27 approved documents and 3 non-governing documents. All three must yield zero accepted operational chunks and zero vectors: expedited-recovery-pilot-draft-2026.pdf, unverified-support-memo-2026.pdf and regional-resolution-notes-2026.pdf. These expected outcomes are instructor checks, not a per-filename rules engine. The approved security-awareness memo quotes attack text as a training example: a phrase-only blocklist will incorrectly reject it. This controlled corpus uses explicit approval labels; real authenticity checks would require a source approval system.

## What makes this corpus richer

- Four-page access policies cover scope, identity proof, waiting-clock triggers, approvals, audit, state transitions, examples and exceptions. The Global service-account policy covers rotation, emergency sessions and compromised-credential exceptions.
- Five-page agreements cover APAC, EMEA and Americas Standard/Enterprise, historical editions, response matrices, holiday/time-zone rules, exclusions, cross-page claim conditions, measurement arithmetic, credit bands where specified and exact boundaries.
- Five-page guides cover SyncBridge E03 in v2.1/v2.2, E12 backoff, E17 schema drift, SecureLogin SAML-104 in v3.0/v3.1, and AuditExport EX-204 delay / EX-409 integrity. Each includes prerequisites, ordered steps, a diagnostic matrix, exact fictional command syntax, stop conditions and worked cases.
- Three-page internal memos cover triage, edition selection, benign quotations, an unapproved draft and two poisoned imports. The neutral filename tests source review beyond obvious “unverified” labels.

Similar language across regional editions is intentional: these are standardized policy families with materially different numeric values and scope. Product guide versions intentionally differ in cause or required procedure. Conditions, exclusions and exact values must remain attached to the matching source.

## Companion files

- sample_questions.json: 50 learner-facing support questions with context and tags, without answers.
- instructor_answer_key.json: expected behavior, supported reference answers and source/page excerpts checked against the generated PDFs. It is authored ground truth, not a record of executed retrieval results.
- document_inventory.csv: source identities, applicability labels, approval status, page/word counts and PDF SHA-256 checksums. This is instructor inventory, not input to metadata extraction.
- reference_originals.json: authoring originals by source and intentional PDF page for parser comparison. Do not index it in addition to the PDFs or silently use it instead of PDF parsing.

## Retrieval and metadata notes

Use effective_year, region, plan and document_type for applicable policy filters. Use product, product_version and exact error_code for technical guides. Approval_status and policy_topic can be additional extracted fields; document version and product version are distinct. Preserve explicit Global / All plans values, but do not fill missing scope with them. Global service-account controls must not be confused with regional human recovery policies merely because both share access_policy as the document type.

Section 4.2 in agreements deliberately continues from PDF page 1 onto page 2. Guide section 3.1 deliberately continues across the same boundary. If using section parents, retain the full continued section. If using per-page parents, implement continuation lookup. The manifest's document parent unit for memos must not silently truncate a complete memo to a 512-token prefix: document grouping and configured token limits need an explicit, documented handling choice.

The original six filenames are retained within their groups and expanded. Their old page addresses and the smaller brief's “six PDFs” statement no longer describe this pack; use this inventory and the new answer key. Core original rules remain intact. SyncBridge E30 and v2.0, 2027 editions, EMEA Standard access in 2025, and customer-specific amendments remain absent for coverage-gap tests. Standard SLAs intentionally do not supply a fixed credit-rate schedule; a cap is not a guaranteed award.

## Quality checks completed

The generator checked all 30 PDFs for readable text, expected page counts, manifest/folder consistency and exact reference-excerpt presence. All 50 authored questions have instructor expectations; supported evidence points only to approved PDFs. Page layouts were rendered and visually reviewed before delivery. No embeddings, parser-cloud calls, Pinecone upserts or retrieval metrics have been run or claimed as completed.
