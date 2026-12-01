# Changelog

All notable changes to TeAL are documented here.

TeAL follows Semantic Versioning. Before 1.0, backward-incompatible public API changes may occur in a minor release; patch releases are reserved for backward-compatible fixes and maintenance.

## [Unreleased]

No changes recorded after the v0.14.0 release candidate.

## [0.14.0] - Unreleased (preparing)

### Added

- **Generic frozen GeCo predictors** (#96): execute ordered fitted members through a single classifier, fixed arithmetic rule, or fitted probability aggregator. Structural `aggregation_kind` replaces learned algorithm-name dispatch, enabling decision tree stacking and random forest members from GeCo 0.16.0 without new TeAL training logic.
- Preserve aggregation kind, member routing, positive classes, thresholds and provenance in saved operator state, assets, workers and checkpoints. Add pinned acceptance of actual linked exports and replay.

### Fixed

- Handle valid empty sparse/dense translator batches across standalone, arithmetic and learned predictors without estimator calls, while retaining class, width and alignment checks.
- Resolve absent or null stacker positive class to the final positive class while preserving explicit zero.

### Compatibility and limits

- Neutral predictor format remains v1; legacy single, arithmetic and logistic states remain readable, including historically supported single-class replay. New GeCo committee exports require compatible probability models. Older TeAL may reject new aggregation forms.
- Fitted assets require compatible Python and estimator environments; no universal cross-version serialization guarantee. TeAL executes the frozen procedure without retraining or establishing scientific validity.

### Release notes

- Tag after release-preparation checks pass. Pair with GeCo 0.16.0 for new authoring functionality.

## [0.13.0] - 2026-11-24

### Added

- **Distinct software and execution-platform provenance** (TeAL #85, #94): record persistent, portable software-environment identities separately from local OS/hardware/accelerator observations. Capture the opening interpreter and actual execution provenance without fabricating historical records.
- **Verified secondary Python execution** (TeAL #86, #94): delegate supported built-in TextLength translations and compatible resumptions to a selected registered interpreter with isolated same-interpreter worker pools, checked installation identity, and execution-attempt provenance. Other translators and arbitrary Pipelines are not yet cross-interpreter operations.
- **Explicit uv-managed environments** (TeAL #88, #94): plan, install, reuse and rediscover verified user-local Python/TeAL/extras environments. `gpu="auto"` supports verified accelerator preference with CPU fallback; `gpu=True` requires a working supported accelerator. Installation does not modify the opening notebook.
- **Portable conditional software specifications** (TeAL #89, #94): create, export, validate, import and reconstruct locked TeAL base/parallel CPU software specifications using exact Python patches, immutable TeAL source identity and verified applicable dependency resolutions. Imported specifications never install automatically; current support does not include GeCo or accelerator-heavy locks.
- **Selected-interpreter GeCo launches** (TeAL #90, #94): launch and supervise an existing linked exploratory or Focus workspace in a compatible registered environment, independently specifying the GeCo runtime device.
- **Named environments and external dependency files** (TeAL #93–#94): persist project-local case-insensitive environment names; optionally construct from standalone `uv.lock`, `requirements.txt` or pip-freeze input with explicit provenance and honest observed/unlocked status.

### Changed

- The active environment default is scoped to the open `Project` instance; it is not a persistent global preference, and environment selection never rebinds the parent Python process.
- Explicit environment creation or delegated launch performs local verification and fails rather than silently using the parent interpreter. OS/driver/platform changes are observed for provenance, not treated as automatic CPU-resume prohibitions.
- Linked GeCo retains ordinary current-interpreter launches, with the new `environment=` option selecting an alternate interpreter when appropriate.

### Compatibility and release notes

- Preserve existing scientifically valid Projects, artifacts, frozen operator/device constraints, and historical work. The unused experimental mixed environment/platform registry is not a supported migration target.
- Managed observed/unlocked environments, portable CPU locks, and external dependency-file installations have **different reproducibility guarantees**; none guarantees bit-identical numerical results or transfers scientific model weights.
- Published as [v0.13.0](https://github.com/zacthinks/text-analysis-lab/releases/tag/v0.13.0) on November 24, 2026.

## [0.12.2] - 2026-11-21

### Added

- Optional `--no-warmup` flag for `teal geco` standard linked-workspace launches, forwarding `warmup=False` to compatible GeCo versions. Without the flag, existing launch behavior is unchanged (TeAL #77).

### Notes

- This patch release prepares the CLI opt-out for GeCo's default-enabled launch-time runtime preparation. GeCo owns UMAP and semantic-library warm-up; TeAL does not alter the UMAP fitting algorithm, training semantics, or saved artifacts.
- The CLI option depends on a GeCo version supporting `GeometricCoder.launch(warmup=False)`. Focus Coding behavior is unchanged.
- Historical note: v0.12.2 is tagged; the environments and platform features are reserved for v0.13.0.

## [0.12.1] - 2026-11-15

### Added

- TeAL-linked GeCo workspaces can now be created without an initial geometry, preserving their keyed document universe, declared numerical text source, separate display text, and metadata. Researchers may add numerical geometries later through GeCo (PR #68).
- Optional `display_text_field` selects a display-text column independently of the numerical source's `text_field`, without changing the GeCo document text column's name (PR #68).

### Changed

- Geometry-backed linked-workspace creation retains its existing frozen Pipeline replay and keyed-matrix validation; geometry-free creation validates that the numerical text source is a table with the requested text field and covers all document keys (PR #68).

### Fixed

- Geometry-free creation rejects a projection or geometry name without an initial geometry and does not register a dummy numerical representation (PR #68).

### Notes

- GeCo owns interactive geometry construction and coding state; TeAL continues to own immutable text/numerical artifacts, source identities, and frozen replay. Existing geometry-backed links remain supported.


## [0.12.0] - 2026-11-12

### Added

- Public sklearn-compatible `FeatureScaleNormalizer` for column-wise RMS (default) or strict-L2 feature scaling with a tunable exponent `gamma`; fitted statistics support dense and sparse inputs, sklearn Pipelines, model selection, and frozen estimator reuse (PR #74).
- Versioned neutral fitted scaler state and a conversion helper to export sklearn Pipelines without depending on a foreign scaler's Python import path (PR #74).
- `FeatureMatrix` metadata transforms for raw numeric features, population z-score standardization, min-max scaling, categorical one-hot encoding, fixed-width bins with optional anchor, quantile bins, equal-width bins, and explicit bin boundaries (PR #75).
- Frozen, replayable numeric statistics and bin/category definitions, including deterministic ordered feature names, JSON-safe boundaries, and selected-column lazy materialization with sparse one-hot bin rendering (PR #75).

### Changed

- `FeatureMatrix` numerical metadata fitting now handles missing values, zero-variance columns, tied quantiles, out-of-range values, and lower-inclusive/upper-exclusive bin boundaries explicitly. Quantile boundaries use deterministic bounded-reservoir estimation, so learned quantiles may be approximate for large columns (PR #75).
- Int64 and uint64 metadata differences are preserved for z-score/min-max scaling before float conversion. Raw or binned integer values outside the conservatively lossless float64 feature range are explicitly rejected instead of silently collapsing distinct observations (PR #75).

### Fixed

- Consolidate duplicate sparse CSR/CSC coordinates before computing fitted feature-column moments, without changing the caller's matrix; preserve sklearn Pipeline metadata routing during portable scaler export (PR #74).
- Robust fixed-width decimal alignment, overflow-resistant min-max and equal-width/quantile interpolation, permanently inactive data-fitted bins with no valid observations, and preserved legacy numeric mappings using NumPy scalar values (PR #75).

### Notes

- Classifier-specific feature-column scaling remains an sklearn preprocessing operation, distinct from durable `FeatureMatrix` representation construction.
- The frozen metadata recipe retains an explicit one-source geometry contract; there is no multi-geometry concatenation or GeCo UI change in this release.

## [0.11.3] - 2026-11-11

### Added

- Explicit `allow_looser_lineage=False` option on `Project.pipeline(...)` and `Pipeline.from_artifacts(...)`: strict reconstruction remains the default; opt-in reconstruction supports the narrowly verified same-operation spaCy sibling sentence-to-token path, using the original frozen operator (PR #73).
- TeAL-owned discovery of compatible saved spaCy token artifacts and frozen text-replay validation for linked GeCo workspaces, including sentence-level geometries derived from sibling tokens (PR #73).

### Fixed

- Isolate unusable historical token candidates during spaCy token discovery: operator- and artifact-loading errors no longer hide valid alternatives; unexpected programming errors remain visible (PR #73).

### Notes

- Looser lineage changes which transformation chains may be reconstructed; it does **not** automatically disable artifact execution. Compatible document artifacts can use the frozen pipeline; already sentence-keyed artifacts still raise spaCy's ordinary key-collision error.
- A sentence string replayed independently may receive context-sensitive spaCy annotations that differ from its original full-document processing. Stored corpus tokens and their provenance are unchanged.
- Published as GitHub release `v0.11.3` on November 11, 2026.

## [0.11.2] - 2026-11-10

### Added

- Boolean `metadata_filters` in `ArtifactCountVectorizer`, applied before feature generation while preserving the existing tokens-only input, grouped batching, and fitted vocabulary semantics (PR #72).
- Explicit spaCy behavior for inputs that produce no tokens: error by default, or opt-in `empty_doc="dummy"` to emit a countable synthetic token with `is_placeholder=True` that may become a vocabulary feature (PR #72).

### Fixed

- Frozen spaCy-to-count-vectorizer replay respects custom sentence-key names, preventing n-grams from crossing sentence boundaries during standalone transformation (PR #72).

### Notes

- Token groups with rows that all fail metadata filters receive zero vectors. Inputs for which spaCy emits no token rows are rejected by default; opt-in dummy tokens can instead preserve their presence for downstream vectorization.
- The new spaCy setting is frozen with the translator; no additional target artifact or multi-source batching contract is introduced.

## [0.11.1] - 2026-11-05

### Fixed

- `SentenceTransformerEncoder(truncation="truncate")` no longer emits redundant warnings when explicitly truncating overlength inputs; per-document token-count and truncation metadata remain available (PR #65).

## [0.11.0] - 2026-11-03

### Added

- `Project.probability_sample()` infers and records simple random, stratified and Bernoulli sampling designs with keyed samples, remainders and inclusion probabilities (PR #60).
- Design-based generalized-difference inference for supported probability audits, subgroup contrasts and opt-in IID superpopulation variance diagnostics (PR #61).
- Direct estimation, finite certainty-known labels, median/left-quantile estimates, corrected GD quantiles and conservative direct SRSWOR quantile rank intervals (PR #62).
- Project-independent user-level model manager for supported spaCy pipelines, Hugging Face FastCoref/LingMess/WSL, AllenNLP SRL and TeAL-owned auxiliary resources, with Python and `teal models` CLI/JSON operations (PR #63).
- Automatic first-use acquisition of supported official spaCy pipeline data in a reusable shared cache without installing Python packages; frozen operators retain strict resource identity (PR #63).

### Changed

- Expanded probability-audit design validation and explicitly separated supported point estimates and variance diagnostics from inference intervals (PRs #61–#62).
- Automatic sampled-data Wald confidence intervals and normal p-values for means, totals and grouped contrasts are unavailable because their coverage was not sufficiently reliable in the tested settings, including opt-in superpopulation means. Point estimates and design standard errors remain available (PR #62).
- Hugging Face model prefetch and ordinary TeAL inference share native/provider-aware model caches; WSL preparation includes its pinned DeBERTa base configuration (PR #63).

### Fixed

- Consistency checks for externally asserted probability designs and keyed sample/probability alignment; conservative handling of unsupported confidence intervals (PRs #60–#62).
- Native Hugging Face revision-specific removal and shared-cache reuse, honest model readiness semantics and spaCy model-manager CLI package classification (PR #63).

### Notes

- Noncensus generalized-difference quantile confidence intervals and sampled stratified/Bernoulli direct quantile confidence intervals are intentionally unavailable (PR #62).
- Expensive real-provider inference and cross-profile cache acceptance run only through an opt-in manual workflow, not regular push/PR CI (PR #63).
- Deleting a shared model resource may disrupt projects that still need it; external Python packages and WordNet lexicons are not removed by the manager.

## [0.10.0] - 2026-10-30

### Added

- Register existing TeAL topic-model artifacts in linked GeCo workspaces using `project.geco.create(topic_models=...)` or `linked.add_topic_model(...)`. Validation covers membership and ArgMax ancestry, artifact type, keys, dimensions, and optional topic descriptions; linked providers can retrieve registered artifacts by stable keys (PR #56).
- `PatternExtractor` for full-match named-group extraction into data and metadata, with configurable unmatched-row behavior, standalone previews, frozen state, parallel workers, and checkpoint recovery (PR #59).
- Multi-field and metadata-aware `RegexCleaner(fields=..., metadata_mode=...)`, combined-field `TextLength(fields=..., output_field=...)` with configurable units and delimiter, and metadata-source selection in `DelimiterDecomposer` (PR #59).

### Changed

- Canonical query scopes keep structural primary-key output labels immutable, distinguish the `include_data` naming universe from query projection, and resolve fields through advertised output labels consistently across operations and materialization (PR #58).
- Expanded text translators preserve scoped input bindings through persisted, parallel, and resumed execution. Existing legacy single-field selection remains supported (PR #59).
- TeAL's `uv` GeCo Git source now follows the `main` branch instead of `master`.
- Remove the temporary `preshed<3.0.14` cap from spaCy-enabled extras after the upstream compatibility fix.

### Fixed

- Query-column collision and exact-label regressions for keys, data, metadata, attachments, literal dotted labels, joined/merged sources, matrices, and reopened artifacts (PR #58).
- `RegexCleaner` rejects ambiguous modern field mappings; `TextLength` rejects duplicate generated metadata names and handles scalar single-field combined input correctly (PR #59).

### Deprecated

- `RegexCleaner(text_field=..., output_field=...)` is retained for legacy uses and serialized states, but explicit use now warns ahead of 1.0.0; prefer `fields` (PR #59).

### Notes

- Real TeAL–GeCo integration tests added with PR #56 are opt-in and run through the manual workflow, not ordinary automatic CI.

## [0.9.0] - 2026-10-20

### Added

- `FeatureMatrix` builds frozen, replayable dense or sparse feature matrices from existing matrix features and selected numeric/categorical data or metadata. Its recipe-backed artifact computes requested rows and columns lazily rather than storing an expanded copy, with frozen ordered features and categorical vocabularies that transfer to compatible new sources (PR #53).
- `Project.translate(...)` accepts an already-fitted scikit-learn predictor or Pipeline by adopting it into TeAL's durable `FittedPredictor` infrastructure; unfitted and transformer-only estimators are rejected. Explicit `FittedPredictor` use remains supported (PR #54).
- `analysis.ClassifierSearch` compares sklearn classifiers on one or more key-aligned dense/sparse TeAL matrix representations. Search fits on explicitly selected development labels, uses shared CV/holdout folds with optional group isolation, reports candidate scores and failures, and finalizes a selected candidate by freshly fitting it on all development examples (PR #55).
- Scikit-learn-backed grid, randomized, and successive-halving search strategies; explicit initial versus realized fit accounting for adaptive searches; optional compact or verbose search progress; and cumulative `fit_more(...)` for additional model/representation candidates without refitting earlier candidates (PR #55).
- Durable selected-model provenance including the development-key fingerprint, representation, model parameters, and search strategy, with persisted and reloadable fitted predictions. Real-text lexical/latent notebook execution is checked in CI; a larger, independent-test 20 Newsgroups notebook supports manual validation (PR #55).

### Changed

- Raise the minimum scikit-learn version from 1.6.1 to **1.9.1** and add `rich>=13.9` as a core dependency for sklearn's native search callbacks. Existing environments pinned to older scikit-learn releases must upgrade before installing TeAL 0.9.0.
- The new search API delegates cross-validation and hyperparameter evaluation to scikit-learn rather than retaining a parallel model-selection implementation. `ClassifierSearch` is an in-memory analysis utility, not a persisted search Artifact; only explicitly finalized predictors become reusable frozen operators.

### Notes

- The small Wikinews notebooks validate end-to-end interoperability, not generalizable classification performance. The full 20 Newsgroups notebook uses development-only fitting and a separate test partition for an independently evaluated example.
- Existing stored-matrix and `FeatureSubset` behavior remains on its original path unless the new `FeatureMatrix` provider is explicitly used.

## [0.8.0] - 2026-10-19

### Added

- `ArgMax()` translator for dense or sparse named matrices, producing a preserved-key table of each row's `max_feature` and `max_value`; deterministic feature-name ties, unassigned all-zero rows, and sparse implicit-zero handling (PR #48).
- Ephemeral `svd_spectrum()` matrix diagnostics and reusable standalone `visualization.scree(...)` plots for component energy and explained variance (PRs #44–#45).
- Query-time `with_artifacts` / `with_columns` composition of explicitly selected keyed table, JSONL, and matrix features without publishing a joined Artifact, including native and streaming output support (PRs #43, #46, #47).
- Scatter-plot color and hover attachments via `with_artifacts` and `with_columns`, including opt-in categorical missing-color labeling (PR #49).
- Bounded histogram and crosstab aggregation over attached relational and selected matrix fields, including qualified collisions (PR #50).
- Explicit `with_artifacts` and `with_columns` pass-through for the curated table, records, preview, sample, and streaming row/batch convenience wrappers.

### Changed

### Fixed

### Deprecated

### Removed

## [0.7.0] - 2026-10-13

### Added

- Opt-in two-pass fitting for the scikit-learn-backed `CountVectorizer` when an unfitted translator receives `Project.translate(..., batch_size=N)`. Each batch uses sklearn preprocessing and unrestricted vocabulary learning; global TF/DF filtering and a frozen vocabulary are applied before sparse matrix output is replayed.
- Opt-in complete-group, two-pass fitting for `ArtifactCountVectorizer` through `Project.translate(..., batch_by="<key>", batch_size=N)`. Aggregation respects retained primary-key prefixes and n-gram sequence boundaries.
- Translator-specific regression coverage for whole-versus-batched vocabulary and keyed matrix parity, stop words, stemming, character analyzers, DF thresholds, `max_features` ties, empty batches, checkpoint/resume, and persisted operator reuse.

### Changed

- Both count vectorizers now default to underscore-separated displayed word n-gram labels (for example, `new_york`) and support a configurable `ngram_separator`. The sklearn-backed vectorizer keeps its internal sklearn vocabulary strings unchanged; previously saved operators retain their earlier separator convention.
- Whole-artifact fitting remains the default when no batching opt-in is supplied. Fitted `CountVectorizer` reuse continues to transform in one pass; `ArtifactCountVectorizer` grouped batches are constrained not to split their output groups.

### Fixed

- Prevent ambiguous artifact-token n-gram labels from silently combining distinct features across batches, including fitted one-pass reuse. Operation-local collision tracking is cleared after successful finalization.

### Notes

- Both batched fitting modes retain corpus-wide feature statistics in memory and checkpoint them for recovery. A single large batch or an exceptionally large distinct-feature vocabulary can still require substantial memory.

## [0.6.0] - 2026-10-12

### Added

- Optional multi-pass `BaseTranslator.translation_passes(...)` negotiation with a default of one, a nonterminal `complete_translation_pass(...)` callback, and `TranslationRequest.pass_index/pass_count` execution context.
- Repeat traversal of one saved translation plan for sequential and supported parallel routes. Each pass must fully drain its canonical results and checkpoint before subsequent workers are created.
- Durable pass/unit checkpoint reconciliation and terminal callback checkpointing for resumable repeated translation; compatibility with old one-pass operation descriptors.
- Regression tests for pass barriers, repeated grouped/multi-source plans, existing one-pass behavior, interrupted resume, and multi-output publication.

### Changed

- Parallel repeated-pass execution creates new worker translators from the updated canonical state after each pass barrier.
- The release changes the public translator execution protocol without changing default one-pass semantics or frozen scientific-state restrictions.

### Notes

- Repeated passes reread source artifacts and use the same stored source-unit assignments; no all-batches memory cache is introduced. A very large individual batch can still exceed memory.
- Crash recovery does not provide transactional exactly-once side effects outside TeAL's checkpoint/writer guarantees.
- `CountVectorizer` and `ArtifactCountVectorizer` have not yet been converted to a batched multi-pass fitting algorithm.

## [0.5.0] - 2026-10-12

### Added

- Optional `Project.translate(..., batch_by="<primary-key level>", batch_size=N)` for complete hierarchical key-group batching. `batch_by` names one actual primary-key column; TeAL resolves the inclusive prefix so repeated child IDs under different parent keys remain separate.
- Optional `SourceRequest.min_batch_by` for a translator to declare the finest acceptable complete-group batch level. Requests finer than the requirement are rejected rather than silently changing the caller's batching policy.

### Changed

- Grouped translation plans persist chosen key groups and processing order in the operation's SQLite execution plan for durable retry and resume. Legacy row-based batching remains the default, with unchanged positional request constructors.
- Grouped batches follow first-seen group order and original source position *within* each group. Rows may therefore appear in a different physical order from interleaved row batching.

### Fixed

- Reject grouped `form="single"` requests that could discard records. Only one full-primary-key row per grouped batch is accepted with that form.
- Preserve grouped execution with arbitrary valid key names that overlap SQL planning labels, and migrate previously persisted positional plan tables.

### Notes

- The first grouped batching implementation applies to single-source `mode="batches"` requests. Translators requesting `mode="full_artifact"` still use their existing behavior; grouping requests against them are rejected. A single exceptionally large group may still require substantial memory.
- `ArtifactCountVectorizer` does **not** yet fit or transform in multiple batches; its two-pass refactor is deferred.
- This is a focused **minor release** under TeAL's existing policy because it adds a new optional public execution mode and translator constraint; release numbers indicate API evolution, not the magnitude of the implementation. No existing translator scientific semantics or positional request constructors are intentionally changed.

## [0.4.0] - 2026-10-11

### Added

- Generic matrix-row `top_features()` analysis with value, absolute, probability, term/document frequency, corpus-adjusted lift, empirical unshrunk FREX, and custom scorers, including canonical Feature Metadata alignment and corpus references.
- Persisted-Project DTM/LDA/SVD ranking acceptance checks across reopening, plus cross-family clustering acceptance.

- Ten unsupervised clustering translators with keyed, provenance-aware matrix outputs: KMeans, MiniBatchKMeans, KMedoids, SphericalKMeans, DBSCAN, HDBSCAN, OPTICS, AgglomerativeClustering, GaussianMixture, and SpectralClustering. Explicit fit-only and reusable frozen-model boundaries, sparse hard assignments, density-noise semantics, and dense Gaussian-mixture posterior responsibilities.
- Optional Rust FasterPAM `kmedoids` backend (`[kmedoids]` extra), upstream scientific credits, and NumPy/SciPy spherical K-means referenced to spherecluster.
- Backend-version fit provenance, clustering-specific scientific documentation, and integrated ten-method persistence/reuse tests.

### Changed

### Fixed

### Deprecated

### Removed

## [0.3.0] - 2026-10-09

### Added

- Standalone translation contracts for reusable translators.
- Transform-only `Pipeline` composition and reconstruction from explicit artifact provenance intervals.
- Explicit GeCo `documents`, `text`, and `display_text` roles with Pipeline-backed geometry replay.
- Strict frozen-operator snapshot semantics, schema v2, and an isolated legacy migration path.
- `Project.upgrade_legacy_operators(...)` for explicit, exact, auditable upgrades of eligible pre-strict projects without rerunning analyses.
- Runtime package version reporting through `text_analysis_lab.__version__`.
- A documented SemVer/release workflow with version consistency checks and tag-triggered GitHub releases.

### Changed

- Frozen translators now distinguish scientific state from execution-only controls more strictly.
- Reconstructable external model/resource references can serve as frozen scientific state when exact identity is pinned.
- GeCo Semantic Search and arbitrary new-text transforms now use the same recovered frozen Pipeline.
- SentenceTransformer encoders follow the selected model's normal default prompt behavior unless an explicit prompt override is frozen.
- Column-wise matrix normalization is executable but not reusable for arbitrary new-row replay.
- Legacy project upgrades rebind only completed operations to exact reusable strict replacements; historical-only and incomplete state remains untouched.

### Fixed

- Matrix SQL queries now retain filtering/sorting on relational key, position, and metadata columns while returning an actionable error only when a matrix feature is incorrectly referenced as a SQL column.
- Legacy project upgrades recover interrupted operation-descriptor synchronization and refuse ambiguous prior strict migrations rather than guessing.

### Deprecated

- Historical SentenceTransformer `task` state remains loadable for pre-1.0 compatibility, with a warning; new encoders no longer expose `task` as the preferred public abstraction.

### Removed

- The private GeCo-specific representation replay engine, replaced by general Pipeline reconstruction.

## [0.2.0] - 2026-09-30

Development checkpoint preceding the standalone translator, strict-freeze, Pipeline reconstruction, GeCo replay, and legacy-project upgrade refactors.

## [0.1.0] - 2026-09-10

Initial development release.
