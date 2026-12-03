# Text Analysis Lab (TeAL)

**Python 3.11+ · MIT License**

Text Analysis Lab (TeAL) is an end-to-end project environment for computer-assisted text analysis. It is designed to support transparent, intentional, rigorous, and reproducible multi-stage work: importing and restructuring corpora, building representations, exploring patterns, developing and validating measures, and carrying results into downstream analysis while preserving the relationships among those stages.

A TeAL `Project` owns durable, keyed `Artifacts` and records the lineage, operations, operator state, metadata, and methodological notes that connect them. The aim is to make complex text-analysis workflows easier to inspect, extend, rerun, and report without manually reconstructing how each intermediate object was produced.

For the broader motivation, architecture, and current project overview, see the [TeAL website](https://zacthinks.github.io/teal/).

## Software environments, execution platforms, and GeCo

TeAL now keeps **software environments** and **execution platforms** in separate, durable registries. An environment identifies the actual observed Python and installed-package inventory. Installation recipes, including portable locks, do not establish executor identity. A platform is a privacy-limited observation of OS, architecture and available accelerator/driver information; it is **not** a target to provision. Each new scientific operation records its actual environment and platform. Historical pre-registry operations retain unknown references, not fabricated metadata.

~~~python
from text_analysis_lab import Project
from text_analysis_lab.translators import TextLength

project = Project.open("my-project")
opening_environment = project.environments.opening_id
opening_platform = project.platforms.opening_id
environments = project.environments.list()
platforms = project.platforms.list()
~~~

The opening interpreter is the active default for each **open Project instance**. Changing it with `project.environments.set_default(environment_id)` affects subsequent work, not the running notebook interpreter, already-running GeCo sessions, or future reopened Project instances. An explicit `environment=` per call overrides the default for only that call. Local executable paths and cached installations are not stored in portable Project manifests.

### Invalid installed-package metadata

By default, project creation/opening and every artifact-producing operation require
a valid observation of the Python installation. If an installed distribution has
missing, unreadable or malformed metadata, TeAL reports the offending metadata
directory and stops. Repair/reinstall the affected distribution using the active
interpreter's package manager, recreate the environment, or select a valid
registered executor where cross-interpreter execution is supported.

If access to a project is necessary before repairing the installation, opt out
explicitly:

~~~python
project = Project.open("my-project", require_valid_environment=False)
# A separate, explicit permission is required for new local scientific work.
result = project.translate(
    TextLength({"text": "words"}), documents,
    require_valid_environment=False,
)["output"]
~~~

These permissions apply to each invocation; they are not stored as project policy.
An invalid local installation has no software fingerprint or registry entry:
`project.environments.opening_id` and the implicit default may be `None`.
An explicitly permitted operation records unknown (SQL NULL) software provenance
but retains its actual execution platform. A valid observation is still recorded
when available, even if an opt-out is supplied. Existing artifact reads and
idempotent alias reuse do not create new operations or rewrite provenance.
The opt-out does not authorize an invalid selected interpreter, or unsafe
checkpoint recovery with unknown software identity. Installed metadata is not
a cryptographic verification of every installed package byte.

### Cross-interpreter execution

Normal local translations preserve the existing execution path. For a distinct, verified registered Python interpreter, TeAL currently supports **built-in TextLength only**, with its documented supported arguments and compatible resume operations. The entire operation is delegated to one secondary TeAL process; its Dask workers use that process's Python interpreter. There is no Python-object pickle transport between environments and no general cross-interpreter translator or Pipeline support.

~~~python
# Register a second interpreter first, then bind its local executable:
project.environments.bind_interpreter(environment_b_id, "/path/to/B/bin/python")
result = project.translate(
    TextLength({"text": "words"}), documents,
    environment=environment_b_id, workers=1,
)["output"]
~~~

The selected child need not have the parent's TeAL version or source commit. TeAL checks its actual registered inventory, the supported operation protocol and persistence contract. Historical TeAL 0.13/0.14 children have a narrowly supported compatibility path for built-in TextLength; recovery requires a checkpoint with known matching observed-executor provenance and compatible durable state. A historical child that could adopt a portable recipe identity is refused before execution. Other unsupported contracts fail explicitly rather than falling back to the parent.

The original environment/platform references on a persisted operation remain its historical provenance. `project.execution_attempts(operation_id)` records additional attempts. Device/backend constraints saved in frozen operators remain authoritative; a change in platform observation alone does not automatically prohibit CPU-compatible resume, but software metadata matching alone cannot guarantee native checkpoint portability.

### Explicit uv-managed environments

Install `uv` separately. Managed TeAL environments live in a user-local cache, outside the Project. `plan()` previews a request; `create()` explicitly installs/validates a Python interpreter and packages under a pinned TeAL Git source, and reuses a verified matching installation.

~~~python
preview = project.environments.plan(teal_extras=["parallel"], gpu="auto")
created = project.environments.create(teal_extras=["parallel"], gpu="auto")
project.environments.set_default(created["environment_id"])
~~~

These managed installations are recorded as actual observed inventories, independently of how they were provisioned. For Torch-related extras, `gpu="auto"` prefers usable verified GPU execution but permits CPU fallback; `gpu=True` requires a working accelerator, while `gpu=False` chooses the supported CPU setup. No OS drivers, CUDA Toolkit, or scientific model weights are silently installed. The parent interpreter is not modified. An explicit full Git commit via `teal=` selects that immutable source; cache rediscovery validates the installation against its original recorded request and fingerprint, not the current parent source. For a different commit the installed version and extras are verified against the selected source.

### Portable resolved specifications

The separately supported `create_specification()` path resolves a conditional `uv.lock`-derived portable specification with an **exact Python patch, immutable TeAL source, and pinned dependency resolutions**. It currently supports **base TeAL and the lightweight parallel extra, CPU-only**. Heavy Torch/GeCo extras and CUDA/MPS/ROCm variants are not yet in the portable profile.

~~~python
resolved = project.environments.create_specification(
    teal_extras=["parallel"], gpu=False
)
project.environments.export_specification(resolved, "software-lock.json")

# In a recipient Project:
recipe = recipient.environments.import_specification("software-lock.json")
installation = recipient.environments.create_from_specification(recipe)
recipient.environments.set_default(installation["environment_id"])
~~~

Import validates and returns a recipe without installing or registering an environment. Reconstruction explicitly installs and verifies the selected resolution, returning the observed environment ID. The same recipe may result in different observed software IDs on different platforms; matching installed inventories reuse the same observed ID. Installation verifies lock-compatible installed distributions and source metadata; it does **not** prove identical wheel bytes, floating-point results, native checkpoint compatibility, or automatically transfer downloaded scientific models.

### Linked GeCo launch in a selected interpreter

A saved TeAL-linked exploratory GeCo workspace can launch with its TeAL external provider, GeCo project, and HTTP listener entirely in a **selected verified child interpreter**. The current-interpreter route remains a native GeCo server. The interpreter environment and the GeCo server's runtime `device` choice are independent.

~~~python
server = project.geco.launch(
    "coding", environment=geco_environment_id,
    device="auto", host="127.0.0.1", port=None, warmup=True,
)
print(server.url, server.execution_device)
server.close()
server.wait(timeout=10)

# A persisted finite Focus Coding task has a distinct launch route.
focus_server = project.geco.launch_focus(
    "audit", environment=geco_environment_id
)
focus_server.close()
~~~

When `environment` is omitted, the Project instance's current default is used. A child may use a different compatible TeAL or GeCo version. The launch verifies the selected child's supported protocol and actual linked workspace and database schemas before it opens the workspace. A child launch does not migrate an incompatible GeCo database. Ordinary native `project.geco.open("coding")` can perform the installed GeCo's supported forward migration; use the manager launch directly, or `project.geco.open("coding", defer_native=True).launch(environment=geco_environment_id)` to obtain a linked handle without opening or migrating the database in the parent. Direct `coder` access remains native. Child startup also verifies actual HTTP readiness; unbound interpreters, missing packages, strict unsupported devices and occupied explicit ports fail with diagnostics rather than silently falling back to the parent. Different launched servers are independently closeable. R3 does not install dependencies or certify real CUDA/MPS hardware.

**Backward compatibility:** Existing scientifically valid Project histories, frozen operators, artifacts, aliases and recoverable checkpoints retain their original scientific semantics. Unknown pre-R0 environment/platform history is not backfilled. Released portable recipe IDs, aliases and historical operation/attempt references remain inspectable; recipe IDs cannot select executors or authorize checkpoint recovery. Old resolved-lock files can still be imported. For unchanged valid observed installations the schema-2 fingerprint encoding remains stable. The unused experimental mixed-fingerprint registry version is deliberately outside this compatibility guarantee.

## What TeAL supports

TeAL currently includes:

- CSV, JSONL, Parquet, Excel, folder, TXT, and PDF ingestion;
- persistent keyed Artifacts with explicit lineage and operation provenance;
- filtering, sampling, splitting, restriction, key selection, merging, joining, aggregation, run collapsing, and primary-key restructuring;
- alias-backed reuse and safe overwrite semantics;
- corpus inspection, context retrieval, KWIC, summaries, diagnostics, and visualization;
- sparse and dense matrix analytics, including nearest neighbors, distances, row summaries, feature summaries, matrix summaries, and generic `top_features()` rankings (value, probability, frequency, lift, FREX, and custom scores);
- spaCy sentence/token decomposition with POS tags, dependencies, entities, and lexical flags;
- count matrices, TF-IDF, frozen sparse/dense feature construction, feature trimming, normalization, SVD/LSA, LDA, UMAP, Word2Vec, and ten clustering translators (including density, centroid, medoid, spectral, spherical, and probabilistic methods);
- sentence-transformer and contextual-transformer representations;
- researcher-defined and provider-backed dictionaries and lexicons;
- classical classification, reusable fitted sklearn predictors, key-aligned supervised classifier search, and external-result registration;
- coreference resolution, semantic-role labeling, and word-sense disambiguation;
- generalized-difference estimation for audited machine-coded measurements;
- GeCo integration for interactive exploration, human coding, and classifier development;
- optional OpenAI Responses API translation with durable provenance;
- versioned project, artifact, operation, operator, and standalone memos;
- the localhost-only **TeAL Project Center** for visual project inspection and memoing.

TeAL keeps corpus-scale transformations inside the project whenever possible. Small tables can still be materialized for inspection, plotting, or bounded analysis.

## Installation

Install TeAL directly from GitHub.

### With `uv`

For TeAL with GeCo human coding and exploration:

```bash
uv add "text-analysis-lab[geco] @ git+https://github.com/zacthinks/text-analysis-lab.git"
```

For TeAL with all optional features:

```bash
uv add "text-analysis-lab[all] @ git+https://github.com/zacthinks/text-analysis-lab.git"
```

For only the core dependencies:

```bash
uv add "text-analysis-lab @ git+https://github.com/zacthinks/text-analysis-lab.git"
```

### With `pip`

For TeAL with GeCo human coding and exploration:

```bash
pip install "text-analysis-lab[geco] @ git+https://github.com/zacthinks/text-analysis-lab.git"
```

For TeAL with all optional features:

```bash
pip install "text-analysis-lab[all] @ git+https://github.com/zacthinks/text-analysis-lab.git"
```

For only the core dependencies:

```bash
pip install "text-analysis-lab @ git+https://github.com/zacthinks/text-analysis-lab.git"
```

Many optional integrations are imported lazily. A minimal installation therefore remains usable, and TeAL will raise a targeted error when a requested feature needs an additional dependency. Use `[geco]` if you want TeAL's interactive exploration and human-coding workflows; use `[all]` for the broadest supported feature set.

Some integrations also require external model or data resources. For example:

```bash
python -m spacy download en_core_web_sm
python -m wn download 'oewn:2025+'
```

### GPU-enabled PyTorch

For manually provisioned environments, TeAL leaves PyTorch build selection to the environment owner and its dependency specification. Explicit `project.environments.create(..., gpu="auto" | True | False)` uses `uv` to select a supported Torch backend and verifies the actual child runtime before declaring it usable; `gpu="auto"` may fall back to CPU and `gpu=True` fails rather than silently running on CPU. This observed managed-installation path is **not** the CPU-only portable-lock path, and it does not install GPU drivers. See the [`uv` PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) for backend-specific installation considerations.

## Quick start

Suppose `documents.csv` contains a `text` column and a `group` metadata column:

```python
import text_analysis_lab as teal
from text_analysis_lab import translators as tr

project = teal.Project.create("demo.teal", name="demo")

documents = project.read_csv(
    "documents.csv",
    text_fields="text",
    metadata_fields=["group"],
    alias="documents",
)

lengths = project.translate(
    tr.TextLength({"text": ["words", "characters"]}),
    documents,
    alias="document_lengths",
)["output"]

preview = lengths.query(
    data_columns=["text"],
    metadata_columns=["group", "text_words", "text_characters"],
    metadata_mode="full",
    limit=10,
)

print(preview)
```

Artifacts are written directly into the project. Reopen the project later and recover important Artifacts by alias:

```python
project = teal.Project.open("demo.teal")
documents = project.get_artifact("documents")
```

## Core project model

A TeAL project is a graph, not a single linear pipeline.

- **Artifacts** are durable keyed objects stored in the project.
- **Stable keys**, not physical row order, align related Artifacts.
- **Lineage** records structural Artifact-to-Artifact relationships.
- **Provenance** records the operations and operators that produced Artifacts.
- **Aliases** provide stable human-readable references and support idempotent reuse on creation/operation calls.
- **Queries and analyses** can materialize ordinary in-memory results without extending the Artifact graph.

Structural operations such as `subset`, `sample`, `split`, `probability_split`, `select_keys`, `restrict`, `merge`, `join`, `set_primary_keys`, `collapse_runs`, and `aggregate` create lineage-aware Artifacts while preserving stable identity.

## Translators

Most substantive transformations are implemented as translators. A translator consumes one or more Artifacts and produces one or more new Artifacts while recording its configuration and provenance.

```python
outputs = project.translate(
    tr.SomeTranslator(...),
    documents,
    alias="result",
)

result = outputs["output"]
```

`project.translate(...)` always returns a mapping from output label to Artifact, including for single-output translators.

For fixed numeric strata, use explicit edges and labels. The output retains the prediction table's keys and owns only the new stratum data field:

```python
strata = project.translate(
    tr.NumericBinner(
        field="probability", bins=[0, .2, .4, .6, .8, 1],
        labels=[1, 2, 3, 4, 5], output_field="stratum", include_lowest=True,
    ),
    predictions, alias="five_strata",
)["output"]
audit = project.probability_sample(
    documents, n=50, strata=strata, allocation="equal", random_state=42,
)
```

The documents and predictions must have the same population keys, and each stratum must have enough cases for the requested allocation. Bins are right-closed by default; `right=False` selects left-closed intervals. Missing, infinite and out-of-range values produce null labels, which probability sampling rejects rather than silently omitting units. Labels must be unique and homogeneous scalar strings, integers, floats or booleans. Numeric inputs and edges use float64; integers not exactly representable as float64 are rejected.

Translators span preprocessing, linguistic processing, representations, statistical models, and custom operations. Browse the built-in classes by task (some appear in more than one family):

<details>
<summary>Preprocessing</summary>

- `TextFileExtractor`
- `PdfTextExtractor`
- `RegexCleaner`
- `PatternExtractor`
- `DelimiterDecomposer`
- `TextLength`
- `NumericBinner`
- `FunctionMapper`

</details>

<details>
<summary>NLP</summary>

- `SpacyTranslator`
- `CoreferenceResolver`
- `SemanticRoleLabeler`
- `SemanticRoleHeadResolver`
- `WordSenseDisambiguator`
- `SenseSelector`

</details>

<details>
<summary>Bag of Words</summary>

- `CountVectorizer`
- `ArtifactCountVectorizer`
- `TfidfTransformer`

</details>

<details>
<summary>Dictionaries</summary>

- `DictionaryTranslator`

</details>

<details>
<summary>Embeddings</summary>

- `SentenceTransformerEncoder`
- `ContextualTransformer`
- `Word2Vec`
- `EmbeddingLookup`

</details>

<details>
<summary>Matrix Utilities</summary>

- `ArgMax`
- `MatrixNormalizer`
- `MatrixRowAggregator`
- `MatrixTranspose`
- `FeatureTrimmer`
- `FeatureMatrix`
- `TfidfTransformer`

</details>

<details>
<summary>Dimensionality Reduction</summary>

- `SVD`
- `UMAP`

</details>

<details>
<summary>Topic Modeling & Latent Semantics</summary>

- `LDA`
- `SVD`

</details>

<details>
<summary>Clustering</summary>

- `KMeans`
- `MiniBatchKMeans`
- `KMedoids`
- `SphericalKMeans`
- `DBSCAN`
- `HDBSCAN`
- `OPTICS`
- `AgglomerativeClustering`
- `SpectralClustering`
- `GaussianMixture`

</details>

<details>
<summary>Classification & Prediction</summary>

- `FittedPredictor`
- `GeCoPredictor`

</details>

<details>
<summary>GeCo Integration</summary>

- `GeCoFrozenGeometry`
- `GeCoPredictor`

</details>

<details>
<summary>LLMs</summary>

- `OpenAIResponsesTranslator`

</details>

<details>
<summary>Miscellaneous</summary>

- `FunctionMapper`

</details>

Translation supports ordinary row batches, complete primary-key groups, and opt-in repeated passes over a saved input plan.

## Analyses

Analyses inspect Artifacts and return in-memory results without adding a new Artifact to the project. Use them to explore and compare results before choosing what to save.

```python
summary = documents.analysis.summarize()
```

Browse analysis methods by task (methods may appear in multiple families):

<details>
<summary>Text Exploration & Preprocessing</summary>

- `text_diagnostics`
- `kwic`

</details>

<details>
<summary>Bag of Words & Topic Interpretation</summary>

- `feature_summary`
- `top_features`

</details>

<details>
<summary>Dictionaries</summary>

- `dictionary_counts`
- `dictionary_matches`
- `polarity`
- `valence`

</details>

<details>
<summary>Embeddings & Similarity</summary>

- `cosine_similarity`
- `distance`
- `nearest_neighbors`

</details>

<details>
<summary>Matrix Utilities</summary>

- `svd_spectrum`
- `matrix_summary`
- `row_summary`
- `feature_summary`
- `top_features`
- `cosine_similarity`
- `distance`
- `nearest_neighbors`

</details>

<details>
<summary>Classification & Evaluation</summary>

- `classification`
- `ClassifierSearch`
- `FinalizedClassifier`

</details>

<details>
<summary>Statistical Estimation</summary>

- `estimate`
- `generalized_difference`
- `generalized_difference_by`

</details>

<details>
<summary>Descriptive Summaries</summary>

- `summarize`
- `crosstab`
- `matrix_summary`
- `row_summary`
- `feature_summary`

</details>

### Estimation and supported confidence intervals

`artifact.analysis.estimate()` computes exact descriptive statistics for its
recorded finite frame. With probability-audit `pi=`, direct means/totals use
Horvitz–Thompson estimation and provide design variance/standard-error
diagnostics when the sampling design is verified or explicitly asserted.
`predictions.analysis.generalized_difference(gold=labels, pi=audit_pi)`
provides model-assisted corrected means and totals. The existing finite
`known=` option also supports certainty-observed labels and grouped contrasts.
Frozen surrogate predictions and an independent probability audit are required
for the usual GD design inference. An external `design=` is the researcher's
randomization assertion, not a statistical fact inferred from inclusion weights.

**Confidence-interval support is deliberately narrower than point/SE support.**
Exact finite censuses can return point intervals. Direct finite-SRSWOR
quantiles support conservative hypergeometric rank confidence intervals
when the design is validated and both rank bounds are finite, including tied
and discrete data. An incomplete SRS rank bound is reported as an
unavailable CI, not truncated to observed values.

Direct stratified/Bernoulli sampled quantiles and all noncensus
generalized-difference quantiles return point estimates and threshold-CDF
diagnostics, but their `confidence_interval()` is unavailable. For sampled
direct/GD means and totals, GD subgroup contrasts, and opt-in IID
superpopulation means, design standard errors remain available, but automatic
Wald `confidence_interval()` and normal `p_value()` calls raise
`ValueError`. The conventional normal approximation has not met the
project's reliability requirements across skewed and influential outcomes;
this restriction does **not** invalidate the underlying point or variance
formulas. Grouped contrast tables report no sampled-data p-values.

`statistic="median"` and `statistic="quantile", quantile=.25` use left
quantiles (no midpoint interpolation). Direct probability-sample quantiles
use normalized inverse-probability weights; GD quantiles invert a projected
threshold-corrected CDF. A scalar quantile standard error may be `None`
even if the exact SRS interval exists. Noncensus GD quantile CDF pointwise
SEs are diagnostics, not quantile CI guarantees. Quantile `known=`, grouped
quantile contrasts and superpopulation quantiles are not supported.

## Shared model cache

TeAL stores reusable model data in a user-level cache rather than copying it into
each research project. For supported official spaCy models such as
`en_core_web_sm`, ordinary first use looks for a verified compatible cached
pipeline, then an installed compatible spaCy package, and finally downloads
official model data into the shared cache if needed. No Python package is
installed or upgraded by this process.

```python
from text_analysis_lab.translators import SpacyTranslator

tokens = SpacyTranslator(model="en_core_web_sm").translate("An example sentence.")
# For offline or controlled environments:
tokens = SpacyTranslator(
    model="en_core_web_sm", download_model=False
).translate("An example sentence.")
```

Set `TEAL_OFFLINE=1` to disable automatic spaCy and FastCoref downloads.
`TEAL_CACHE_DIR` selects TeAL's shared resource cache. For a nondefault
Hugging Face cache shared by Desktop and ordinary inference, configure
`HF_HUB_CACHE` in the selected interpreter/profile before preparing and
using the models. `ModelManager(hf_cache_dir=...)` selects that same cache
explicitly for management only; it does not change interpreter settings.
Explicit spaCy paths continue to work. Frozen spaCy operators require their
exact recorded model identity; no silent download or substitution occurs.

The standalone model manager works without creating a project:

```bash
teal models list
teal models info spacy:en_core_web_sm --json
teal models cache-path
teal models install spacy:en_core_web_sm --allow-download
```

The manager also supports known Hugging Face snapshots and AllenNLP SRL
resources through upstream/TeAL preparation functions, plus explicit
preview/confirmation for applicable cache removal. Only TeAL-owned data is
removed; it does not uninstall Python packages or externally managed
WordNet lexicons. `teal models list --json` and `info --json` expose a
canonical `key`. `install --json` returns `key`, `provider`,
`location`, `location_type` (a filesystem `directory` versus an `import_name`),
`source`, and provider-native `details`. JSON errors return exit code 2
and `{"ok": false, "key": "...", "error": {"category": "...",
"message": "..."}}` on stdout, with stable categories such as
`not_ready`, `missing_resource`, `unknown_resource`,
`invalid_request`, and `unsupported_operation`. Non-JSON errors remain
concise stderr text. `verify --json` reports
`ready` as `true`, `false`, or `null` (not tested); command exit 0
does not imply scientific-runtime readiness when `ready` is `null`. SRL
`prepared=true` means converted files and metadata are present, not that
the model weights were loaded successfully.
`--version` and `--digest` select a managed spaCy deletion;
`--revision` selects an exact Hugging Face revision; TeAL-owned auxiliary
cache deletion requires only the exact resource key and `--confirm`.
Python `ModelManager.install(progress=..., cancelled=...)` supports
callbacks for spaCy only; other providers reject callbacks explicitly rather
than silently ignoring them. Installing a missing HF/SRL resource requires
the optional provider dependencies and an allowed download; offline failures
are reported without installing Python packages or modifying projects.
Resource use and redistribution remain subject to upstream licenses.

### Optional real-provider acceptance

Real FastCoref, WSL reader, and AllenNLP SRL loading requires substantial
downloads and CPU/RAM time, so it is **not part of regular pytest or push/PR CI**.
Run the separate GitHub Actions workflow **Model Manager real-provider acceptance
(manual)** with *Run workflow* on the model-manager branch when needed.
Select `cross_profile` only if the second compatible environment is required.

This workflow first downloads real model data via `ModelManager`, then uses the
same shared cache with network access disabled to exercise inference and the
existing real TeAL translator integration test. The optional second profile
repeats provider inference without redownloading the models. A passing ordinary
test suite alone is not evidence that these expensive provider checks passed.

## Project Center

The Project Center provides a visual interface to the same TeAL project used from Python. It supports project graph inspection, lineage/provenance views, artifact previews, storage inspection, and versioned memos for projects, artifacts, operations, and operators.

Launch it from Python:

```python
project.launch_project_center()
```

or from the command line:

```bash
teal gui path/to/project
```

## GeCo integration

TeAL can create linked [GeCo](https://github.com/zacthinks/GeCo) workspaces for interactive exploration, qualitative coding, classifier development, and finite human-labeling tasks. Stable TeAL keys are preserved across the boundary so human judgments and frozen predictors can return to the TeAL project.

An exploratory workspace can combine documents with one or more geometries and projections:

```python
geco = project.geco.create(
    "coding",
    documents=documents,
    text_field="text",
    geometry=tfidf,
    projections={"umap": umap},
)

geco.launch()
```

You can also launch an existing linked workspace directly from the command line:

```bash
uv run teal geco path/to/teal-project
```

When the TeAL project contains more than one linked GeCo workspace, select one by name:

```bash
uv run teal geco path/to/teal-project coding
```

The command automatically starts the appropriate GeCo interface, including Focus Coding
for linked focus-coder workspaces. It does not create a workspace.

Recent GeCo versions normally prepare heavy numerical libraries at launch, including a
small disposable 2D cosine UMAP warm-up to avoid first-use JIT delays in View creation.
This runs before the browser opens; no project data is changed. To launch faster
without this optional preparation, use:

```bash
uv run teal geco path/to/teal-project coding --no-warmup
```

The flag is passed to a compatible GeCo standard launch. Focus Coding has
no UMAP preparation and retains its existing launch behavior.

Selected human codes and fitted classifiers or committees can be exported back into TeAL:

```python
labels = geco.export_codes("code name")
refs = geco.predictors()
ref = next(r for r in refs if r.kind == "committee" and r.name == "my committee")
predictor = geco.export_predictor(ref)

# Supply matching, key-aligned artifacts in the frozen source order.
output = project.translate(predictor, [lexical_artifact, dense_artifact], batch_size=256)["output"]
```

This example assumes a fitted two-source committee and corresponding artifacts. For a standalone classifier, select its classifier reference or use `geco.export_classifier("classifier_name")`. Export never trains; explicitly choose `allow_stale=True` for a valid retained stale procedure.

The frozen `GeCoPredictor` executes a binary probability classifier or an ordered committee of fitted probability classifiers. A committee can combine member probabilities using a supported fixed arithmetic rule or a fitted estimator exposing `predict_proba` and `classes_`. Neutral v1 exports may declare `aggregation_kind` (`single`, `arithmetic`, or `estimator`); for estimator aggregation, the algorithm identifier is provenance, not a TeAL execution choice. Member source routing, positive classes and the frozen threshold are preserved. TeAL does not train the members or the aggregator. With GeCo 0.16.0 this supports individual random forests, arithmetic committees, and logistic or decision tree stacking through the same translator. Valid zero-row translator inputs preserve output schema without invoking estimators; malformed inputs and assets still fail validation. Legacy v1 single, arithmetic and logistic-stacking exports remain readable; older TeAL builds may reject new aggregation identifiers. Fitted assets require a compatible Python/estimator environment, not arbitrary cross-version pickle compatibility.

For a linked GeCo workspace with the version-1 frozen geometry export API, replay a retained geometry on new keyed text without fitting:

```python
frozen = workspace.export_geometry("count")
features = project.translate(frozen, new_documents, alias="confirmatory_count")["output"]
# Supply the resulting matrices to a frozen predictor in its source_specs order.
```

The linked text field is used for new inputs. Local fitted geometry state is retained as a trusted joblib asset; external TeAL geometries require the owning project and a supported frozen text-to-matrix Pipeline. Historical sentence encoders without a verified immutable fitted model revision cannot be exported; no replacement model is selected. Local replay defaults to CPU, and compatible pinned sentence encoders accept an explicit execution device. Cross-interpreter delegation of this translator is not supported by the existing secondary execution pilot.


For finite human-labeling tasks, TeAL can create a focused coding workspace with `project.geco.create_focus(...)`.

## External results

Analyses performed outside TeAL can still be registered as project Artifacts.

Use `Project.from_keyed_frame(...)` when external measurements attach new columns to an existing key universe. Use `Project.register_external(...)` when you need more explicit control over provenance and structural basis.

## Portable software-environment locks

A TeAL Project can freeze a **software specification** and share it without
requiring collaborators to reproduce its host operating system, device, drivers,
or local virtual-environment paths. A recipe digest identifies the frozen
resolution, not an executor. The Project records only actual observed installations
for new environment identities and retains the actual execution platform separately.

```python
# On the originating computer, from a clean, committed TeAL Git checkout:
locked = project.environments.create_specification(
    teal_extras=["parallel"], gpu=False,
)
project.environments.export_specification(locked, "teal-software-lock.json")

# On the receiving computer, with access to the locked TeAL source:
recipe = project.environments.import_specification("teal-software-lock.json")
local = project.environments.create_from_specification(recipe)
project.environments.set_default(local["environment_id"])
```

`import_specification()` validates and returns a recipe **without
installing packages, executing downloaded code or registering an environment**. Reconstruction is a separate
explicit operation: `create_from_specification()` uses a frozen `uv.lock`,
verifies the exact Python patch and immutable TeAL Git origin, compares installed
package metadata to the applicable locked resolution, and binds a verified
host-local interpreter for R1 delegation. A reopened Project can rediscover a
verified installation without reinstalling it. Local cache paths do not enter
the shared specification or Project registry.

The initial profile supports base TeAL and the `parallel` extra under a
CPU-only policy. Unsupported extras, GPU backends, unpinned sources and
unresolved platform variants fail rather than being substituted silently.
A successful frozen installation is **not** a promise of bit-identical
scientific results, locally rebuilt wheel bytes or cross-accelerator numerical
equivalence. Scientific model weights and other external resources remain under
their own provenance contracts. The older
`project.environments.create(..., gpu="auto")` continues to create verified
observed installations; GPU provisioning remains independent of the legacy CPU-only lock profile.

### Apple Silicon MPS linked-workspace example

On a Mac with Apple Silicon, a PyTorch build supporting MPS, and a clean committed TeAL checkout, create or reopen your TeAL Project and first save a linked GeCo exploratory workspace (for example, `project.geco.create("coding", documents=documents, text_field="text")`). Install `uv` on the Mac before provisioning an environment. The managed environment is separate from the interpreter running the notebook.

```python
# Requires the Project and its saved "coding" linked workspace.
mps = project.environments.create(
    name="MPS",
    teal_extras=["geco"],
    gpu=True,  # require successful accelerator execution, never silently use CPU
)
server = project.geco.launch(
    "coding",
    environment="MPS",
    device="mps",  # fix this GeCo session to Apple's MPS backend
)
print(server.url)
# After using the browser:
server.close()
server.wait(timeout=10)
```

The name `MPS` is a convenient project-local alias, not an accelerator setting by itself. `gpu=True` validates usable acceleration during provisioning, while `device="mps"` explicitly requires the GeCo server to use MPS at launch. On systems without working MPS, the explicit MPS request fails; do not treat a CUDA-capable installation as proof of MPS capability. A CPU-compatible GeCo launch can instead use `device="cpu"`. For automatic selection, use `device="auto"`.

## Named environments and external dependency files

Names are project-local aliases: they do not affect immutable software
fingerprints, historical recipe records, operation history or execution-platform
provenance. **Every registered environment has a persisted name**, including
the opening interpreter and historical environments opened from older Projects.
Without an explicit name, TeAL generates `env-` plus the first eight hexadecimal
characters of the immutable fingerprint, extending the prefix on collisions.
Generated names are selectable and renameable, not temporary display labels.
Names are unique ignoring case; the `env_` (immutable IDs) and `env-`
(automatic names) prefixes are reserved. Explicit names take precedence and
replace auto-generated names; renaming an automatic name does not recreate it.
One installed identity may have multiple researcher-assigned names.

```python
gpu = project.environments.create(
    name="GPU", teal_extras=["geco"], gpu=True,
)
project.environments.get("gpu")  # same immutable ID as gpu["environment_id"]
project.environments.set_default("GPU")  # only for this open Project instance
project.environments.rename("GPU", "NVIDIA GPU")

# Omitting the name generates and persists a selectable fingerprint alias.
other = project.environments.create(gpu=False)
other["name"]  # e.g., "env-a83f12c9"
project.environments.get(other["name"])
project.environments.rename(other["name"], "CPU")
```

External dependency files can also be used directly:

```python
preview = project.environments.plan_from_file("uv.lock")
experiment = project.environments.create_from_file(
    "uv.lock", name="Experiment",
)
legacy = project.environments.create_from_file(
    "requirements.txt", name="Legacy",
)
# Optional exact Python version when a specific interpreter is wanted:
pinned = project.environments.create_from_file(
    "requirements.txt", name="Pinned", python="3.11.15",
)
```

This install path uses `uv` and the same user-level environment cache, but
**never adds or requires TeAL/GeCo**. It supports standalone requirements and
`pip freeze` inventories, including ordinary package pins and index options,
and standalone `uv.lock` files, even when copied out of an unrelated
project with no accompanying `pyproject.toml`. TeAL generates minimal temporary
project metadata from the lock's root package and uses `uv sync --frozen` to
install the recorded runtime dependency graph without re-resolving it.
An explicit `python` must be an exact patch version and must satisfy any
lockfile Python constraint. When omitted, uv selects an available compatible
Python. Requirements files may contain ranges; uv resolves those as supplied.
A standalone lock must identify one project root. Workspace/local dependencies
that require unavailable source files fail clearly rather than being guessed;
recursive requirements and relative/editable references likewise require
self-contained inputs. External projects are not installed themselves
(`--no-install-project`). Named creation checks the project-local alias before any installation.
If a case-insensitive name already exists, TeAL emits a `UserWarning` and
returns that registered environment immediately, even if the newly supplied
installation options or dependency file differ. No dependency resolution or
new environment creation happens. Use a different name to create a new
environment, or `project.environments.rename(old, new)` to rename one.
Unnamed creation continues to provision or reuse by the underlying request.
The original supplied file bytes are retained in
the user-level cache and their content hashes, plus the actual installed
distribution identity, are recorded in the Project's SQLite catalog. No
physical virtual environment or executable path is stored in the Project.

Export current or historical installed software as a reconstruction recipe:

```python
lock = project.environments.export("current-recipe")
pins = project.environments.export(
    "historical-recipe", environment="Experiment", format="requirements",
)
restored = project.environments.create_from_file(lock, name="Reconstructed")
```

The export destination is a new directory; the returned path is the dependency
file. Omit `environment` to observe the actual current interpreter, not the
session's selected default; a name or immutable observed ID selects a historical
inventory even without its interpreter. Formats are `uv.lock` (default),
`requirements`, and `pip-freeze`. Keep the companion `environment.json`
beside the dependency file: it binds the exact file bytes to the Python patch,
implementation and, for generated recipes, package pins and immutable sources.
Import checks it before installation and checks the installed packages before
publishing readiness. A standalone dependency file without a companion is
still supported. An explicit Python request conflicting with the companion fails.

Retained locks are preferred when their source evidence is available: original
bytes from a re-verified external installation, original bytes matching a
historical source digest, or a losslessly reserialized older structured lock.
The companion labels the relationship. If no retained recipe is available,
uv resolves known pins into a new lock; a generated lock is not the original
environment or a guarantee of universal portability. Local/editable installs,
ambiguous duplicate inventories, unsafe URLs and missing immutable source
references fail rather than silently substituting an index package. For an
observed Git/archive install whose source URL was not retained, pass
`sources={"package-name": "https://public.example/package"}` with an explicit
trusted public URL; the retained commit or archive SHA256 constrains the recipe.
No credentials, private/local origins, or host paths are copied from observed
metadata. Ordinary index metadata does not prove the original index or wheel
bytes; private sources must be supplied through appropriate installer access
and unsupported lock URLs fail explicitly. Some exact installed inventories
cannot be expressed as a portable lock, including incompatible platform wheels;
there is no automatic relaxed re-resolution. Legacy specification APIs remain
recipe-by-value interfaces, not executor registration.

External dependency files are installation recipes, including `uv.lock`.
Only the resulting verified installed inventory is registered. Cache reuse revalidates the source
hashes, package inventory and `uv pip check`. Environment installation can
succeed without TeAL, but requesting a TeAL translation or GeCo launch in
such an interpreter fails through normal execution compatibility checks,
without running the work in the opening interpreter.

## Release compatibility and reproducibility

TeAL's `geco` extra installs the optional GeCo integration; GeCo's standard install now includes its embedding software (no `geometric-coder[all]` extra). The TeAL development `uv` source override follows GeCo's `main` branch, so it must not be mistaken for an immutable release dependency lock. Use GeCo 0.16.0 for authoring decision tree committees and new frozen exports. Legacy predictor replay remains supported; the development source override does not guarantee the same dependency resolution as a released installation.

A portable TeAL software lock currently covers CPU base/parallel environments only, not a GeCo/PyTorch/MPS/CUDA installation. Hardware drivers and external model weights must be provisioned and verified on the receiving machine. Managed environments and installations from dependency files are recorded as observed software inventories, regardless of their recipe.

## Development and testing

To contribute or run the test suite:

```bash
git clone https://github.com/zacthinks/text-analysis-lab.git
cd text-analysis-lab
uv sync --all-extras
uv run ruff check .
uv run pytest -q -rs
```

For release history and version-specific changes, see the [changelog](CHANGELOG.md).

## License

TeAL is released under the MIT License. See [LICENSE](LICENSE).

Third-party models, datasets, lexicons, and external integrations may have their own licenses and usage restrictions; those terms apply independently of TeAL's MIT license.
