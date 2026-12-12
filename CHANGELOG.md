# Changelog

## Unreleased

- `review_count`: previously counted only rows with non-null ratings in a first-250,000-row prefix; now counts every valid JSON review for a sampled business's complete history. The minimum-review filter uses that complete count so selection no longer depends on file ordering.
- `average_rating` and rating proportions: previously accepted any non-null rating and included invalid values in their denominator; now use finite integer ratings from 1 through 5 only. Added population `rating_std` to describe rating spread.
- Rating proportions: previously kept five ratios that sum to one; now omits `one_star_ratio` from the model feature schema to remove exact linear redundancy.
- `reviewer_diversity`: previously divided unique reviewers by rating-bearing rows; now divides distinct non-empty reviewer IDs by all non-empty reviewer ID observations. `unique_reviewers` remains a distinct count.
- `average_text_length`: continues to use non-empty text, and now text coverage is exposed separately so missing text is not mistaken for no text activity.
- `max_daily_ratio`: previously divided the busiest valid timestamp day's count by rating-bearing reviews and could fail on malformed timestamps; now divides by valid timestamps only and safely ignores invalid times. Added `timestamp_coverage`.
- Added `reviewer_id_coverage` and `text_coverage`; all coverage values are relative to the complete business review count.
- `semantic_similarity` and `high_similarity_ratio`: previously encoded all texts and built the full quadratic pairwise matrix; now use at most 100 deterministic text samples and 1,000 deterministic distinct pairs, with batched normalized embeddings and recorded sample/pair counts. A stable business-ID hash combines with seed 42 to vary sampling by business. The 0.80 threshold remains experimental.
- Sampling: previously used the first 250,000 records, which could include partial histories; now uses deterministic reservoir sampling over eligible businesses, then retrieves all their reviews through a disk-backed SQLite pass.
- Model: removed `StandardScaler`; uses consistent numeric coercion and zero filling, a business-row train/test split, and a saved model bundle. The decision threshold is the training score's 5th percentile, explicitly treated as a review-budget policy.
- Added seed-based ranking stability and controlled injected-pattern evaluation. These report ranking consistency and synthetic behavior only, not fraud detection accuracy.
- Renamed the prior numeric-column perturbations as feature-space sensitivity scenarios and moved future output to `feature_space_sensitivity_results.csv`; their transformations remain unchanged.
- Added a separate review-level synthetic evaluator for clustered timestamp bursts, paraphrased similar texts processed through the existing Sentence Transformer and feature extractor, and deterministic reviewer-ID concentration. It uses the stored held-out split and training threshold, streams reviews through temporary SQLite storage, keeps controls unchanged, reports percentage-point flag-rate changes, and refuses to overwrite its output.
- Evaluation output is now flushed to a same-directory temporary file and atomically published without overwriting an existing result. Feature builds record CSV/source digests and build parameters; model bundles record feature digests and split business IDs for artifact validation. Legacy artifacts receive deterministic split/training-matrix checks with a warning about unverifiable provenance.
- Burst transformations now explicitly use no random seed, and reviewer concentration only reassigns valid reviewer IDs while preserving missing IDs.
- Added focused deterministic tests for review transformations, feature recalculation, unchanged controls, fixed-threshold scoring, and scenario reporting.
- Analyzer/API: artifacts load during FastAPI lifespan; added health and top-ranked endpoints, typed responses, 404 for unknown businesses, 503 when artifacts cannot load, and training-population percentile descriptions that do not claim feature causality.
- Streamlit: API URL is configurable, business IDs are URL encoded, and the UI displays the top list, statistical comparisons, score explanation, and neutral disclaimer.
- Added a streaming JSONL audit, focused fixture tests, pinned runtime/test requirements, and lightweight CI. README now documents commands and methodological limits without inventing results.
