# Changelog

All notable changes to cat-cog will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - Unreleased

### Changed
- **`cerad_drawn_score()` now scores with the CADAS rubrics** (the checks and rules the fine-tuned
  CircleScore, PentagonScore and the diamond/rectangles/cube label guides use): rubric-exact yes/no checks,
  dependency gating, and the manual's points (circle 0-2, diamond 0-3, rectangles 0-2, cube 0-4).
  Output columns changed: `score`, `score_max`, `<point>_point`, `<check>`, `<check>_earned`.
  The old categories had rectangles scored on overlap/resemblance only (the four-sides point was ignored)
  and diamond/cube points that did not follow the manual. `rubric="legacy"` keeps the old behaviour.

### Added
- **`saturation=True` in `cerad_drawn_score()`** (also `cerad_triage()`): scores each drawing in three passes
  that vary only non-substantive things (check order, yes/no polarity, a mirrored image) and sorts drawings into
  `clear` (passes agree; set aside with the consensus score) and `review` (they disagree), with no labelled set.
  Adds `score`, `consensus_score`, `score_min`/`score_max`, `review_reason`, `<check>_prob`, per-pass answers;
  `labels=` flags clear drawings whose consensus contradicts an existing label (`label_conflict`). Optional
  `borderline` pass; per-pass results saved and reused with `save_directory`. CADAS circle check: 12% sent to
  review; 36 of the 41 labels the rater later changed flagged.
- `shape="pentagons"` in `cerad_drawn_score()`: the overlapping-pentagons item scored by an API model on the
  0-2 scale of `machine_pent_012`, plus `score_binary` (the form's single point).
- `section=` ('copy'/'recall') and `context=` for photos showing both sections or needing extra instructions.
- `cube_strict=` (traditional vs feature-based cube scoring).
- `score_checks()` and `RUBRICS` exported, so the rules can be applied to labels from any source.
- `api_key` is optional: `model_source="claude-agent"` (Claude login) or `"codex-agent"` (ChatGPT login) run
  through cat-claws without a key, like catstack's other classify functions.
- Validated on CADAS photos (README table): rectangles 90% exact vs truth labels (held out), pentagons 73% (same
  as PentagonScore), circle 72% vs Chris's labels (held out; CircleScore 84.6%); diamond and cube only checked against interviewer scores.
- `crop_fn=` in `cerad_drawn_score()`: bring your own cropper. A callable takes an image path and returns the
  cropped image's path, or None for "no drawing" (scored 0, not sent to the model); crops are scored through
  catstack as before. Output adds `cropped` and `crop_path`. Helpers in `catcog.crop_hook`.
- Documented that images are assumed to be crops of the single figure: whole photos work but less accurately,
  and all validation numbers come from crops (CADAS crops with its own croppers, not yet public).
- **`pentagon_score()`**: scores photographs of the overlapping-pentagons copy
  item with PentagonScore v2.0, a fine-tuned DINOv2 model with six binary heads.
  Returns a 0/1 `score`, the two criteria it is built from, a `pass_probability`
  for ordering a review queue, and the per-check points. Runs locally; no LLM
  or API key.
- **`vision` optional extra** (`pip install "cat-cog[vision]"`): torch,
  transformers, safetensors, huggingface_hub, pillow and numpy. The LLM-based
  scorers do not need it.
- Weights are downloaded from the Hugging Face Hub (`CatLLM/pentagon-score`,
  private for now) or loaded from a folder with `local_dir=`.

## [0.2.1]

### Changed
- Bumped the `cat-stack` floor to 1.6.3.

---

## [0.2.0] - 2026-05-11

### Changed
- **Canonical import name normalized to `catcog`** (no separator), matching
  the rest of the cat-* family. The previous name `cat_cog` continues to work
  as a backward-compatible alias; both forms resolve to the same module
  object. Existing code does not need to change.
- **Source directory** renamed from `src/cat_cog/` to `src/catcog/`. Alias
  ships as `src/cat_cog/__init__.py`.
- **Internal imports** of `cat_stack` rewritten to `catstack`. Now requires
  `cat-stack>=1.0.19`.

---

## [0.1.0] - Initial release

- CERAD constructional praxis scoring (`cerad`, `cerad_drawn_score`) for
  visual cognitive-assessment drawings.
