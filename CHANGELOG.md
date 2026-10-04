# Changelog

All notable changes to cat-cog will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - Unreleased

### Added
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
