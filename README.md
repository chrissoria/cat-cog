# cat-cog

**Cognitive assessment and visual scoring powered by LLMs and fine-tuned vision models.**

`cat-cog` provides LLM-powered evaluation of hand-drawn images for neuropsychological testing. It builds on [cat-stack](https://github.com/chrissoria/cat-stack), the shared classification engine for the [CatLLM](https://github.com/chrissoria/cat-llm) ecosystem.

## Installation

```bash
pip install cat-cog
```

This automatically installs `cat-stack` (the LLM classification engine).

To use the local vision models (`pentagon_score`), install the optional extra:

```bash
pip install "cat-cog[vision]"
```

## CERAD Constructional Praxis and Pentagon Scoring (API models)

Score hand-drawn figures (circle, diamond, overlapping rectangles, cube, overlapping pentagons) with an
API vision model. The model answers a fixed set of yes/no checks per figure; the scoring rules then turn the
checks into the item's points. The checks and rules are the ones the CADAS fine-tuned models were trained on,
so an API model and a trained model give the same columns on the same scale.

```python
from catcog import cerad_drawn_score

results = cerad_drawn_score(
    shape="rectangles",
    image_input="./rectangle_photos/",   # full photos or crops
    api_key=OPENAI_KEY,
    user_model="gpt-4o",
    section="recall",                    # optional: 'copy' or 'recall' for sheets showing both
)
print(results[["image_file", "score", "four_sides_point", "overlap_point"]])
```

### Supported figures

| Figure | Scale | Points (each check must also pass the checks it depends on) |
|--------|-------|------|
| circle | 0-2 | +1 closed (gap no wider than 1/8"), +1 circular (not circular if noticeably oval, about 1.2:1 or more, teardrop, flattened or angular) |
| diamond | 0-3 | +1 four sides, +1 closed, +1 sides about equal (each judged on its own) |
| rectangles | 0-2 | +1 two separate shapes and both four-sided, +1 overlap like the original |
| cube | 0-4 | +1 three-dimensional, +1 front face, +1 three internal lines, +1 opposite sides parallel |
| pentagons | 0-2 | +1 two shapes and both five-sided, +1 overlapping with a four-sided crossing; `score_binary` = 1 only at 2 |

Rectangles follow a strict reading of "both rectangles have four sides": a shape built from lines borrowed
from the other, one shape inside the other, a shape drawn behind the other with hidden lines left out, or a
drawing too messy to pick out two shapes does not earn the point. Cube: `cube_strict=True` (default) gives
the front-face and internal-lines points only to a three-dimensional figure; `cube_strict=False` judges them
on any attempt. Parallel sides always need a three-dimensional figure.

Each row has `score`, `score_max`, one `<point>_point` column per point, every check's model answer and its
gated value (`<check>_earned`). `RUBRICS` holds every check's wording and dependencies; `score_checks()` applies
the rules to 0/1 labels from any source (a human sheet or a trained model). `rubric="legacy"` runs the pre-0.3
categories and scoring.

API scores are model judgments, not validated scores: check them against human labels on your own photos
before using them. CADAS check (2026-12-11, `claude-sonnet-5-5` through a Claude login, `model_source="claude-agent"`,
on crops):

| Figure | Reference | Exact (within 1) | Trained CADAS model, same reference |
|---|---|---|---|
| rectangles | Ty's truth labels, 60 held-out photos | 90% (95%) | no trained model yet |
| pentagons | Ty's re-scoring sheet, 30 held-out photos | 73% (97%) | 73% (PentagonScore-crop) |
| circle | Chris's labels, 54 photos not used in tuning | 72% (100%); 74% reweighted to the natural mix | 84.6% on its own held-out set (CircleScore-crop) |
| diamond | interviewer field scores only, 32 photos | 28% (75%) | none |
| cube | interviewer field scores only, 25 DR photos | 44% (88%) | none |

The diamond and cube have no careful human labels yet, so their rubrics are not validated; against the
interviewers the API model is more lenient on the diamond.

### Using with multiple models

All `catstack.classify()` parameters are available via `**kwargs`:

```python
results = cerad_drawn_score(
    shape="cube",
    image_input="./cube_drawings/",
    api_key=OPENAI_KEY,
    models=[
        ("gpt-4o", "openai", OPENAI_KEY),
        ("claude-sonnet-4-20250514", "anthropic", ANTHROPIC_KEY),
    ],
)
```

## Overlapping-Pentagons Scoring (PentagonScore)

Score photographs of the overlapping-pentagons copy item with a fine-tuned vision model. No LLM or API key is involved: the weights are downloaded once from the Hugging Face Hub and run on your machine, so no picture leaves it.

```python
from catcog import pentagon_score

results = pentagon_score("./pentagon_photos/")
print(results[["image_file", "score", "criterion_a", "criterion_b", "pass_probability"]])
```

One point is awarded when the participant draws (a) two five-sided figures that overlap and (b) the crossing creates a four-sided figure.

| Column | Values | Meaning |
|--------|--------|---------|
| `score` | 0/1 | 1 only when both criteria are met |
| `criterion_a` | 0/1 | Two shapes, overlapping, both five-sided |
| `criterion_b` | 0/1 | The shapes overlap and the crossing is four-sided |
| `pass_probability` | 0-1 | Joint confidence; use it to order drawings for human review |
| `<check>_point` | 0/1 | The five finer checks: `two_shapes`, `overlapping`, `center_four`, `5_sides_left`, `5_sides_right` |

The model repository ([CatLLM/pentagon-score](https://huggingface.co/CatLLM/pentagon-score)) is private for now. Request access, then sign in with `hf auth login` or pass `token=`. To run from a copy on disk, pass `local_dir=` pointing at a folder with `model.safetensors` and `config.json`.

### What to expect

PentagonScore is a first-pass scorer. On 918 drawings it was never trained or tuned on, it agreed with a separate human rescoring on 82% of drawings (87% on Dominican Republic pages, 78% on Cuba pages); interviewers' own field scores agreed with the same rescoring on 84%.

- About one drawing in six is scored differently from a careful human; review borderline drawings.
- It scores the page as a whole, not the best of several attempts.
- It sees only the central square of each photo, so a small drawing near the edge of the frame may be missed.
- It cannot tell that a participant refused or was unable to draw; score only attempted drawings.

## Future

- Fine-tuned vision models for the CERAD shapes (circle, cube)
- Additional cognitive screening instruments (clock drawing tests, etc.)

## Ecosystem

| Package | Domain |
|---------|--------|
| **cat-stack** | General-purpose classification engine (base) |
| **cat-cog** | Cognitive assessment & visual scoring (this package) |
| **cat-survey** | Survey response classification |
| **cat-vader** | Social media text |
| **cat-ademic** | Academic papers & PDFs |
| **cat-pol** | Political text |

## License

GPL-3.0-or-later
