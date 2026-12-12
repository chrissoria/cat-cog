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
    image_input="./rectangle_crops/",    # crops of the figure (see "Crops, not whole photos")
    api_key=OPENAI_KEY,
    user_model="gpt-4o",
    section="recall",                    # optional: 'copy' or 'recall' for sheets showing both
)
print(results[["image_file", "score", "four_sides_point", "overlap_point"]])
```

### Supported figures

| Figure | Scale | Points (each check must also pass the checks it depends on) |
|--------|-------|------|
| circle | 0-2 | +1 closed (gap no wider than 1/8"), +1 circular (lenient: not circular only if clearly elongated, about 1.3:1 or more, teardrop/pointed, or angular with distinct corners) |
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
before using them. CADAS check (2026-12-11/12, `claude-sonnet-5-5` through a Claude login, `model_source="claude-agent"`,
on crops):

| Figure | Reference | Exact (within 1) | Trained CADAS model, same reference |
|---|---|---|---|
| rectangles | Ty's truth labels, 60 held-out photos | 90% (95%) | no trained model yet |
| pentagons | Ty's re-scoring sheet, 30 held-out photos | 73% (97%) | 73% (PentagonScore-crop) |
| circle | Chris's labels revised under the lenient rule, 68 held-out photos (cropped by CircleCrop) | 94.1% (100%); 90.1% on all 274 labelled photos | 94.9% (CircleScore-crop with a 0.80 not-circular cut) |
| diamond | interviewer field scores only, 32 photos | 28% (75%) | none |
| cube | interviewer field scores only, 25 DR photos | 44% (88%) | none |

The diamond and cube have no careful human labels yet, so their rubrics are not validated; against the
interviewers the API model is more lenient on the diamond.

### Crops, not whole photos

Each image is assumed to be a crop of the single figure being scored. Whole photos work, but less accurately:
a photo may also hold the printed reference figure, the other figures, a whole test sheet or a hand, and every
validation number above comes from crops. CADAS crops its photos with its own trained croppers (detectors that
find the participant's drawing and never the printed figure), which are not yet public.

To crop on the fly with a cropper of your own, pass `crop_fn`: a function that takes an image path and returns
the path of the cropped image, or `None` when the image holds no drawing of the figure. Crops are scored; an
image with `None` scores 0 and is not sent to the model. The output adds `cropped` (1/0) and `crop_path`.

```python
def my_cropper(path):
    ...                       # your detector: save the crop and return its path, or return None
    return crop_path

results = cerad_drawn_score("circle", "./circle_photos/", api_key=OPENAI_KEY, crop_fn=my_cropper)
```

### Saturation: find the drawings that need a human

`saturation=True` scores every drawing three times, varying only things that should not change the score, and
sorts the drawings by whether the passes agree. It needs no labelled set. It is the image version of cat-stack's
saturation prompting: in that work, one prompt resent leaves most wrong answers unanimous, while varied wording
and category order split them, and split answers hold most of the errors.

| pass | what varies |
|---|---|
| `affirm` | the checks as written, in rubric order |
| `negate` | each check asked as a failure ("does the drawing FAIL ...?"), in reverse order |
| `mirror` | the checks as written, in a shuffled order, on the image flipped left to right |

Mirroring changes nothing the rubrics score (shape, closure, sides, crossing; left/right checks are symmetric).

```python
res = cerad_drawn_score("circle", "./circle_crops/", model_source="claude-agent",
                        user_model="claude-sonnet-5-5", saturation=True,
                        labels=my_scores)            # optional: an existing score per file name
review = res[res.triage == "review"]                 # the passes disagree: look at these
clear = res[res.triage == "clear"]                   # all passes agree: set aside
conflicts = res[res.label_conflict == 1]             # clear, but your label says otherwise
```

Each row has `triage` ('clear' / 'review' / 'error'), `score` (the consensus when clear, else the median pass
score), `consensus_score`, `score_min` / `score_max`, `review_reason` (which checks the passes split on),
`<check>_prob` (share of passes answering yes), each pass's score and answers, and with `labels`, `label` and
`label_conflict`. `saturation_passes=("affirm", "negate", "mirror", "borderline")` adds a pass that offers an
explicit "borderline" answer per check; it catches more but changes the task, so it is off by default. With
`save_directory`, each pass is saved as it finishes and reused if the run is interrupted. `cerad_triage()` is
the same function under its own name.

CADAS check (2026-12-12, circle, 274 labelled crops, `claude-sonnet-5-5`), against Chris's labels before and
after he reviewed his circularity calls under one written rule (41 of his labels changed):

| passes | sent to review | clear drawings matching the revised labels | of the 41 labels Chris later changed, flagged (review or label conflict) | single-run errors that land in review |
|---|---|---|---|---|
| affirm + negate + mirror (default) | 34 (12%) | 92.9% | 36 (88%) | 15 of 32 |
| affirm + negate + borderline | 84 (31%) | 96.8% | 39 (95%) | 26 of 32 |
| affirm + mirror (two passes) | 24 (9%) | 92.0% | 35 (85%) | 12 of 32 |

Given his original labels, the default would have flagged 36 of the 41 labels Chris later changed: 6 sent to
review and 30 as clear drawings whose consensus contradicted his label (and matched his revision). What the
method cannot see is an error every pass shares: of the 17 clear drawings that disagree with the revised labels,
8 are whole pages where the participant copied the diamond and the model read the shape as a circle attempt (a
cropper finds no circle there, so with crops these score 0), and 9 are ovals on the circular/not-circular line
where the model is consistently stricter or more lenient than Chris.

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
