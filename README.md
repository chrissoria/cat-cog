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

## CERAD Constructional Praxis Scoring

Score hand-drawn shapes (circle, diamond, overlapping rectangles, cube) using LLM vision models. The function sends images to the LLM, classifies drawing features, then applies CERAD scoring rules.

```python
from catcog import cerad_drawn_score

# Score circle drawings (max score: 2)
results = cerad_drawn_score(
    shape="circle",
    image_input="./circle_drawings/",
    api_key=OPENAI_KEY,
    user_model="gpt-4o",
)
print(results[["image_file", "score"]])
```

### Supported shapes

| Shape | Max Score | Features Assessed |
|-------|-----------|-------------------|
| circle | 2 | Closure, circularity |
| diamond | 3 | 4 sides, equal sides, resemblance |
| rectangles | 2 | Overlap, crossing pattern |
| cube | 4 | Front face, internal lines, parallel faces, 3D quality |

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
