"""
Three-pass triage for drawn-figure scores: find the drawings that need a human, without a labelled set.

Each pass asks the same rubric checks (RUBRICS in cerad.py) through a different framing and a different
check order, the two sources of variation that split model errors best in the saturation and prompt-ensemble
work (one prompt resent leaves most wrong answers unanimous; varied wording and order split them):

    1. "affirm"      the checks as written, in rubric order: does the drawing meet each one?
    2. "negate"      the same checks as failures, in reverse order: does the drawing FAIL each one?
    3. "mirror"      the checks as written, in a shuffled order, on the image flipped left to right

All three vary only things that should not matter to the score (order, polarity, a mirror image), so a stable
drawing gets the same score every time and an unstable one shows itself. Optional fourth pass, "borderline":
per check "clearly meets" or "borderline" (neither = clearly fails). It changes the task (it offers an unsure
answer), so it is off by default.

Each pass is scored with the figure's own rules (score_checks). A drawing is CLEAR when all passes give
the same score (and, if the borderline pass runs, it calls no check borderline that could change it); it is set aside with that score.
Anything else goes to REVIEW, with the score range and the checks the passes split on. Unanimous ensemble
cells are rarely wrong and split cells hold most errors (llm_ensemble_paper, saturation_classification), so
the review list is where a scorer's time pays off.

With `labels` (an existing human or model score per image), CLEAR drawings whose consensus differs from the
label are listed as `label_conflict`: the place where the label, not the model, is likely inconsistent.
"""
import os
import random
from pathlib import Path

from .cerad import RUBRICS, _describe, _resolve_shape, score_checks

PASSES = ("affirm", "negate", "mirror")
ALL_PASSES = ("affirm", "negate", "mirror", "borderline")


def _strip(question):
    return question[0].lower() + question[1:] if question else question


def _pass_categories(spec, kind, seed):
    """Categories for one pass and how to read them back: list of (category text, check, role)."""
    checks = list(spec["checks"])
    cats = []
    if kind == "affirm":
        cats = [(q, name, "meets") for name, q in checks]
    elif kind == "negate":
        cats = [(f"The drawing FAILS this criterion (answer yes only if it fails): {_strip(q)}", name, "fails")
                for name, q in reversed(checks)]
    elif kind == "mirror":   # same wording, image flipped left-right (see _mirrored), shuffled order
        cats = [(q, name, "meets") for name, q in checks]
        random.Random(seed).shuffle(cats)
    elif kind == "borderline":
        for name, q in checks:
            cats.append((f"CLEARLY meets this criterion, with no reasonable doubt: {_strip(q)}", name, "clear"))
            cats.append((f"BORDERLINE on this criterion: a careful scorer could reasonably score it either "
                         f"way (choose this instead of 'clearly meets' or a clear fail when in doubt): {_strip(q)}",
                         name, "borderline"))
        random.Random(seed).shuffle(cats)
    else:
        raise ValueError(f"unknown pass '{kind}'; choose from {ALL_PASSES}")
    return cats


def _mirrored(image_input):
    """Left-right flipped copies (same file names) in a temp folder. Mirroring changes nothing the
    rubrics score: shape, closure, sides, crossing; left/right checks are symmetric across the two shapes."""
    import tempfile
    from PIL import Image, ImageOps

    paths = image_input
    if isinstance(image_input, (str, os.PathLike)) and os.path.isdir(image_input):
        paths = sorted(str(p) for p in Path(image_input).iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"))
    out = tempfile.mkdtemp(prefix="catcog_mirror_")
    flipped = []
    for p in paths:
        q = os.path.join(out, Path(p).name)
        ImageOps.mirror(Image.open(p).convert("RGB")).save(q, quality=95)
        flipped.append(q)
    return flipped


def _run_pass(spec, kind, image_input, description, seed, **classify_kwargs):
    import catstack
    import pandas as pd

    cats = _pass_categories(spec, kind, seed)
    if kind == "mirror":
        image_input = _mirrored(image_input)
    df = catstack.classify(input_data=image_input, input_type="image", description=description,
                           categories=[c for c, _, _ in cats], add_other=False, check_verbosity=False,
                           **classify_kwargs)
    out = pd.DataFrame(index=df.index)
    image_col = next((c for c in ("image_input", "input_data") if c in df.columns), None)
    out["image_file"] = df[image_col].apply(lambda x: Path(x).name if pd.notna(x) else None)
    out["ok"] = ~df.get("processing_status", pd.Series("success", index=df.index)).astype(str).str.startswith("error")
    vals = {}
    for i, (_, name, role) in enumerate(cats):
        vals.setdefault(name, {})[role] = pd.to_numeric(df[f"category_{i + 1}"], errors="coerce").astype(float)
    for name, _ in spec["checks"]:
        v = vals[name]
        if kind in ("affirm", "mirror"):
            out[name] = v["meets"]
        elif kind == "negate":
            out[name] = 1 - v["fails"]
        else:  # 1 clear, 0.5 borderline (also when both boxes are ticked), 0 neither
            clear, border = v["clear"].fillna(0), v["borderline"].fillna(0)
            out[name] = clear.where(border == 0, 0.5)
            out.loc[v["clear"].isna(), name] = float("nan")
    return out


def _score(frame, key, cube_strict):
    return score_checks(frame.copy(), key, cube_strict=cube_strict)["score"]


def cerad_triage(
    shape,
    image_input,
    api_key=None,
    user_model="gpt-4o",
    model_source="auto",
    section=None,
    context=None,
    cube_strict=True,
    labels=None,
    passes=PASSES,
    pass_models=None,
    seed=20261212,
    chain_of_thought=True,
    creativity=None,
    filename=None,
    save_directory=None,
    **kwargs,
):
    """
    Sort drawings into CLEAR (set aside with a consensus score) and REVIEW (needs a human), with no
    labelled set: three passes ask the rubric checks through different framings and orders, and
    disagreement between passes, or a check called borderline, sends a drawing to review.

    Args:
        shape, image_input, api_key, user_model, model_source, section, context, cube_strict,
            chain_of_thought, creativity: as in cerad_drawn_score()
        labels (dict or pd.Series): optional existing score per image file name (e.g. a human
            rater's). Adds 'label' and 'label_conflict' (clear consensus differs from the label)
        passes (tuple): which passes to run, from ('affirm', 'negate', 'mirror', 'borderline');
            default ('affirm', 'negate', 'mirror'): only non-substantive variation
        pass_models (dict): optional per-pass override, e.g. {'negate': ('opus', 'claude-agent')}
            for model diversity on top of framing and order
        seed (int): shuffles the borderline pass's check order
        filename, save_directory: optional CSV output. With save_directory each pass is also saved
            as '<filename stem>_pass_<pass>.csv' when it finishes and reused on a re-run, so an
            interrupted run resumes without repeating finished passes
        **kwargs: passed to catstack.classify()

    Returns:
        pd.DataFrame, one row per image: 'image_file', 'triage' ('clear' / 'review' / 'error'),
        'score' (the consensus when clear, else the median pass score, half rounded up),
        'consensus_score' (clear only), 'score_min', 'score_max', 'review_reason', '<check>_prob'
        (share of passes answering yes), 'saturation_draws', per pass
        '<pass>_score' and its check answers ('<pass>__<check>'; borderline pass 0 / 0.5 / 1), and
        with labels 'label', 'label_conflict'. Sorted: review first, then label conflicts, then clear.
    """
    import pandas as pd

    key = _resolve_shape(shape)
    spec = RUBRICS[key]
    names = [n for n, _ in spec["checks"]]
    description = _describe(spec, section, context)
    pass_models = pass_models or {}

    frames = {}
    for i, kind in enumerate(passes):
        cache = None
        if save_directory:   # each pass is saved as it finishes, and reused if the file is already there
            stem = Path(filename).stem if filename else f"triage_{key}"
            cache = os.path.join(save_directory, f"{stem}_pass_{kind}.csv")
            if os.path.exists(cache):
                frames[kind] = pd.read_csv(cache, dtype={"image_file": str})
                continue
        model, source = pass_models.get(kind, (user_model, model_source))
        frames[kind] = _run_pass(spec, kind, image_input, description, seed + i, api_key=api_key,
                                 user_model=model, model_source=source, creativity=creativity,
                                 chain_of_thought=chain_of_thought, **kwargs)
        if cache:
            frames[kind].to_csv(cache, index=False)

    base = frames[passes[0]][["image_file"]].copy()
    ok = pd.concat([frames[k]["ok"] for k in passes], axis=1).all(axis=1)
    lo, hi = [], []
    for kind in passes:
        f = frames[kind]
        for n in names:
            base[f"{kind}__{n}"] = f[n]
        if kind == "borderline":
            s_lo = _score(f[names].where(f[names] != 0.5, 0), key, cube_strict)
            s_hi = _score(f[names].where(f[names] != 0.5, 1), key, cube_strict)
            base["borderline_score"] = s_lo.where(s_lo == s_hi)   # missing when a borderline check moves it
        else:
            s_lo = s_hi = _score(f[names], key, cube_strict)
            base[f"{kind}_score"] = s_lo
        lo.append(s_lo); hi.append(s_hi)
    base["score_min"] = pd.concat(lo, axis=1).min(axis=1)
    base["score_max"] = pd.concat(hi, axis=1).max(axis=1)
    clear = ok & (base.score_min == base.score_max)
    base["triage"] = "review"
    base.loc[clear, "triage"] = "clear"
    base.loc[~ok, "triage"] = "error"
    base["consensus_score"] = base.score_min.where(clear).astype("Int64")
    # One score for every drawing: the consensus when clear, else the median pass score (half rounds up);
    # per check, the share of passes answering yes (cat-stack's saturation proportions; borderline = 0.5).
    mids = pd.concat([(a + b) / 2 for a, b in zip(lo, hi)], axis=1)
    base["score"] = (mids.median(axis=1) + 0.5).apply(lambda x: int(x) if pd.notna(x) else None).astype("Int64")
    base.loc[~ok, "score"] = pd.NA
    for n in names:
        base[f"{n}_prob"] = pd.concat([frames[k][n] for k in passes], axis=1).mean(axis=1).round(3)
    base["saturation_draws"] = len(passes)

    def reason(r):
        if r.triage != "review":
            return ""
        out = []
        for n in names:
            vals = [r[f"{k}__{n}"] for k in passes]
            if any(v == 0.5 for v in vals):
                out.append(f"{n}: called borderline")
            elif len({v for v in vals if pd.notna(v)}) > 1:
                yes = sum(v == 1 for v in vals)
                out.append(f"{n}: {yes} of {len(vals)} passes say yes")
        return "; ".join(out) if out else "passes give different scores"
    base["review_reason"] = base.apply(reason, axis=1)

    if labels is not None:
        # match on the file name with or without its extension (catstack may report either)
        stem = lambda x: Path(str(x)).stem
        lab = pd.Series(labels); lab.index = [stem(i) for i in lab.index]
        base["label"] = base.image_file.map(stem).map(lab)
        base["label_conflict"] = (clear & base.label.notna() & (base.consensus_score != base.label)).astype(int)

    order = {"review": 0, "error": 3, "clear": 2}
    base["_o"] = base.triage.map(order) - (base.get("label_conflict", 0) * 1)
    base = base.sort_values(["_o", "image_file"]).drop(columns="_o").reset_index(drop=True)
    lead = ["image_file", "triage", "score", "consensus_score", "score_min", "score_max", "review_reason"] + \
           (["label", "label_conflict"] if labels is not None else [])
    base = base[lead + [c for c in base.columns if c not in lead]]

    if filename:
        base.to_csv(os.path.join(save_directory, filename) if save_directory else filename, index=False)
    return base
