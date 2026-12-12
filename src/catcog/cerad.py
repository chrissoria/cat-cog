# SPDX-FileCopyrightText: 2025-present Christopher Soria <chrissoria@berkeley.edu>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# CERAD constructional praxis and overlapping-pentagons scoring with API vision models

"""
Scores photographs of hand-drawn figures by asking a vision model (through
catstack.classify) a fixed set of yes/no checks per figure, then applying the
scoring rules to the checks. The checks and rules are the ones the CADAS
fine-tuned models were trained on (CircleScore, PentagonScore, and the diamond,
rectangles and cube label guides), so an API model and a trained model produce the
same columns on the same scale.

Figures and scales:

- circle      0-2   +1 closed (gap no wider than 1/8"), +1 circular
- diamond     0-3   +1 four sides, +1 closed, +1 sides about equal
- rectangles  0-2   +1 two shapes and both four-sided, +1 overlap like the original
- cube        0-4   +1 three-dimensional, +1 front face, +1 internal lines, +1 opposite sides parallel
- pentagons   0-2   +1 two shapes and both five-sided, +1 the shapes overlap and the crossing is
                    four-sided; `score_binary` = 1 only at 2 (the form's single point)

A check is earned only when the model says yes AND the checks it depends on were
earned (nothing without a drawing; no sides, overlap or crossing without two shapes).
`rubric="legacy"` runs the pre-0.3 categories and scoring unchanged.
"""

__all__ = ["cerad_drawn_score", "score_checks", "RUBRICS"]

import catstack

_PAGE_CONTEXT = (
    "This is a photo (or a crop of a photo) of a paper test form from a cognitive assessment. "
    "The page may also show the PRINTED reference figure (clean, printed lines), other figures, "
    "writing, or marks showing through from the other side of the paper. Judge ONLY what the "
    "participant drew by hand for the {figure}. Ignore the printed figure, shadows, folds and "
    "bleed-through. If the {figure} was drawn more than once, judge the BEST attempt. Shaky or "
    "faint lines still count."
)

_RECALL_CONTEXT = (
    " This is the RECALL (from memory) attempt. If the sheet shows both a copy section and a "
    "'Memoria' (recall) section, judge only the drawing under 'Memoria'."
)
_COPY_CONTEXT = (
    " This is the COPY attempt. If the sheet shows both a copy section and a 'Memoria' (recall) "
    "section, judge only the copy section."
)

# Each rubric: checks (name, question asked of the model), which checks each check depends
# on, and which checks each point needs. Wording follows the CADAS label guides.
RUBRICS = {
    "circle": {
        "figure": "circle",
        "checks": [
            ("drawing_present",
             "The participant hand-drew a circle or an attempt at a circle (not only the printed "
             "figure, writing, or a different figure)"),
            ("closed",
             "The drawn circle is closed: its ends meet, or any gap is no wider than about 1/8 inch "
             "(3 mm)"),
            ("circular",
             "The drawn circle is circular: a rounded closed curve that a person would call a circle. "
             "Be lenient: shaky or wobbly lines, a mild oval or egg shape, slightly flat stretches, and "
             "a rounded-square look all still count as circular. Answer NO only if the shape is clearly "
             "elongated (one direction about 1.3 times the other or more, an oval nobody would call a "
             "circle), teardrop-shaped or pointed at one end, or angular with distinct corners like a "
             "polygon"),
        ],
        "depends": {"closed": ["drawing_present"], "circular": ["drawing_present"]},
        "points": {"closed": ["closed"], "circular": ["circular"]},
    },
    "diamond": {
        "figure": "diamond",
        "checks": [
            ("drawing_present",
             "The participant hand-drew a diamond or an attempt at a diamond (not only the printed "
             "figure, writing, or a different figure)"),
            ("four_sides",
             "The drawn diamond has four sides: four straight-ish sides meeting at four corners"),
            ("closed",
             "The drawn diamond is closed: all corners meet, with no gap wider than about 1/8 inch "
             "(3 mm) where lines should join (judge this even if it does not have four sides)"),
            ("equal_sides",
             "The drawn diamond's sides are about the same length, like a rhombus rather than a kite "
             "or a long thin shape; orientation and height-to-width ratio do not matter (judge this "
             "even if it does not have four sides)"),
        ],
        "depends": {"four_sides": ["drawing_present"], "closed": ["drawing_present"],
                    "equal_sides": ["drawing_present"]},
        "points": {"four_sides": ["four_sides"], "closed": ["closed"], "equal_sides": ["equal_sides"]},
    },
    "rectangles": {
        "figure": "two overlapping rectangles",
        "checks": [
            ("drawing_present",
             "The participant hand-drew the overlapping rectangles or an attempt at them (not only "
             "the printed figure, writing, or a different figure)"),
            ("two_shapes",
             "Two four-cornered outlines can each be traced as a closed loop of their own. Lines that "
             "pass through the other shape are fine (in the correct figure each rectangle's sides "
             "continue through the other), and so are shapes side by side, apart, or one drawn inside "
             "the other. Answer NO only if a shape's outline is incomplete because its lines stop at the "
             "other shape (drawn 'behind' it, so only tabs stick out), if a shape has no edges of its own "
             "on two sides (for example two lines inside a box that end exactly on the box's top and "
             "bottom edges), if the figure is drawn as a set of small boxes sharing lines rather than two "
             "rectangles, or if the lines are so tangled that two loops cannot be traced"),
            ("four_sides_narrow",
             "The narrow shape (the one with the smaller width left to right; if the widths look "
             "equal, the left one) is a complete four-sided shape: four roughly straight sides and four "
             "corners (NOT if a side comes to a point, bulges into a curve, or adds a fifth side)"),
            ("four_sides_wide",
             "The wide shape (the one with the larger width left to right) is a complete four-sided "
             "shape: four roughly straight sides and four corners (NOT if a side comes to a point, bulges "
             "into a curve, or adds a fifth side)"),
            ("overlap_like_original",
             "The two shapes cross like the printed figure: the narrow one sticks out past the wide one at "
             "BOTH the top AND the bottom, and the wide one sticks out past the narrow one at BOTH the left "
             "AND the right, leaving a four-sided overlap in the middle. Answer NO if the narrow one sticks "
             "out at only one end (or stops at the wide one's edge), if the shapes touch side by side, if "
             "one is inside the other, or if they overlap only at a corner or along one side"),
        ],
        "depends": {"two_shapes": ["drawing_present"], "four_sides_narrow": ["two_shapes"],
                    "four_sides_wide": ["two_shapes"], "overlap_like_original": ["two_shapes"]},
        "points": {"four_sides": ["two_shapes", "four_sides_narrow", "four_sides_wide"],
                   "overlap": ["overlap_like_original"]},
    },
    "cube": {
        "figure": "cube",
        "checks": [
            ("drawing_present",
             "The participant hand-drew a cube or an attempt at a cube (not only the printed figure, "
             "writing, or a different figure)"),
            ("three_dimensional",
             "The drawing is three-dimensional: it shows depth and volume, with at least one corner "
             "where three edges meet at angles suggesting depth (NOT a flat square, hexagon, or two "
             "overlapping squares with no depth cues)"),
            ("front_correct",
             "The drawing has a recognizable square or rectangular front face with roughly parallel "
             "opposite sides"),
            ("connecting_lines",
             "The drawing has exactly the three internal connecting lines that join corresponding "
             "corners of the front and back faces to create depth, all present, correctly placed, and "
             "with no extra lines"),
            ("parallel_sides",
             "The cube's opposite edges are parallel or nearly so (within about 10 degrees): top and "
             "bottom, left and right, and the front-to-back depth edges (a flat drawing does not "
             "qualify, because it has no depth edges)"),
        ],
        "depends": {"three_dimensional": ["drawing_present"], "front_correct": ["drawing_present"],
                    "connecting_lines": ["drawing_present"],
                    "parallel_sides": ["drawing_present", "three_dimensional"]},
        "points": {"three_dimensional": ["three_dimensional"], "front_correct": ["front_correct"],
                   "connecting_lines": ["connecting_lines"], "parallel_sides": ["parallel_sides"]},
    },
    "pentagons": {
        "figure": "two overlapping pentagons",
        "checks": [
            ("drawing_present",
             "The participant hand-drew the overlapping pentagons or an attempt at them (the printed "
             "figure alone is not a drawing)"),
            ("two_shapes", "The drawing has two recognizable shapes"),
            ("overlapping",
             "The two shapes' outlines cross each other (touching is not overlapping)"),
            ("five_sides_left",
             "The left shape has five sides (count literally: an irregular or lopsided five-sided "
             "shape counts; a wobble from a shaky hand is not an extra side; resolve an ambiguous mark "
             "in the participant's favor)"),
            ("five_sides_right",
             "The right shape has five sides (count literally: an irregular or lopsided five-sided "
             "shape counts; a wobble from a shaky hand is not an extra side; resolve an ambiguous mark "
             "in the participant's favor)"),
            ("center_four",
             "The region where the two shapes cross is four-sided"),
        ],
        "depends": {"two_shapes": ["drawing_present"], "overlapping": ["two_shapes"],
                    "five_sides_left": ["two_shapes"], "five_sides_right": ["two_shapes"],
                    "center_four": ["overlapping"]},
        "points": {"five_sides": ["two_shapes", "five_sides_left", "five_sides_right"],
                   "crossing": ["overlapping", "center_four"]},
    },
}

_ALIASES = {
    "overlapping rectangles": "rectangles", "rectangle": "rectangles",
    "pentagon": "pentagons", "overlapping pentagons": "pentagons",
}


def _resolve_shape(shape):
    key = shape.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in RUBRICS:
        raise ValueError(f"Invalid shape '{shape}'. Choose from {sorted(RUBRICS)}.")
    return key


def _describe(rubric, section, context):
    text = _PAGE_CONTEXT.format(figure=rubric["figure"])
    if section is not None:
        section = section.strip().lower()
        if section in ("recall", "memory", "memoria"):
            text += _RECALL_CONTEXT
        elif section == "copy":
            text += _COPY_CONTEXT
        else:
            raise ValueError("section must be 'copy', 'recall' or None.")
    if context:
        text += " " + context.strip()
    return text


def score_checks(result_df, shape, cube_strict=True):
    """Apply a figure's scoring rules to a frame whose check columns hold 0/1 answers.

    Adds `<check>_earned` (the answer, gated on the checks it depends on), `<point>_point`,
    `score` and `score_max`; for pentagons also `score_binary`. Exposed so the rules can be
    applied to labels from any source (a trained model, a human sheet) as well as an API model.
    """
    import pandas as pd

    rubric = RUBRICS[_resolve_shape(shape)]
    names = [name for name, _ in rubric["checks"]]
    depends = dict(rubric["depends"])
    if rubric is RUBRICS["cube"] and cube_strict:
        # Traditional scoring: no three-dimensional figure, no points for the cube's features.
        for check in ("front_correct", "connecting_lines"):
            depends[check] = depends[check] + ["three_dimensional"]

    answered = {}
    for name in names:
        answered[name] = pd.to_numeric(result_df[name], errors="coerce").fillna(0).clip(0, 1).astype(bool)

    earned = {}
    for name in names:  # checks are listed so that prerequisites come first
        ok = answered[name]
        for prerequisite in depends.get(name, []):
            ok = ok & earned[prerequisite]
        earned[name] = ok
        result_df[f"{name}_earned"] = ok.astype(int)

    score = 0
    for point, needed in rubric["points"].items():
        got = earned[needed[0]]
        for name in needed[1:]:
            got = got & earned[name]
        result_df[f"{point}_point"] = got.astype(int)
        score = score + got.astype(int)
    result_df["score"] = score
    result_df["score_max"] = len(rubric["points"])
    if rubric is RUBRICS["pentagons"]:
        result_df["score_binary"] = (result_df["score"] == 2).astype(int)
    return result_df


def cerad_drawn_score(
    shape,
    image_input,
    api_key=None,
    user_model="gpt-4o",
    creativity=None,
    safety=False,
    chain_of_thought=True,
    filename=None,
    save_directory=None,
    model_source="auto",
    section=None,
    context=None,
    cube_strict=True,
    rubric="cadas",
    crop_fn=None,
    saturation=False,
    saturation_passes=None,
    labels=None,
    **kwargs,
):
    """
    Score hand-drawn CERAD praxis figures and overlapping pentagons with an API vision model.

    The model answers a fixed set of yes/no checks per figure (the checks the CADAS trained
    models use); the scoring rules then turn the checks into the item's points. See RUBRICS
    for every check's wording, which checks it depends on, and which checks each point needs.

    Each image is assumed to be a crop of the single figure being scored. Whole photos work, but
    less accurately: the photo may also hold the printed reference figure, other figures, a whole
    test sheet or a hand, and every validation number in the README comes from crops. CADAS crops
    its photos with its own trained croppers, which are not yet public; to crop on the fly with a
    cropper of your own, pass crop_fn.

    Args:
        shape (str): 'circle', 'diamond', 'rectangles', 'cube' or 'pentagons'
        image_input: Directory path, or list of image file paths. Crops of the single figure
            are assumed (see above); whole photos are scored less accurately
        api_key (str): API key for the model provider. Not needed for the subscription
            backends: model_source='claude-agent' (Claude login) or 'codex-agent' (ChatGPT
            login), which run through cat-claws (`pip install "cat-stack[agent]"`)
        user_model (str): Model to use (default: gpt-4o; e.g. 'claude-sonnet-5-5' with
            model_source='claude-agent')
        creativity (float): Temperature (None uses the model default)
        safety (bool): If True, saves progress after each image
        chain_of_thought (bool): If True, the model reasons step by step before answering
        filename (str): Output CSV filename
        save_directory (str): Directory for the CSV
        model_source (str): 'auto', 'openai', 'anthropic', 'google', 'mistral',
            'claude-agent', 'codex-agent', ...
        section (str): 'copy', 'recall' or None. Use it for sheets that show both the copy and
            the 'Memoria' section, so the model judges the right one
        context (str): Extra instructions appended to the image description
        cube_strict (bool): Cube only. True (traditional): the front-face and internal-lines
            points need a three-dimensional figure. False: they are judged on any attempt.
            The parallel-sides point always needs a three-dimensional figure
        rubric (str): 'cadas' (default) or 'legacy' (the pre-0.3 categories and scoring)
        crop_fn (callable): Optional cropper of your own, run on each image before scoring: takes
            an image path, returns the path of the cropped image, or None when the image holds no
            drawing of the figure. Crops are scored; an image with None scores 0 and is not sent
            to the model. Not available with saturation=True yet
        **kwargs: Passed to catstack.classify() (e.g. models=[...] with consensus_threshold
            for several models voting, batch_mode, max_retries)

    Returns:
        pd.DataFrame: One row per image: 'image_file', 'score', 'score_max', one
        '<point>_point' column per point, each check's model answer ('<check>') and its gated
        value ('<check>_earned'); pentagons also 'score_binary'. Images the model could not
        process get no score. With crop_fn also 'cropped' (1, or 0 = no drawing, scored 0) and
        'crop_path'.
    """
    if crop_fn is not None and rubric == "legacy":
        raise ValueError("crop_fn needs rubric='cadas'.")
    if saturation and crop_fn is not None:
        raise ValueError("crop_fn is not available with saturation=True yet; crop first, then score the crops.")
    if saturation:
        if rubric != "cadas":
            raise ValueError("saturation=True needs rubric='cadas'.")
        from .triage import PASSES, cerad_triage
        return cerad_triage(
            shape, image_input, api_key=api_key, user_model=user_model, model_source=model_source,
            section=section, context=context, cube_strict=cube_strict, labels=labels,
            passes=tuple(saturation_passes or PASSES), chain_of_thought=chain_of_thought,
            creativity=creativity, filename=filename, save_directory=save_directory, **kwargs)
    if rubric == "legacy":
        from .cerad_legacy import cerad_drawn_score_legacy
        return cerad_drawn_score_legacy(
            shape, image_input, api_key, user_model=user_model, creativity=creativity,
            safety=safety, chain_of_thought=chain_of_thought, filename=filename,
            save_directory=save_directory, model_source=model_source, **kwargs)
    if rubric != "cadas":
        raise ValueError("rubric must be 'cadas' or 'legacy'.")

    import os
    from pathlib import Path

    import pandas as pd

    key = _resolve_shape(shape)
    spec = RUBRICS[key]
    names = [name for name, _ in spec["checks"]]

    # Cropping is preprocessing: the crops go to the model, photos with no drawing are scored 0 below.
    crops = None
    if crop_fn is not None:
        from .crop_hook import apply_crop_fn
        crops = apply_crop_fn(image_input, crop_fn)
        image_input = crops.loc[crops["cropped"] == 1, "crop_path"].tolist()

    # The intermediate catstack file (safety mode) is kept apart from the final CSV.
    if crops is not None and not image_input:
        result_df = pd.DataFrame(columns=[f"category_{i + 1}" for i in range(len(names))] + ["image_input"])
    else:
        result_df = catstack.classify(
            input_data=image_input,
            input_type="image",
            description=_describe(spec, section, context),
            categories=[question for _, question in spec["checks"]],
            api_key=api_key,
            user_model=user_model,
            creativity=creativity,
            safety=safety,
            chain_of_thought=chain_of_thought,
            filename=f"raw_{filename}" if (filename and safety) else None,
            save_directory=save_directory,
            model_source=model_source,
            add_other=False,
            check_verbosity=False,
            **kwargs,
        )
    result_df = result_df.rename(columns={f"category_{i + 1}": name for i, name in enumerate(names)})
    missing = [name for name in names if name not in result_df.columns]
    if missing:
        raise RuntimeError(f"catstack.classify() returned no column for: {missing}")

    result_df = score_checks(result_df, key, cube_strict=cube_strict)

    point_columns = [f"{point}_point" for point in spec["points"]]
    integer_columns = ["score"] + point_columns + (["score_binary"] if key == "pentagons" else [])
    result_df[integer_columns] = result_df[integer_columns].astype("Int64")
    if "processing_status" in result_df.columns:
        failed = result_df["processing_status"].astype(str).str.startswith("error")
        result_df.loc[failed, integer_columns] = pd.NA

    image_col = next((c for c in ("image_input", "input_data") if c in result_df.columns), None)
    if image_col is not None:
        result_df["image_file"] = result_df[image_col].apply(lambda x: Path(x).name if pd.notna(x) else None)

    if crops is not None:
        from .crop_hook import merge_crops
        no_drawing = score_checks(pd.DataFrame({name: [0] for name in names}), key, cube_strict=cube_strict)
        result_df = merge_crops(result_df, crops, no_drawing.iloc[0].to_dict())
        result_df[integer_columns] = result_df[integer_columns].astype("Int64")

    lead = ["image_file", "score", "score_max"] + (["score_binary"] if key == "pentagons" else []) + point_columns
    lead += ["cropped"] if crops is not None else []
    result_df = result_df[[c for c in lead if c in result_df.columns]
                          + [c for c in result_df.columns if c not in lead]]

    if filename:
        save_path = os.path.join(save_directory, filename) if save_directory else filename
        result_df.to_csv(save_path, index=False)
    return result_df
