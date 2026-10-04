# SPDX-FileCopyrightText: 2025-present Christopher Soria <chrissoria@berkeley.edu>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Overlapping-pentagons copy scoring with a fine-tuned vision model (PentagonScore)

"""
Scores photographs of the overlapping-pentagons copy item with PentagonScore, a
DINOv2 ViT-B/14 backbone with six binary heads. Unlike `cerad_drawn_score`, no LLM
or API key is involved: the weights are downloaded once from the Hugging Face Hub
and run locally.

The score follows the item's rule: one point if the participant draws (a) two
five-sided figures that overlap, and (b) the crossing creates a four-sided
figure. The six heads are finer checks that the two criteria are assembled from:

- drawing_present: did the participant draw anything
- two_shapes: are there two recognisable shapes
- overlapping: do the outlines cross
- center_four: is the crossing region four-sided
- 5_sides_left / 5_sides_right: does each shape have five sides

Requires the optional dependencies: `pip install "cat-cog[vision]"`.
"""

__all__ = ["pentagon_score"]

import json
from pathlib import Path

DEFAULT_MODEL_REPO = "CatLLM/pentagon-score"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tiff"}

# Head -> the checks it depends on. A check is earned only when these were earned too:
# nothing without a drawing, nothing else without two shapes, no crossing without overlap.
_SCORING_HEADS = ["two_shapes", "overlapping", "center_four", "5_sides_left", "5_sides_right"]

_MODEL_CACHE = {}


def _require_vision():
    try:
        import numpy  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import safetensors  # noqa: F401
        import PIL  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "pentagon_score() runs a local vision model and needs extra packages. "
            'Install them with: pip install "cat-cog[vision]"'
        ) from exc


def _get_device(device=None):
    import torch

    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_files(model_repo, revision, token, local_dir):
    """Return (weights_path, config_path), downloading from the Hub unless local_dir is given."""
    if local_dir is not None:
        folder = Path(local_dir)
        weights, config = folder / "model.safetensors", folder / "config.json"
        if not weights.is_file() or not config.is_file():
            raise FileNotFoundError(f"{folder} must contain model.safetensors and config.json")
        return weights, config

    from huggingface_hub import hf_hub_download

    try:
        config = hf_hub_download(model_repo, "config.json", revision=revision, token=token)
        weights = hf_hub_download(model_repo, "model.safetensors", revision=revision, token=token)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download PentagonScore from '{model_repo}'. If the repository is "
            "private or gated, request access and sign in with `hf auth login` (or pass "
            "`token=`). To use a copy on disk, pass `local_dir=`."
        ) from exc
    return Path(weights), Path(config)


def _load_model(model_repo, revision, token, local_dir, device):
    """Build the backbone and heads from config.json and load the released weights."""
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from transformers import Dinov2Config, Dinov2Model

    cache_key = (str(local_dir) if local_dir is not None else model_repo, revision, str(device))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    weights_path, config_path = _resolve_files(model_repo, revision, token, local_dir)
    config = json.loads(Path(config_path).read_text())
    tensors = load_file(str(weights_path))

    backbone = Dinov2Model(Dinov2Config.from_dict(config["backbone_config"]))
    backbone.load_state_dict(
        {name[len("backbone."):]: tensor for name, tensor in tensors.items() if name.startswith("backbone.")}
    )
    heads = nn.ModuleDict()
    for head, categories in config["heads"].items():
        linear = nn.Linear(backbone.config.hidden_size, len(categories))
        linear.load_state_dict({"weight": tensors[f"heads.{head}.weight"], "bias": tensors[f"heads.{head}.bias"]})
        heads[head] = linear

    backbone.to(device).eval()
    heads.to(device).eval()
    _MODEL_CACHE[cache_key] = (backbone, heads, config)
    return _MODEL_CACHE[cache_key]


def _preprocess(image_path, preprocessing):
    """Upright the photo, resize the short side, take the central square, normalise."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    image = Image.open(image_path)
    if preprocessing.get("exif_transpose", True):
        # Phone cameras store rotation as metadata; without this most pages load sideways.
        image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    short = preprocessing["resize_short_side"]
    width, height = image.size
    if width <= height:
        new_size = (short, int(short * height / width))
    else:
        new_size = (int(short * width / height), short)
    image = image.resize(new_size, Image.Resampling.BILINEAR)

    crop = preprocessing["center_crop"]
    left = int(round((image.width - crop) / 2.0))
    top = int(round((image.height - crop) / 2.0))
    image = image.crop((left, top, left + crop, top + crop))

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(preprocessing["mean"], dtype=np.float32)) / np.asarray(
        preprocessing["std"], dtype=np.float32
    )
    return torch.from_numpy(array).permute(2, 0, 1)


def _collect_image_paths(image_input):
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if path.is_dir():
            return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if path.is_file():
            return [path]
        raise ValueError(f"Path does not exist: {image_input}")
    return [Path(p) for p in image_input]


def _apply_calibration(results, calibration, config):
    """Undo training-time oversampling of a head's negative class.

    A head trained with its negative class repeated k times reports p; under the natural
    class balance the probability is k*p / (k*p + 1 - p). The reported value is kept in
    `<column>_raw`.
    """
    for head, factor in (calibration or {}).items():
        positive = config["positive_category"][head]
        negative = next(c for c in config["heads"][head] if c != positive)
        column = f"{head}_{positive}"
        raw = results[column].astype(float)
        results[f"{column}_raw"] = raw
        adjusted = factor * raw / (factor * raw + (1 - raw))
        results[column] = adjusted.round(6)
        results[f"{head}_{negative}"] = (1 - adjusted).round(6)
    return results


def _add_score_columns(results, threshold, config):
    """Per-check points, the two criteria, the joint pass probability and the 0/1 score."""
    positive = config["positive_category"]

    def clears(head):
        return results[f"{head}_{positive[head]}"].astype(float).ge(threshold)

    drawing = clears("drawing_present")
    two_shapes = drawing & clears("two_shapes")
    overlapping = two_shapes & clears("overlapping")
    earned = {
        "two_shapes": two_shapes,
        "overlapping": overlapping,
        "center_four": overlapping & clears("center_four"),
        "5_sides_left": two_shapes & clears("5_sides_left"),
        "5_sides_right": two_shapes & clears("5_sides_right"),
    }
    for head in _SCORING_HEADS:
        results[f"{head}_point"] = earned[head].astype(int)

    criterion_a = earned["two_shapes"] & earned["overlapping"] & earned["5_sides_left"] & earned["5_sides_right"]
    criterion_b = earned["overlapping"] & earned["center_four"]
    results["criterion_a"] = criterion_a.astype(int)
    results["criterion_b"] = criterion_b.astype(int)

    pass_probability = results[f"drawing_present_{positive['drawing_present']}"].astype(float)
    for head in _SCORING_HEADS:
        pass_probability = pass_probability * results[f"{head}_{positive[head]}"].astype(float)
    results["pass_probability"] = pass_probability.round(6)
    results["score"] = (criterion_a & criterion_b).astype(int)
    return results


def pentagon_score(
    image_input,
    threshold=None,
    model_repo=DEFAULT_MODEL_REPO,
    revision=None,
    token=None,
    local_dir=None,
    device=None,
    batch_size=16,
    filename=None,
    save_directory=None,
    progress=True,
):
    """
    Score overlapping-pentagons copy drawings with the PentagonScore vision model.

    One point is awarded when the participant draws (a) two five-sided figures that
    overlap and (b) the crossing creates a four-sided figure. A check counts as met
    when the model's confidence in it is at least `threshold` and the checks it
    depends on were met.

    The model is a first-pass scorer. On 918 drawings it was never trained or tuned
    on, it agreed with a separate human rescoring on 82% of drawings, about the level
    of the interviewers' own field scores. It scores the page as a whole (not the best
    of several attempts), sees only the central square of each photo, and cannot know
    that a participant refused or was unable to draw; score only attempted drawings.

    Args:
        image_input: Directory path, a single image path, or a list of image paths
        threshold (float): Confidence each check must reach. None uses the value
            released with the model (0.70)
        model_repo (str): Hugging Face repository holding the weights
        revision (str): Branch, tag or commit of the repository (None = latest)
        token (str): Hugging Face token, if the repository is private or gated and
            you have not signed in with `hf auth login`
        local_dir (str): Folder containing model.safetensors and config.json; when
            given, nothing is downloaded
        device (str): 'cuda', 'mps' or 'cpu' (None picks the best available)
        batch_size (int): Images per forward pass
        filename (str): Output filename for CSV
        save_directory (str): Directory to save results
        progress (bool): Print progress every few batches

    Returns:
        pd.DataFrame: One row per image with 'score' (0/1), 'criterion_a',
        'criterion_b', 'pass_probability', the five '<check>_point' columns, and
        each head's probabilities and most likely answer. Images that cannot be
        opened get a 'processing_status' of 'error' and no score.
    """
    import pandas as pd

    _require_vision()
    import torch

    device = _get_device(device)
    backbone, heads, config = _load_model(model_repo, revision, token, local_dir, device)
    threshold = config["score_threshold"] if threshold is None else threshold
    image_paths = _collect_image_paths(image_input)

    rows = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]
        tensors, loaded = [], []
        for path in batch_paths:
            try:
                tensors.append(_preprocess(path, config["preprocessing"]))
                loaded.append(path)
            except Exception as exc:  # unreadable or missing file
                rows.append({"image_file": Path(path).name, "image_path": str(path),
                             "processing_status": f"error: {exc}"})
        if tensors:
            with torch.no_grad():
                features = backbone(torch.stack(tensors).to(device)).last_hidden_state[:, 0]
                probabilities = {head: torch.softmax(heads[head](features), dim=1).cpu() for head in config["heads"]}
            for i, path in enumerate(loaded):
                row = {"image_file": path.name, "image_path": str(path), "processing_status": "success"}
                for head, categories in config["heads"].items():
                    probs = {cat: round(probabilities[head][i, j].item(), 4) for j, cat in enumerate(categories)}
                    for cat, prob in probs.items():
                        row[f"{head}_{cat}"] = prob
                    row[f"{head}_pred"] = max(probs, key=probs.get)
                rows.append(row)
        if progress and (start // batch_size) % 10 == 0:
            print(f"  scored {min(start + batch_size, len(image_paths))}/{len(image_paths)} images", flush=True)

    results = pd.DataFrame(rows)
    scored = results[results["processing_status"] == "success"].copy() if len(results) else results
    if len(scored):
        scored = _apply_calibration(scored, config.get("score_calibration"), config)
        scored = _add_score_columns(scored, threshold, config)
        results = pd.concat([scored, results[results["processing_status"] != "success"]]).loc[results.index]
        # Nullable integers, so rows that failed to load carry no score rather than a float NaN.
        integer_columns = ["score", "criterion_a", "criterion_b"] + [f"{head}_point" for head in _SCORING_HEADS]
        results[integer_columns] = results[integer_columns].astype("Int64")

    lead = ["image_file", "score", "criterion_a", "criterion_b", "pass_probability"]
    results = results[[c for c in lead if c in results.columns] + [c for c in results.columns if c not in lead]]

    if filename is not None:
        out_path = Path(save_directory or ".") / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(out_path, index=False)

    return results
