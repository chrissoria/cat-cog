# SPDX-FileCopyrightText: 2025-present Christopher Soria <chrissoria@berkeley.edu>
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Bring-your-own cropper for cerad_drawn_score(crop_fn=...).

The scorers assume each image is a crop of the single figure. A user with a cropper of their own passes it
as `crop_fn`: a callable that takes an image path and returns the path of the cropped image, or None when the
photo holds no drawing of the figure. Crops are scored; photos with None score 0 and are not sent to the model.
"""

import os
from pathlib import Path

__all__ = ["apply_crop_fn", "merge_crops"]

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")


def _image_paths(image_input):
    if isinstance(image_input, (str, os.PathLike)):
        if os.path.isdir(image_input):
            return sorted(str(p) for p in Path(image_input).iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
        return [str(image_input)]
    return [str(p) for p in image_input]


def apply_crop_fn(image_input, crop_fn):
    """Run crop_fn on every photo. Returns one row per photo, in input order: 'image_file' (the photo's
    file name), 'image_path', 'cropped' (1, or 0 when crop_fn returned None) and 'crop_path'."""
    import pandas as pd

    rows = []
    for path in _image_paths(image_input):
        out = crop_fn(path)
        if out is not None and not os.path.exists(out):
            raise FileNotFoundError(f"crop_fn returned a path that does not exist: {out}")
        rows.append(dict(image_file=Path(path).name, image_path=path, cropped=int(out is not None),
                         crop_path=None if out is None else str(out)))
    return pd.DataFrame(rows, columns=["image_file", "image_path", "cropped", "crop_path"])


def merge_crops(scored, crops, no_drawing):
    """Put the crops' scores back on the photos they came from.

    scored: one row per scored crop, with the crop's path in 'image_path' (catstack's output) or in the
    'image_file' / 'input_data' column. crops: apply_crop_fn()'s frame. no_drawing: column -> value for photos
    with no crop (the scores of a page with no drawing). Returns one row per photo in crops' order, with
    'image_file' = the photo's name, 'cropped' and 'crop_path'; uncropped rows get processing_status
    'no_drawing_found' when that column exists.
    """
    import pandas as pd

    left = crops[["image_file", "cropped", "crop_path"]].reset_index(drop=True).copy()
    left["_key"] = [os.path.abspath(p) if c else f"__no_crop_{i}" for i, (p, c) in enumerate(zip(left.crop_path, left.cropped))]
    right = scored.drop(columns=[c for c in ("cropped", "crop_path") if c in scored.columns]).copy()
    # Match on the full crop path: two crops may share a file name. catstack's 'input_data' is the bare stem,
    # so its full path is in 'image_path'.
    source = next(c for c in ("image_path", "image_input", "image_file", "input_data") if c in right.columns)
    right["_key"] = right[source].apply(lambda x: os.path.abspath(str(x)) if pd.notna(x) else None)
    right = right.drop(columns="image_file", errors="ignore").drop_duplicates("_key")
    out = left.merge(right, on="_key", how="left").drop(columns="_key")
    none = out["cropped"] == 0
    for col, value in no_drawing.items():
        if col != "image_file":
            out.loc[none, col] = value
    if "processing_status" in out.columns:
        out.loc[none, "processing_status"] = "no_drawing_found"
    return out
