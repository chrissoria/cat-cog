# SPDX-FileCopyrightText: 2025-present Christopher Soria <chrissoria@berkeley.edu>
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scoring-logic tests for pentagon_score. None of them download or run the model."""

import pandas as pd
import pytest

from catcog import pentagon

CONFIG = {
    "heads": {
        "drawing_present": ["drawing", "no_drawing"],
        "two_shapes": ["two_shapes", "not_two_shapes"],
        "overlapping": ["overlapping", "not_overlapping"],
        "center_four": ["center_four", "not_center_four"],
        "5_sides_left": ["five_sides", "not_five_sides"],
        "5_sides_right": ["five_sides", "not_five_sides"],
    },
    "positive_category": {
        "drawing_present": "drawing",
        "two_shapes": "two_shapes",
        "overlapping": "overlapping",
        "center_four": "center_four",
        "5_sides_left": "five_sides",
        "5_sides_right": "five_sides",
    },
}


def _row(**overrides):
    """One drawing with every positive-class probability at 0.9 unless overridden."""
    row = {}
    for head, positive in CONFIG["positive_category"].items():
        p = overrides.get(head, 0.9)
        negative = next(c for c in CONFIG["heads"][head] if c != positive)
        row[f"{head}_{positive}"] = p
        row[f"{head}_{negative}"] = 1 - p
    return row


def _score(**overrides):
    results = pentagon._add_score_columns(pd.DataFrame([_row(**overrides)]), 0.70, CONFIG)
    return results.iloc[0]


def test_all_checks_met_scores_one():
    r = _score()
    assert (r["criterion_a"], r["criterion_b"], r["score"]) == (1, 1, 1)


def test_one_shape_not_five_sided_fails_criterion_a_only():
    r = _score(**{"5_sides_right": 0.4})
    assert (r["criterion_a"], r["criterion_b"], r["score"]) == (0, 1, 0)


def test_crossing_not_four_sided_fails_criterion_b_only():
    r = _score(center_four=0.4)
    assert (r["criterion_a"], r["criterion_b"], r["score"]) == (1, 0, 0)


def test_no_drawing_earns_nothing():
    r = _score(drawing_present=0.3)
    assert r["score"] == 0
    assert all(r[f"{head}_point"] == 0 for head in pentagon._SCORING_HEADS)


def test_no_overlap_blocks_the_crossing_point():
    r = _score(overlapping=0.2)
    assert (r["overlapping_point"], r["center_four_point"]) == (0, 0)
    assert (r["5_sides_left_point"], r["5_sides_right_point"]) == (1, 1)


def test_threshold_is_inclusive():
    assert _score(center_four=0.70)["score"] == 1
    assert _score(center_four=0.6999)["score"] == 0


def test_calibration_undoes_oversampling():
    results = pentagon._apply_calibration(pd.DataFrame([_row(center_four=0.5)]), {"center_four": 2.0}, CONFIG)
    r = results.iloc[0]
    assert r["center_four_center_four_raw"] == 0.5
    assert r["center_four_center_four"] == pytest.approx(2 / 3, abs=1e-6)
    assert r["center_four_center_four"] + r["center_four_not_center_four"] == pytest.approx(1.0, abs=1e-6)


def test_preprocess_returns_a_normalised_central_square(tmp_path):
    pytest.importorskip("torch")
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "page.jpg"
    Image.new("RGB", (600, 800), "white").save(path)
    tensor = pentagon._preprocess(path, {"exif_transpose": True, "resize_short_side": 255, "center_crop": 224,
                                         "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]})
    assert tuple(tensor.shape) == (3, 224, 224)
    assert tensor[0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229, abs=0.02)


def test_missing_path_raises():
    with pytest.raises(ValueError):
        pentagon._collect_image_paths("/no/such/folder")
