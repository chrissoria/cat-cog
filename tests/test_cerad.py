"""Tests for the rubric scoring in cerad_drawn_score. No API calls: catstack.classify is mocked."""

import pandas as pd
import pytest

import catcog
from catcog import cerad
from catcog.cerad import RUBRICS, score_checks


def _frame(shape, rows):
    names = [name for name, _ in RUBRICS[shape]["checks"]]
    return pd.DataFrame([dict(zip(names, r)) for r in rows])


def test_circle_points():
    df = score_checks(_frame("circle", [(1, 1, 1), (1, 1, 0), (1, 0, 0), (0, 1, 1)]), "circle")
    assert df["score"].tolist() == [2, 1, 0, 0]  # no drawing earns nothing
    assert (df["score_max"] == 2).all()


def test_diamond_criteria_independent():
    df = score_checks(_frame("diamond", [(1, 0, 1, 1), (1, 1, 1, 1), (0, 1, 1, 1)]), "diamond")
    assert df["score"].tolist() == [2, 3, 0]


def test_rectangles_strict_rule():
    rows = [
        (1, 1, 1, 1, 1),  # two four-sided shapes, overlap like the original -> 2
        (1, 1, 1, 0, 1),  # wide not four-sided -> overlap point only -> 1
        (1, 0, 1, 1, 1),  # not two shapes: nothing else counts -> 0
        (1, 1, 1, 1, 0),  # four sides only -> 1
    ]
    df = score_checks(_frame("rectangles", rows), "rectangles")
    assert df["score"].tolist() == [2, 1, 0, 1]


def test_cube_strict_and_feature():
    rows = [(1, 0, 1, 1, 1), (1, 1, 1, 1, 1), (1, 1, 1, 0, 0)]
    strict = score_checks(_frame("cube", rows), "cube", cube_strict=True)
    assert strict["score"].tolist() == [0, 4, 2]
    feature = score_checks(_frame("cube", rows), "cube", cube_strict=False)
    # flat drawing: front face and lines count, parallel sides never without 3D
    assert feature["score"].tolist() == [2, 4, 2]


def test_pentagons_012_and_binary():
    rows = [
        (1, 1, 1, 1, 1, 1),  # 2 -> binary 1
        (1, 1, 0, 1, 1, 1),  # five-sided but not overlapping: sides point only -> 1
        (1, 1, 1, 0, 1, 1),  # crossing point only -> 1
        (1, 0, 1, 1, 1, 1),  # one shape -> 0
    ]
    df = score_checks(_frame("pentagons", rows), "pentagons")
    assert df["score"].tolist() == [2, 1, 1, 0]
    assert df["score_binary"].tolist() == [1, 0, 0, 0]


def test_aliases_and_bad_shape():
    assert cerad._resolve_shape("Overlapping Rectangles") == "rectangles"
    assert cerad._resolve_shape("pentagon") == "pentagons"
    with pytest.raises(ValueError):
        cerad._resolve_shape("star")


def test_cerad_drawn_score_end_to_end(monkeypatch):
    seen = {}

    def fake_classify(**kw):
        seen.update(kw)
        n = len(kw["categories"])
        return pd.DataFrame({
            "image_input": ["/x/a.jpg", "/x/b.jpg"],
            **{f"category_{i + 1}": [1, 1] for i in range(n)},
            "processing_status": ["success", "error"],
        })

    monkeypatch.setattr(cerad.catstack, "classify", fake_classify)
    out = catcog.cerad_drawn_score("rectangles", ["/x/a.jpg", "/x/b.jpg"], api_key="k", section="recall")
    assert len(seen["categories"]) == len(RUBRICS["rectangles"]["checks"])
    assert "Memoria" in seen["description"]
    assert seen["add_other"] is False
    assert out["image_file"].tolist() == ["a.jpg", "b.jpg"]
    assert out.loc[0, "score"] == 2
    assert pd.isna(out.loc[1, "score"])  # failed image gets no score
    assert list(out.columns[:3]) == ["image_file", "score", "score_max"]


def test_legacy_route(monkeypatch):
    called = {}
    from catcog import cerad_legacy

    monkeypatch.setattr(cerad_legacy, "cerad_drawn_score_legacy", lambda *a, **k: called.setdefault("yes", True))
    catcog.cerad_drawn_score("circle", [], api_key="k", rubric="legacy")
    assert called.get("yes")
