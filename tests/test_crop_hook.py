"""Tests for the bring-your-own cropper hook (crop_fn). No API calls: catstack.classify is mocked."""

import inspect

import pandas as pd
import pytest

import catcog
from catcog import cerad
from catcog.crop_hook import apply_crop_fn, merge_crops


def _photos(tmp_path, names):
    src, crops = tmp_path / "photos", tmp_path / "crops"
    src.mkdir()
    crops.mkdir()
    for n in names:
        (src / n).write_bytes(b"photo")
    return src, crops


def _cropper(crops, keep):
    """Fake cropper: writes a crop for photos in `keep`, None (no drawing) for the rest."""
    def crop_fn(path):
        name = path.split("/")[-1]
        if name not in keep:
            return None
        out = crops / name
        out.write_bytes(b"crop")
        return str(out)
    return crop_fn


def test_apply_crop_fn_order_and_none(tmp_path):
    src, crops = _photos(tmp_path, ["b.jpg", "a.jpg"])
    df = apply_crop_fn(src, _cropper(crops, {"a.jpg"}))
    assert df["image_file"].tolist() == ["a.jpg", "b.jpg"]
    assert df["cropped"].tolist() == [1, 0]
    assert df.loc[0, "crop_path"] == str(crops / "a.jpg")
    assert df.loc[1, "crop_path"] is None


def test_apply_crop_fn_rejects_missing_file(tmp_path):
    src, _ = _photos(tmp_path, ["a.jpg"])
    with pytest.raises(FileNotFoundError):
        apply_crop_fn(src, lambda p: str(tmp_path / "nowhere.jpg"))


def test_merge_crops_matches_full_path(tmp_path):
    crops = pd.DataFrame({"image_file": ["a.jpg", "b.jpg", "c.jpg"], "cropped": [1, 0, 1],
                          "crop_path": [str(tmp_path / "x" / "a.jpg"), None, str(tmp_path / "y" / "a.jpg")]})
    scored = pd.DataFrame({"input_data": ["a", "a"], "image_path": [str(tmp_path / "y" / "a.jpg"),
                                                                    str(tmp_path / "x" / "a.jpg")],
                           "score": [1, 2], "processing_status": ["success", "success"]})
    out = merge_crops(scored, crops, {"score": 0})
    assert out["image_file"].tolist() == ["a.jpg", "b.jpg", "c.jpg"]
    assert out["score"].tolist() == [2, 0, 1]   # same crop file name in two folders kept apart
    assert out.loc[1, "processing_status"] == "no_drawing_found"


needs_hook = pytest.mark.skipif("crop_fn" not in inspect.signature(cerad.cerad_drawn_score).parameters,
                                reason="cerad_drawn_score has no crop_fn yet")


def _fake_classify(seen):
    def classify(**kw):
        paths = list(kw["input_data"])
        seen["input"] = paths
        n = len(kw["categories"])
        # as catstack returns them: the bare stem in input_data, the full path in image_path
        return pd.DataFrame({"input_data": [p.split("/")[-1].rsplit(".", 1)[0] for p in paths], "image_path": paths,
                             **{f"category_{i + 1}": [1] * len(paths) for i in range(n)},
                             "processing_status": ["success"] * len(paths)})
    return classify


@needs_hook
def test_crop_fn_scores_crops_and_zero_for_no_drawing(monkeypatch, tmp_path):
    src, crops = _photos(tmp_path, ["a.jpg", "b.jpg", "c.jpg"])
    seen = {}
    monkeypatch.setattr(cerad.catstack, "classify", _fake_classify(seen))
    out = catcog.cerad_drawn_score("circle", src, api_key="k", crop_fn=_cropper(crops, {"a.jpg", "c.jpg"}))
    assert seen["input"] == [str(crops / "a.jpg"), str(crops / "c.jpg")]   # only the crops are sent
    assert out["image_file"].tolist() == ["a.jpg", "b.jpg", "c.jpg"]
    assert out["score"].tolist() == [2, 0, 2]
    assert out["cropped"].tolist() == [1, 0, 1]
    assert out.loc[1, "processing_status"] == "no_drawing_found"
    assert out.loc[1, "drawing_present_earned"] == 0
    assert str(out["score"].dtype) == "Int64"


@needs_hook
def test_crop_fn_all_none_skips_the_model(monkeypatch, tmp_path):
    src, crops = _photos(tmp_path, ["a.jpg", "b.jpg"])
    monkeypatch.setattr(cerad.catstack, "classify", lambda **kw: pytest.fail("model called"))
    out = catcog.cerad_drawn_score("pentagons", src, api_key="k", crop_fn=lambda p: None)
    assert out["score"].tolist() == [0, 0]
    assert out["score_binary"].tolist() == [0, 0]


@needs_hook
def test_crop_fn_needs_cadas_rubric():
    with pytest.raises(ValueError):
        catcog.cerad_drawn_score("circle", [], api_key="k", rubric="legacy", crop_fn=lambda p: p)
