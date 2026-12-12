import sys, types
import pandas as pd
import pytest


@pytest.fixture
def fake_catstack(monkeypatch):
    """catstack stand-in: answers each category from a per-image truth table keyed by role."""
    truth = {  # image -> check -> 'yes' | 'no' | 'border'
        "a.jpg": {"drawing_present": "yes", "closed": "yes", "circular": "yes"},     # clear 2
        "b.jpg": {"drawing_present": "yes", "closed": "yes", "circular": "border"},  # review
        "c.jpg": {"drawing_present": "no", "closed": "no", "circular": "no"},        # clear 0
    }
    names = ["drawing_present", "closed", "circular"]

    def classify(input_data, categories, **kw):
        rows = []
        for img in input_data:
            t = truth[img.split("/")[-1]]
            row = {"image_input": img, "processing_status": "success"}
            for i, c in enumerate(categories):
                low = c.lower()
                name = next(n for n in names if (n == "drawing_present" and "hand-drew" in low)
                            or (n == "closed" and "is closed" in low) or (n == "circular" and "is circular" in low))
                v = t[name]
                if c.startswith("The drawing FAILS"):
                    ans = 1 if v == "no" else 0          # borderline reads as not failing here
                elif c.startswith("CLEARLY"):
                    ans = 1 if v == "yes" else 0
                elif c.startswith("BORDERLINE"):
                    ans = 1 if v == "border" else 0
                else:   # affirm and mirror passes
                    ans = 1 if v in ("yes", "border") else 0
                row[f"category_{i + 1}"] = ans
            rows.append(row)
        df = pd.DataFrame(rows)
        cats = [c for c in df.columns if c.startswith("category_")]
        df[cats] = df[cats].astype("Int64")          # catstack returns nullable integers
        return df

    monkeypatch.setitem(sys.modules, "catstack", types.SimpleNamespace(classify=classify))
    return classify


def test_triage_sorts_clear_and_review(fake_catstack):
    import catcog
    out = catcog.cerad_triage("circle", ["/x/a.jpg", "/x/b.jpg", "/x/c.jpg"], model_source="claude-agent",
                              labels={"a": 1, "b.jpg": 2, "c.jpg": 0},
                              passes=("affirm", "negate", "borderline"))
    r = out.set_index("image_file")
    assert r.loc["a.jpg", "triage"] == "clear" and r.loc["a.jpg", "consensus_score"] == 2
    assert r.loc["c.jpg", "triage"] == "clear" and r.loc["c.jpg", "consensus_score"] == 0
    assert r.loc["b.jpg", "triage"] == "review"
    assert "circular: called borderline" in r.loc["b.jpg", "review_reason"]
    assert (r.loc["b.jpg", "score_min"], r.loc["b.jpg", "score_max"]) == (1, 2)
    assert r.loc["a.jpg", "label_conflict"] == 1 and r.loc["c.jpg", "label_conflict"] == 0
    assert out.triage.tolist()[0] == "review"          # review first, then label conflicts
    assert out.image_file.tolist()[1] == "a.jpg"


def test_negate_pass_reverses_order_and_borderline_shuffles():
    from catcog.triage import _pass_categories
    from catcog.cerad import RUBRICS
    spec = RUBRICS["circle"]
    neg = _pass_categories(spec, "negate", 1)
    assert [n for _, n, _ in neg] == ["circular", "closed", "drawing_present"]
    b1 = [(n, r) for _, n, r in _pass_categories(spec, "borderline", 1)]
    assert sorted(b1) == sorted([(n, r) for n, _ in spec["checks"] for r in ("clear", "borderline")])


def test_default_passes_are_non_substantive(fake_catstack, monkeypatch, tmp_path):
    import catcog, catcog.triage as T
    assert catcog.TRIAGE_PASSES == ("affirm", "negate", "mirror")
    monkeypatch.setattr(T, "_mirrored", lambda paths: list(paths))   # no real image files in the test
    out = catcog.cerad_triage("circle", ["/x/a.jpg", "/x/b.jpg", "/x/c.jpg"], model_source="claude-agent")
    r = out.set_index("image_file")
    assert r.loc["a.jpg", "triage"] == "clear" and r.loc["c.jpg", "triage"] == "clear"
    # b is borderline on circularity: affirm/mirror say yes, negate says "not failing" -> all give 2 -> clear
    assert r.loc["b.jpg", "consensus_score"] == 2


def test_mirrored_flips_images(tmp_path):
    from PIL import Image
    from catcog.triage import _mirrored
    im = Image.new("RGB", (4, 2), "white"); im.putpixel((0, 0), (0, 0, 0)); p = tmp_path / "x.jpg"; im.save(p)
    q = _mirrored([str(p)])[0]
    assert q.endswith("x.jpg") and Image.open(q).getpixel((3, 0))[0] < 128


def test_saturation_entry_point_and_props(fake_catstack, monkeypatch):
    import catcog, catcog.triage as T
    monkeypatch.setattr(T, "_mirrored", lambda paths: list(paths))
    out = catcog.cerad_drawn_score("circle", ["/x/a.jpg", "/x/b.jpg", "/x/c.jpg"], model_source="claude-agent",
                                   saturation=True, saturation_passes=("affirm", "negate", "borderline"))
    r = out.set_index("image_file")
    assert r.loc["a.jpg", "score"] == 2 and r.loc["c.jpg", "score"] == 0
    assert r.loc["b.jpg", "score"] == 2          # passes 2, 2, 1-2 -> median 2
    assert r.loc["b.jpg", "circular_prob"] == pytest.approx((1 + 1 + 0.5) / 3, abs=1e-3)
    assert (out.saturation_draws == 3).all()


def test_passes_are_cached_and_reused(fake_catstack, monkeypatch, tmp_path):
    import catcog, catcog.triage as T
    monkeypatch.setattr(T, "_mirrored", lambda paths: list(paths))
    imgs = ["/x/a.jpg", "/x/b.jpg", "/x/c.jpg"]
    first = catcog.cerad_triage("circle", imgs, model_source="claude-agent", save_directory=str(tmp_path),
                                filename="t.csv", passes=("affirm", "negate", "borderline"))
    assert sorted(p.name for p in tmp_path.glob("t_pass_*.csv")) == ["t_pass_affirm.csv", "t_pass_borderline.csv", "t_pass_negate.csv"]
    monkeypatch.setattr(T, "_run_pass", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should reuse cache")))
    again = catcog.cerad_triage("circle", imgs, model_source="claude-agent", save_directory=str(tmp_path),
                                filename="t.csv", passes=("affirm", "negate", "borderline"))
    assert again.triage.tolist() == first.triage.tolist()
