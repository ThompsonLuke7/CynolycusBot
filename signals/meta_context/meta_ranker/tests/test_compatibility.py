import pandas as pd
import pytest

from signals.meta_context.meta_ranker.compatibility import check_import, quality_coverage


def test_separate_folds_even_if_older_scores_pass(tmp_path):
    x = pd.DataFrame(dict(timestamp=[1, 1, 2, 2], fold=[0, 0, 1, 1], entity=["A","B"]*2,
                          score=[.40, .20, .38, .20]))
    path = tmp_path / "meta_L2_20"
    path.mkdir()
    x.to_parquet(path / "oof.parquet")
    result = check_import(tmp_path, {"meta_L2_20": {}})
    assert result["incompatible"] == ["meta_L2_20"]
    assert [r["passing_dates"] for r in result["coverage"]["meta_L2_20"]] == [1, 0]
    assert quality_coverage(x, .35)[1]["passing_rows"] == 1
    with pytest.raises(ValueError):
        quality_coverage(pd.concat([x,x]))
    with pytest.raises(ValueError):
        quality_coverage(x.assign(score=float("nan")))


def test_real_import_path_warns_and_preserves_scores(tmp_path, capsys):
    import json
    from strategies.model_training.retrain.common import config_hash, pack
    from strategies.model_training.retrain.import_results import import_tar
    from strategies.model_training.retrain.meta import CONFIG
    root = tmp_path / "meta_ranker"
    folder = root / "meta_L2_20"
    folder.mkdir(parents=True)
    x = pd.DataFrame(dict(timestamp=[1, 1], entity=["A","B"], score=[.2,.3], fold=[0,0]))
    x.to_parquet(folder / "oof.parquet")
    (root / "results.json").write_text(json.dumps(dict(unit="meta_ranker", config_hash=config_hash(CONFIG),
                                                        variants={"meta_L2_20": {}})))
    out = import_tar(pack(root, tmp_path / "results.tar"), tmp_path / "imported")
    assert "incompatible" in capsys.readouterr().out
    assert json.loads((out / "quality_preflight.json").read_text())["incompatible"] == ["meta_L2_20"]
    pd.testing.assert_frame_equal(x, pd.read_parquet(out / "meta_L2_20" / "oof.parquet"))
