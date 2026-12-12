import json
from pathlib import Path
from vtgt.cli import main as cli_main


def test_end_to_end_cli_demo_train_eval_index_and_search(tmp_path: Path, capsys):
    work = tmp_path / "run"
    assert cli_main(["create-demo-dataset", "--output-dir", str(work), "--num-images", "12"]) == 0
    assert cli_main(["extract-local", "--work-dir", str(work), "--backbone", "dummy"]) == 0
    assert cli_main([
        "train", "--work-dir", str(work),
        "--feature-mode", "local_only", "--epochs", "4", "--batch-size", "4",
    ]) == 0
    assert (work / "checkpoints" / "best_vtgt.pt").exists()

    assert cli_main(["evaluate", "--work-dir", str(work), "--feature-mode", "local_only"]) == 0
    eval_json = json.loads((work / "eval_report.json").read_text(encoding="utf-8"))
    assert "ndcg_at_k" in eval_json and "map_at_k" in eval_json

    idx_path = work / "app_index.pt"
    img_dir = work / "images"
    query_img = next(img_dir.glob("*.jpg"))
    assert cli_main([
        "index", "--image-dir", str(img_dir), "--checkpoint", str(work / "checkpoints" / "best_vtgt.pt"),
        "--index-path", str(idx_path), "--backbone", "dummy",
    ]) == 0
    assert cli_main([
        "search", "--query-image", str(query_img), "--checkpoint", str(work / "checkpoints" / "best_vtgt.pt"),
        "--index-path", str(idx_path), "--top-k", "3", "--backbone", "dummy",
    ]) == 0
    captured = capsys.readouterr().out
    assert "Top Triplets" in captured or "score" in captured.lower()


def test_cli_builds_only_needed_backbones_for_search_and_extract_global(tmp_path: Path, monkeypatch):
    import vtgt.cli as cli_mod

    work = tmp_path / "iso"
    assert cli_main(["create-demo-dataset", "--output-dir", str(work), "--num-images", "12"]) == 0
    assert cli_main(["extract-local", "--work-dir", str(work), "--backbone", "dummy"]) == 0
    assert cli_main(["train", "--work-dir", str(work), "--feature-mode", "local_only", "--epochs", "2", "--batch-size", "4"]) == 0

    def _forbid(*args, **kwargs):
        raise AssertionError("Unused heavy backbone was loaded!")

    monkeypatch.setattr(cli_mod, "_make_lm_encoder", _forbid)
    idx_path = work / "idx.pt"
    assert cli_main([
        "index", "--image-dir", str(work / "images"), "--checkpoint", str(work / "checkpoints" / "best_vtgt.pt"),
        "--index-path", str(idx_path), "--backbone", "dummy",
    ]) == 0

