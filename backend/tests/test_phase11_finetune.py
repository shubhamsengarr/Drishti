"""Phase 11: deskew ships off (cause of the regression found, fix not yet validated); the fine-tuned reranker is NOT shipped."""
import json
from pathlib import Path

from backend.app.config import Settings

RES = Path(__file__).resolve().parents[2] / "eval" / "results"


def test_shipped_defaults():
    s = Settings(_env_file=None)
    assert s.deskew_enabled is False                     # built and measured, not yet trusted as a default
    assert s.ocr_quality_gate is True and s.ocr_conf_min == 0.30
    assert s.rerank_model == "BAAI/bge-reranker-v2-m3"  # the fine-tune is a negative result for deployment
    assert s.refusal_threshold == -3.75               # Phase 16: moved from -3.5 (+2 correct answers, margin 0.55)


def test_deskew_diagnosis_is_recorded_without_personal_data():
    raw = (RES / "phase11_deskew_diag.json").read_text(encoding="utf-8")
    d = json.loads(raw)
    assert "@" not in raw and "sunny" not in raw.lower()
    assert d["boxes"]["rotated, bicubic (as shipped in Phase 10)"][0]["text"] == "APVOCAZE"
    assert d["decision"].startswith("deskew_enabled defaults to False")


def test_finetune_log_shows_early_stopping_on_validation_only():
    ft = json.loads((RES / "phase11_finetune.json").read_text(encoding="utf-8"))
    assert ft["stopped_early"] and 0 < ft["best"]["step"] < ft["curve"][-1]["step"]
    assert ft["best"]["val_auc"] == max(c["val_auc"] for c in ft["curve"])
    assert ft["gpu_peak_allocated_gib"] < 4.0
    assert set(ft["curve"][0]) >= {"val_loss", "val_auc", "train_probe_auc"}     # no test metric was ever computed during training


def test_summary_states_the_decision_with_the_numbers():
    cmp_ = json.loads((RES / "phase11_compare.json").read_text(encoding="utf-8"))
    text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
    assert "**Decision: keep the pretrained reranker.**" in text
    t = cmp_["sets"]["test"]
    assert f"{t['pretrained']['auc']:.3f} -> {t['finetuned']['auc']:.3f}" in text
    assert cmp_["thresholds"]["pretrained"] == -3.5 and cmp_["thresholds"]["finetuned"] > 0


def test_phase12_calibration_set_is_separate_and_the_decision_is_recorded():
    import eval.documents_calib as C
    import eval.documents_train as T
    import eval.documents_train2 as T2
    from eval import documents as D
    calib = {d.id for d in C.CALIB_DOCS}
    others = {d.id for d in D.DOCS} | {d.id for d in T.TRAIN_DOCS} | {d.id for d in T2.DOCS2}
    assert not (calib & others)                                   # never trained on, never part of the reported comparison
    cal = json.loads((RES / "phase12_calibration.json").read_text(encoding="utf-8"))
    fin = json.loads((RES / "phase12_final.json").read_text(encoding="utf-8"))
    assert cal["models"]["finetuned"]["operating_threshold"] >= cal["models"]["finetuned"]["optimum"]
    shipped = fin["pretrained at -3.5 (shipped)"]
    primary = fin["fine-tuned at the calibration operating point (primary)"]
    assert primary["correct"] < shipped["correct"]                # the pre-registered rule loses on the held-out test
    text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
    assert "**Decision: the pretrained reranker stays deployed.**" in text
    assert f"{shipped['correct']}/{shipped['answerable']}" in text and f"{primary['correct']}/{primary['answerable']}" in text


def test_nothing_live_points_at_the_fine_tuned_reranker():
    """The deployed system is the pretrained reranker at -3.5, from every source the server reads its settings from."""
    import re

    from backend.app.config import get_settings

    root = Path(__file__).resolve().parents[2]
    s = get_settings()                                    # what the server actually runs with (.env included)
    assert s.rerank_model == "BAAI/bge-reranker-v2-m3" and s.refusal_threshold == -3.75
    for f in (".env", ".env.example"):
        p = root / f
        if p.exists():
            text = p.read_text(encoding="utf-8")
            assert re.search(r"^RERANK_MODEL=BAAI/bge-reranker-v2-m3$", text, re.M), f
            assert re.search(r"^REFUSAL_THRESHOLD=-3\.75$", text, re.M), f
    for py in (root / "backend" / "app").rglob("*.py"):
        assert "bge-reranker-v2-m3-drishti" not in py.read_text(encoding="utf-8"), py


def test_summary_records_the_threshold_transfer_finding():
    tr = json.loads((RES / "phase12_transfer.json").read_text(encoding="utf-8"))
    text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
    assert "## Reranker fine-tuning (Phases 9-12): the finding" in text
    assert tr["finetuned"]["spread"] > 3 * tr["pretrained"]["spread"]
    assert "**Deployed: the pretrained BAAI/bge-reranker-v2-m3 at REFUSAL_THRESHOLD = -3.5.**" in text
    assert "+5.86" in text
