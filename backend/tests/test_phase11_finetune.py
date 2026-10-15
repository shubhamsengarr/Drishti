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
    assert s.refusal_threshold == -3.5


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
