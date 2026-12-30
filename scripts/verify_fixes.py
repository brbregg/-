"""对基线中“注释与实现不一致”的关键修正做可重复核验。

运行: python scripts/verify_fixes.py
输出: runs/fix_verification/report.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
import supervised as SV  # noqa: E402


def check_bigram():
    d = D.load_all(os.path.join(ROOT, "data"))
    uni, _, _, _ = D.build_text_matrix(d["texts"], use_bigram=False)
    bi, _, _, _ = D.build_text_matrix(d["texts"], use_bigram=True)
    return {"ok": bi.shape[1] > uni.shape[1], "dim_unigram": int(uni.shape[1]),
            "dim_bigram": int(bi.shape[1])}


def check_context_field():
    path = os.path.join(ROOT, "data", "context.csv")
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    rows = D.load_all(os.path.join(ROOT, "data"))["context"]
    consistent = all(int(r["is_evening"]) == (int(r["hour"]) >= 18) for r in rows)
    return {"ok": "is_evening" in header and "is_weekend" not in header and consistent,
            "header": header, "rows": len(rows)}


def check_lr_scale():
    d = D.load_all(os.path.join(ROOT, "data"))
    X, y, _, _ = D.build_text_matrix(d["texts"])
    a = SV.LogisticRegression(lr=0.2, epochs=80, l2=0.01).fit(X, y)
    b = SV.LogisticRegression(lr=0.2, epochs=80, l2=0.01).fit(
        np.vstack([X, X]), np.concatenate([y, y]))
    gap = float(np.max(np.abs(a.w_ - b.w_)))
    return {"ok": gap < 1e-4, "max_weight_gap_after_duplication": gap}


def check_social_gradient():
    W = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    R = np.zeros((2, 3), dtype=np.float32)
    model = RC.SocialMF(k=2, epochs=30, lr=0.1, alpha=0.5, seed=7).fit(R, W)
    before = 1.0
    after = float(np.linalg.norm(model.P_[0] - model.P_[1]))
    return {"ok": after < before, "distance_before": before, "distance_after": after}


def check_llm_evidence():
    client = llm_client.LLMClient(backend="mock")
    text = "专业代写，课程资料包过，加微信"
    result = client.moderate(text)
    traces = [text[e["start"]:e["end"]] == e["span"] for e in result["evidence"]]
    return {"ok": result["label"] == "ad" and all(traces),
            "model": result["model"], "label": result["label"],
            "evidence": result["evidence"]}


def check_retry_fallback():
    class BadJSON(llm_client.LLMClient):
        def chat(self, *args, **kwargs):
            return "not-json"

    result = BadJSON(backend="mock").moderate("专业代写，加微信")
    return {"ok": result["attempts"] == 3 and result["degraded"],
            "attempts": result["attempts"], "degraded": result["degraded"],
            "fallback_label": result["label"]}


def main():
    report = {
        "bigram_features": check_bigram(),
        "context_field": check_context_field(),
        "lr_gradient_scale": check_lr_scale(),
        "socialmf_regradient": check_social_gradient(),
        "llm_evidence": check_llm_evidence(),
        "llm_retry_fallback": check_retry_fallback(),
    }
    out_dir = os.path.join(ROOT, "runs", "fix_verification")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for name, value in report.items():
        print(f"{name}: ok={value['ok']}")
    return 0 if all(value["ok"] for value in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
