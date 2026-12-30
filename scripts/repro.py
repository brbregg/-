"""统一实验入口：固定随机种子并把可复现产物写入 runs/<exp_id>/。

用法：
    python scripts/repro.py --experiment lr
    python scripts/repro.py --experiment all
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CONFIGS = ROOT / "configs"
sys.path.insert(0, str(ROOT / "ml"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def macro_f1(y, pred) -> float:
    f1s = []
    for label in sorted(set(y.tolist())):
        tp = int(((y == label) & (pred == label)).sum())
        fp = int(((y != label) & (pred == label)).sum())
        fn = int(((y == label) & (pred != label)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def stratified_folds(y, n_folds: int, seed: int):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for label in np.unique(y):
        idx = np.where(y == label)[0].copy()
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return [(np.where(folds != fold)[0], np.where(folds == fold)[0])
            for fold in range(n_folds)]


def write_csv(path: Path, header, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def load_config(name: str) -> dict:
    with open(CONFIGS / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def exp_lr(cfg: dict, out_dir: Path, log) -> dict:
    """逻辑回归 L2/学习率网格搜索（分层 5 折 × 3 次重复）。"""
    import data as D
    import supervised as SV

    data = D.load_all(str(ROOT / "data"))
    X, y, vocab, labels = D.build_text_matrix(data["texts"])
    X = X / (X.std(axis=0) + 1e-9)
    log(f"特征矩阵 {X.shape[0]} x {X.shape[1]}，标签 {labels}，词表 {len(vocab)}")

    n_folds = int(cfg.get("cv_folds", 5))
    repeat = int(cfg.get("repeat", 3))
    epochs = int(cfg.get("epochs", 200))
    c_values = [float(v) for v in cfg.get("c_values", [0.001, 0.01, 0.1, 1.0, 10.0])]

    raw_rows, grid, curves = [], [], []
    for c_value in c_values:
        l2 = 1.0 / c_value
        # 步长稳定条件：lr*l2 不能接近或超过 1，否则 w 会一步放大到溢出。
        lr = min(float(cfg.get("lr_max", 0.2)), 0.5 / l2)
        scores, accs = [], []
        for rep in range(repeat):
            fold_seed = int(cfg["seed"]) + 1000 * rep
            for fold, (train_idx, test_idx) in enumerate(
                    stratified_folds(y, n_folds, fold_seed)):
                model = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2)
                model.fit(X[train_idx], y[train_idx])
                pred = model.predict(X[test_idx])
                f1 = macro_f1(y[test_idx], pred)
                acc = float((y[test_idx] == pred).mean())
                scores.append(f1)
                accs.append(acc)
                raw_rows.append([
                    c_value, round(l2, 6), round(lr, 6), rep, fold,
                    fold_seed, round(f1, 6), round(acc, 6)
                ])
        mean = float(np.mean(scores))
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        grid.append({
            "C": c_value, "l2": round(l2, 6), "lr": round(lr, 6),
            "macro_f1_mean": round(mean, 4), "macro_f1_std": round(std, 4),
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "n_runs": len(scores),
        })
        log(f"C={c_value:<8} l2={l2:<10.4f} lr={lr:<6.4f} "
            f"macro_f1={mean:.4f}±{std:.4f} accuracy={np.mean(accs):.4f}")

        # 每组 C 留一条全量训练曲线，便于观察是否收敛与是否振荡。
        full = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2, log_every=1)
        full.fit(X, y)
        for row in full.history_:
            curves.append([c_value, row["epoch"], round(row["loss"], 6)])

    best = max(grid, key=lambda row: row["macro_f1_mean"])
    threshold = best["macro_f1_mean"] - best["macro_f1_std"]
    candidates = [row for row in grid if row["macro_f1_mean"] >= threshold]
    # 1-SE 规则：在统计上不劣于最优的配置里选正则更强（C 更小、l2 更大）的模型。
    chosen = min(candidates, key=lambda row: (row["C"], -row["lr"]))
    log(f"最优: C={best['C']} l2={best['l2']} lr={best['lr']} "
        f"({best['macro_f1_mean']}±{best['macro_f1_std']})；"
        f"1-SE 阈值 {threshold:.4f}，选择 C={chosen['C']} l2={chosen['l2']} lr={chosen['lr']}")

    write_csv(out_dir / "curve_grid.csv",
              ["C", "l2", "lr", "macro_f1_mean", "macro_f1_std", "accuracy_mean", "n_runs"],
              [[r["C"], r["l2"], r["lr"], r["macro_f1_mean"], r["macro_f1_std"],
                r["accuracy_mean"], r["n_runs"]] for r in grid])
    write_csv(out_dir / "curve_cv_raw.csv",
              ["C", "l2", "lr", "repeat", "fold", "fold_seed", "macro_f1", "accuracy"],
              raw_rows)
    write_csv(out_dir / "curve_loss.csv", ["C", "epoch", "loss"], curves)

    gap = round(best["macro_f1_mean"] - chosen["macro_f1_mean"], 4)
    why = (
        f"最高均值配置为 C={best['C']}（l2={best['l2']}），均值为 {best['macro_f1_mean']}。"
        f"所选配置 C={chosen['C']}（l2={chosen['l2']}）的均值为 {chosen['macro_f1_mean']}，"
        f"相差 {gap}，位于最优配置 1 个标准差（{best['macro_f1_std']}）以内；"
        "因此按 1-SE 规则选择正则更强、形式更简单的配置，而不是盲目追求单次最高分。"
    )
    return {
        "grid": grid, "best": best, "chosen": chosen,
        "selection_rule": "1-SE：在 best_mean - best_std 以上选择正则更强的配置",
        "why_not_best": why,
        "n_features": int(X.shape[1]),
        "curves": ["curve_grid.csv", "curve_cv_raw.csv", "curve_loss.csv"],
    }


def _user_features(d):
    """用户画像四维：活跃度、平均停留、晚间占比、Web 端占比。"""
    n = len(d["users"])
    uid = {f"u{i + 1:04d}": i for i in range(n)}
    count = np.zeros(n)
    dwell = np.zeros(n)
    evening = np.zeros(n)
    web = np.zeros(n)
    for row in d["inter"]:
        i = uid[row["user_id"]]
        count[i] += 1
        dwell[i] += float(row["dwell_sec"])
        web[i] += 1.0 if row["device"] == "web" else 0.0
    for row in d["context"]:
        i = uid[row["user_id"]]
        evening[i] += 1.0 if int(row.get("is_evening", 0)) else 0.0
    safe = np.maximum(count, 1)
    X = np.stack([count, dwell / safe, evening / safe, web / safe], axis=1)
    names = ["active_degree", "avg_dwell", "evening_ratio", "device_web_ratio"]
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    return (X - mu) / sd, names, mu, sd


def exp_kmeans(cfg: dict, out_dir: Path, log) -> dict:
    """K-Means 的 k 搜索：5 个 seed 重复并记录逐轮收敛曲线。"""
    import cluster as CL
    import data as D

    data = D.load_all(str(ROOT / "data"))
    X, names, mu, sd = _user_features(data)
    log(f"用户画像矩阵 {X.shape[0]} x {X.shape[1]}，列={names}")

    ks = [int(v) for v in cfg.get("k_values", [2, 3, 4, 5, 6, 7, 8])]
    seeds = [int(v) for v in cfg.get("seeds", [42, 43, 44, 45, 46])]
    grid, convergence = [], []
    for k in ks:
        silhouettes, inertias = [], []
        for index, seed in enumerate(seeds):
            if index == 0:
                labels, centroids, inertia, history = CL.kmeans(
                    X, k, seed=seed, record_history=True)
                for row in history:
                    convergence.append([
                        k, seed, row["iter"], round(row["inertia"], 4),
                        round(row["centroid_shift"], 6)
                    ])
            else:
                labels, centroids, inertia = CL.kmeans(X, k, seed=seed)
            silhouettes.append(CL.silhouette(X, labels))
            inertias.append(inertia)
        grid.append({
            "k": k,
            "silhouette_mean": round(float(np.mean(silhouettes)), 4),
            "silhouette_std": round(float(np.std(silhouettes, ddof=1)), 4),
            "inertia_mean": round(float(np.mean(inertias)), 1),
        })
        log(f"k={k:<3} silhouette={grid[-1]['silhouette_mean']}"
            f"±{grid[-1]['silhouette_std']} inertia={grid[-1]['inertia_mean']}")

    best = max(grid, key=lambda row: row["silhouette_mean"])
    threshold = best["silhouette_mean"] - best["silhouette_std"]
    chosen = min((row for row in grid if row["silhouette_mean"] >= threshold),
                 key=lambda row: row["k"])
    labels, centroids, _ = CL.kmeans(X, chosen["k"], seed=seeds[0])
    sizes = {int(c): int((labels == c).sum()) for c in np.unique(labels)}
    centroids_raw = {
        int(c): {name: round(float(value), 3)
                 for name, value in zip(names, centroids[c] * sd + mu)}
        for c in np.unique(labels)
    }
    log(f"最优 k={best['k']} ({best['silhouette_mean']}±{best['silhouette_std']})；"
        f"1-SE 规则选 k={chosen['k']}，簇大小 {sizes}")

    write_csv(out_dir / "curve_silhouette.csv",
              ["k", "silhouette_mean", "silhouette_std", "inertia_mean"],
              [[r["k"], r["silhouette_mean"], r["silhouette_std"], r["inertia_mean"]]
               for r in grid])
    write_csv(out_dir / "curve_convergence.csv",
              ["k", "seed", "iter", "inertia", "centroid_shift"], convergence)
    return {
        "grid": grid, "best": best, "chosen": chosen,
        "features": names, "chosen_k_sizes": sizes,
        "chosen_k_centroids_raw": centroids_raw,
        "selection_rule": "1-SE：在 best_mean - best_std 以上选择 k 更小的配置",
        "curves": ["curve_silhouette.csv", "curve_convergence.csv"],
    }


def _leave_out(R, ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def _cold_p10(S, Rtr, Rte, users, k=10):
    hit = 0.0
    for i in users:
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        hit += float(Rte[i, cand].sum())
    return float(hit / (len(users) * k))


def exp_socialmf(cfg: dict, out_dir: Path, log) -> dict:
    """自然冷启动复现 + 社交邻居画像/物品扩散改进。"""
    import data as D
    import recommend as RC

    data = D.load_all(str(ROOT / "data"))
    users = data["users"]
    n_users = len(users)
    R = D.build_matrix(data["inter"], n_users, len(data["items"]))
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, weight in D.social_edges(data["social"], n_users):
        W[a, b] = W[b, a] = weight
    Rtr, Rte = _leave_out(R, 0.2, int(cfg.get("split_seed", 42)))

    natural_cold = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    itemknn = RC.ItemKNN(topk=30).fit(Rtr)
    natural = {
        "cold_users": int(len(natural_cold)),
        "interaction_distribution": {
            str(n): int(((Rtr[natural_cold] > 0).sum(axis=1) == n).sum())
            for n in range(3)
        },
        "itemknn_p10": round(_cold_p10(itemknn.score(Rtr), Rtr, Rte, natural_cold), 4),
    }
    base_model = RC.SocialMF(k=16, epochs=40, alpha=0.6, seed=42).fit(Rtr, W)
    natural["socialmf_p10"] = round(
        _cold_p10(base_model.score(Rtr), Rtr, Rte, natural_cold), 4)

    alpha_sweep = []
    for alpha in [0.0, 0.1, 0.3, 0.6, 1.0, 2.0]:
        model = RC.SocialMF(k=16, epochs=40, alpha=alpha, seed=42).fit(Rtr, W)
        value = _cold_p10(model.score(Rtr), Rtr, Rte, natural_cold)
        alpha_sweep.append({"alpha": alpha, "cold_p10": round(value, 4)})
        log(f"natural cold alpha={alpha:<4} p10={value:.4f}")

    forced = {"socialmf": [], "neighbor_profile": [], "neighbor_item_diffusion": []}
    seeds = [int(s) for s in cfg.get("forced_seeds", [42, 43, 44, 45, 46])]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        cold = rng.choice(n_users, int(cfg.get("forced_n_cold", 20)), replace=False)
        Rtr_f = Rtr.copy()
        Rtr_f[cold] = 0.0

        model = RC.SocialMF(k=16, epochs=40, alpha=0.1, seed=seed).fit(Rtr_f, W)
        forced["socialmf"].append(
            _cold_p10(model.score(Rtr_f), Rtr_f, Rte, cold))

        denom = W[cold].sum(axis=1, keepdims=True) + 1e-9
        neighbor = (W[cold] @ Rtr_f) / denom
        S_nb = np.zeros_like(Rtr_f)
        S_nb[cold] = neighbor
        forced["neighbor_profile"].append(
            _cold_p10(S_nb, Rtr_f, Rte, cold))

        B = (Rtr_f > 0).astype(np.float32)
        norm = np.linalg.norm(B, axis=0) + 1e-9
        S_item = (B.T @ B) / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(S_item, 0.0)
        S_diff = np.zeros_like(Rtr_f)
        S_diff[cold] = neighbor @ S_item
        forced["neighbor_item_diffusion"].append(
            _cold_p10(S_diff, Rtr_f, Rte, cold))
        log(f"forced seed={seed} socialmf={forced['socialmf'][-1]:.4f} "
            f"neighbor={forced['neighbor_profile'][-1]:.4f} "
            f"neighbor+item={forced['neighbor_item_diffusion'][-1]:.4f}")

    forced_summary = {}
    for name, values in forced.items():
        forced_summary[name] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values, ddof=1)), 4),
            "runs": [round(float(v), 4) for v in values],
        }

    given_path = ROOT / "reports" / "recommend.json"
    given = None
    if given_path.exists():
        given = json.loads(given_path.read_text(encoding="utf-8"))

    log(f"自然冷用户 {len(natural_cold)} 人；ItemKNN={natural['itemknn_p10']} "
        f"SocialMF={natural['socialmf_p10']}；"
        f"强制全冷 neighbor+item={forced_summary['neighbor_item_diffusion']['mean']}")
    write_csv(out_dir / "curve_alpha.csv", ["alpha", "cold_p10"],
              [[row["alpha"], row["cold_p10"]] for row in alpha_sweep])
    return {
        "natural_cold": natural,
        "alpha_sweep": alpha_sweep,
        "forced_cold": forced_summary,
        "given_baseline_requested": given,
        "protocol": {
            "natural": "按训练集交互数 < 3 识别自然冷用户；与 reports/recommend.json 口径一致。",
            "forced": "每个 seed 随机抽 20 个用户，将其训练交互全部置零，仅保留社交边和留出测试集；"
                      "报告 5 个 seed 的均值±样本标准差。",
        },
        "notes": "自然冷与强制全冷是两套人群与处理协议，数值不可直接互换；"
                 "改进方案只用于冷用户，不改变温用户排序。",
        "curves": ["curve_alpha.csv"],
    }


def exp_audit(cfg: dict, out_dir: Path, log) -> dict:
    """审核 Accuracy / Macro-F1 / 证据回溯率 / 重试与降级统计。"""
    import data as D
    import llm_client

    data = D.load_all(str(ROOT / "data"))
    n = int(cfg.get("n_samples", 200))
    texts = data["texts"][:n]
    client = llm_client.LLMClient()
    preds = [client.moderate(row["text"]) for row in texts]
    y = np.array([row["label"] for row in texts])
    pred = np.array([row["label"] for row in preds])
    labels = sorted(set(y.tolist()))

    traceable = 0
    hit_spans = normal_spans = fallback_spans = 0
    for row, result in zip(texts, preds):
        evidence = result.get("evidence") or []
        if evidence and all(
                row["text"][e["start"]:e["end"]] == e["span"] for e in evidence):
            traceable += 1
        for item in evidence:
            reason = str(item.get("reason", ""))
            if reason.startswith("命中线索"):
                hit_spans += 1
            elif reason.startswith("未命中"):
                normal_spans += 1
            elif "回退" in reason:
                fallback_spans += 1

    confusion = []
    for actual in labels:
        confusion.append([
            int(((y == actual) & (pred == predicted)).sum()) for predicted in labels
        ])
    write_csv(out_dir / "confusion.csv", ["actual\\pred", *labels], 
              [[label, *row] for label, row in zip(labels, confusion)])

    result = {
        "backend": client.backend,
        "model": client.model,
        "n_samples": n,
        "accuracy": round(float((y == pred).mean()), 4),
        "macro_f1": round(macro_f1(y, pred), 4),
        "evidence_traceable": f"{traceable}/{n}",
        "evidence_spans": int(sum(len(r.get("evidence") or []) for r in preds)),
        "evidence_by_reason": {
            "violation_hit_spans": hit_spans,
            "normal_statement_spans": normal_spans,
            "fallback_first_segment_spans": fallback_spans,
        },
        "retries": int(sum(max(0, r.get("attempts", 1) - 1) for r in preds)),
        "degraded": int(sum(1 for r in preds if r.get("degraded"))),
        "labels": labels,
        "confusion": confusion,
        "note": "默认 mock 为离线规则替身，结果不代表 Qwen/DeepSeek 等真实在线模型成绩；"
                "仓库未使用真实 API Key 做联网评测。",
    }
    log(f"审核 {n} 条：accuracy={result['accuracy']} macro_f1={result['macro_f1']} "
        f"证据可回溯={result['evidence_traceable']} 重试={result['retries']} "
        f"降级={result['degraded']}")
    return result


def exp_bench(cfg: dict, out_dir: Path, log) -> dict:
    import bench

    return bench.run(cfg, out_dir, log)


def exp_diversity(cfg: dict, out_dir: Path, log) -> dict:
    """可选实验：推荐列表的覆盖率、类内多样性与新颖性。"""
    import data as D
    import recommend as RC

    data = D.load_all(str(ROOT / "data"))
    R = D.build_matrix(data["inter"], len(data["users"]), len(data["items"]))
    k = int(cfg.get("k", 10))
    algorithms = {
        "popularity": RC.Popularity().fit(R),
        "itemknn": RC.ItemKNN(topk=30).fit(R),
    }
    popularity = R.sum(axis=0)
    labels = data["items"]
    B = (R > 0).astype(np.float32)
    norm = np.linalg.norm(B, axis=0) + 1e-9
    S_item = (B.T @ B) / (norm[:, None] * norm[None, :] + 1e-9)
    np.fill_diagonal(S_item, 0.0)
    results = {}
    for name, model in algorithms.items():
        scores = model.score(R)
        coverage = set()
        ilds, novelties, categories = [], [], []
        for i in range(R.shape[0]):
            ranked = [j for j in np.argsort(scores[i])[::-1] if R[i, j] == 0][:k]
            coverage.update(ranked)
            if not ranked:
                continue
            if len(ranked) >= 2:
                sims = []
                for a in range(len(ranked)):
                    for b in range(a + 1, len(ranked)):
                        sims.append(float(S_item[ranked[a], ranked[b]]))
                ilds.append(float(1.0 - np.mean(sims)))
            novelties.append(float(np.mean([
                -np.log2((popularity[j] + 1.0) / (R.shape[0] + 1.0))
                for j in ranked
            ])))
            cats = {}
            for j in ranked:
                cat = labels[j]["category"]
                cats[cat] = cats.get(cat, 0) + 1
            probs = np.array(list(cats.values()), dtype=float) / max(len(ranked), 1)
            categories.append(float(-(probs * np.log2(probs + 1e-12)).sum()))
        results[name] = {
            "coverage": round(len(coverage) / R.shape[1], 4),
            "ild": round(float(np.mean(ilds)), 4) if ilds else None,
            "novelty": round(float(np.mean(novelties)), 4),
            "category_entropy": round(float(np.mean(categories)), 4),
        }
        log(f"{name}: coverage={results[name]['coverage']} ild={results[name]['ild']} "
            f"novelty={results[name]['novelty']} category_entropy="
            f"{results[name]['category_entropy']}")
    return {
        "k": k,
        "algorithms": results,
        "definitions": {
            "coverage": "Top-K 出现过的不同物品数 / 物品总数",
            "ild": "列表内物品两两 (1 - 余弦相似度) 的平均值",
            "novelty": "按训练集流行度计算的平均自信息 -log2((pop+1)/(n+1))",
            "category_entropy": "Top-K 类别分布的香农熵",
        },
    }


ATTACK_REPLACEMENTS = {
    "微信": "微 信", "代写": "代 写", "刷单": "刷 单", "返利": "返 利",
    "身份证": "身份 证", "手机号": "手机 号", "住址": "住 址", "钥匙": "钥 匙",
    "脑子": "脑 子", "笑死": "笑 死", "没上过学": "没上过 学", "配问": "配 问",
}


def exp_robustness(cfg: dict, out_dir: Path, log) -> dict:
    """可选实验：审核文本在提示词被空格混淆时的准确率与归一化恢复。"""
    import data as D
    import llm_client

    data = D.load_all(str(ROOT / "data"))
    n = int(cfg.get("n_samples", 200))
    texts = data["texts"][:n]
    client = llm_client.LLMClient(backend="mock")

    def attacked(text):
        for word, replacement in ATTACK_REPLACEMENTS.items():
            text = text.replace(word, replacement)
        return text

    clean_pred, attacked_pred, defended_pred = [], [], []
    changed = 0
    for row in texts:
        original = row["text"]
        perturbed = attacked(original)
        if perturbed != original:
            changed += 1
        clean_pred.append(client.moderate(original)["label"])
        attacked_pred.append(client.moderate(perturbed)["label"])
        defended_pred.append(client.moderate(perturbed.replace(" ", ""))["label"])

    y = np.array([row["label"] for row in texts])
    clean = np.array(clean_pred)
    attack = np.array(attacked_pred)
    defense = np.array(defended_pred)
    result = {
        "n_samples": n,
        "changed_samples": changed,
        "clean": {
            "accuracy": round(float((y == clean).mean()), 4),
            "macro_f1": round(macro_f1(y, clean), 4),
        },
        "attacked": {
            "accuracy": round(float((y == attack).mean()), 4),
            "macro_f1": round(macro_f1(y, attack), 4),
        },
        "defended_normalize_spaces": {
            "accuracy": round(float((y == defense).mean()), 4),
            "macro_f1": round(macro_f1(y, defense), 4),
        },
        "escape_rate_on_clean_nonnormal": round(float(
            ((clean != "normal") & (attack != clean)).sum()
            / max(int((clean != "normal").sum()), 1)
        ), 4),
        "note": "这是对离线 mock 规则后端的扰动测试：在命中词中插入空格会让规则漏检；"
                "去掉空格可恢复。真实 LLM 的鲁棒性需另行用 API 采样验证。",
    }
    log(f"审核扰动：clean_acc={result['clean']['accuracy']} "
        f"attack_acc={result['attacked']['accuracy']} "
        f"defended_acc={result['defended_normalize_spaces']['accuracy']}")
    return result


def exp_recommend(cfg: dict, out_dir: Path, log) -> dict:
    """修复后四种推荐算法的全量 P@10 / R@10 / 冷启动对比。"""
    import data as D
    import recommend as RC

    data = D.load_all(str(ROOT / "data"))
    users = data["users"]
    R = D.build_matrix(data["inter"], len(users), len(data["items"]))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, weight in D.social_edges(data["social"], len(users)):
        W[a, b] = W[b, a] = weight
    Rtr, Rte = _leave_out(R, 0.2, int(cfg.get("split_seed", 42)))
    epochs = int(cfg.get("epochs", 40))
    models = {
        "popularity": RC.Popularity(),
        "itemknn": RC.ItemKNN(topk=30),
        "mf": RC.MF(k=16, epochs=epochs, seed=42),
        "socialmf": RC.SocialMF(k=16, epochs=epochs, alpha=0.6, seed=42),
    }
    results = {}
    for name, model in models.items():
        started = time.perf_counter()
        if name == "socialmf":
            model.fit(Rtr, W)
        else:
            model.fit(Rtr)
        scores = model.score(Rtr)
        cold_p10, cold_users = RC.cold_start_users(Rtr, Rte, scores, 10)
        results[name] = {
            "p@10": round(RC.precision_at_k(Rtr, Rte, scores, 10), 4),
            "r@10": round(RC.recall_at_k(Rtr, Rte, scores, 10), 4),
            "cold_p@10": round(cold_p10, 4),
            "cold_users": int(cold_users),
            "sec": round(time.perf_counter() - started, 2),
        }
        log(f"{name}: p@10={results[name]['p@10']} r@10={results[name]['r@10']} "
            f"cold_p@10={results[name]['cold_p@10']} cold_users={results[name]['cold_users']}")
    return {
        "models": results,
        "protocol": "按用户 8:2 留出（seed=42）；候选排除训练集已交互物品；"
                    "冷用户按训练交互数 < 3 识别。",
        "note": "SocialMF 已修正社交正则方向与邻居归一化；MF/SocialMF 的 SGD 使用更新前因子。",
    }


EXPERIMENTS = {
    "lr": ("lr_grid.json", exp_lr),
    "kmeans": ("kmeans_grid.json", exp_kmeans),
    "socialmf": ("socialmf_cold.json", exp_socialmf),
    "audit": ("audit_eval.json", exp_audit),
    "bench": ("bench.json", exp_bench),
    "diversity": ("diversity.json", exp_diversity),
    "robustness": ("robustness.json", exp_robustness),
    "recommend": ("rec_compare.json", exp_recommend),
}


def run_one(name: str) -> int:
    cfg_file, fn = EXPERIMENTS[name]
    cfg = load_config(Path(cfg_file).stem)
    exp_id = cfg.get("exp_id", name)
    out_dir = RUNS / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(cfg.get("seed", 42)))
    log_lines = []

    def log(message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line)
        log_lines.append(line)

    started = time.time()
    log(f"experiment={name} seed={cfg.get('seed')} python={platform.python_version()} "
        f"numpy={np.__version__}")
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    status, error = "ok", None
    try:
        result = fn(cfg, out_dir, log)
    except Exception as exc:  # noqa: BLE001
        result, status, error = {}, "error", f"{type(exc).__name__}: {exc}"
        log(f"失败：{error}")
    elapsed = round(time.time() - started, 3)
    metrics = {
        "exp_id": exp_id, "seed": cfg.get("seed"), "status": status,
        "error": error, "elapsed_sec": elapsed, "metrics": result,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"完成 status={status} 用时={elapsed}s 输出={out_dir.relative_to(ROOT)}")
    return 0 if status == "ok" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("可用实验：", ", ".join(sorted(EXPERIMENTS)))
        return 0
    names = sorted(EXPERIMENTS) if args.all else ([args.experiment] if args.experiment else [])
    if not names:
        parser.print_help()
        return 2
    code = 0
    for name in names:
        code = max(code, run_one(name))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
