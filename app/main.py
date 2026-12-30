"""校园社群大模型推荐与审核平台后端。

启动：python app/main.py -> http://127.0.0.1:8000
页面：登录 / 发布 / 推荐流 / 审核记录
"""
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U = len(DATA["users"])
R = D.build_matrix(DATA["inter"], N_U, len(DATA["items"]))
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

CATEGORY_KEYWORDS = {
    "课程资料": ("课", "作业", "考试", "资料", "图书馆", "自习", "论文", "复习", "答案", "教材"),
    "讲座信息": ("讲座", "宣讲", "报告会", "论坛", "沙龙"),
    "社团活动": ("社团", "招新", "活动", "报名", "志愿", "比赛", "球赛"),
    "二手交易": ("二手", "转让", "闲置", "出售", "交易", "转出"),
    "失物招领": ("寻物", "丢了", "丢失", "拾到", "捡到", "招领", "钥匙", "校园卡"),
}

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": [], "fresh": []}
SIM_EPS = 1e-9


def _known_users():
    return {u["user_id"] for u in DATA["users"]}


def _infer_category(text):
    for category, words in CATEGORY_KEYWORDS.items():
        if any(word in text for word in words):
            return category
    return "社团活动"


def _category_counts(i):
    counts = {}
    for j in np.where(R[i] > 0)[0]:
        category = DATA["items"][int(j)]["category"]
        counts[category] = counts.get(category, 0) + 1
    return counts


def _build_reason(i, j, fallback, is_fresh, score, fresh_meta=None, read=None):
    """生成面向用户的解释以及可回查的证据字段。"""
    if read is None:
        read = np.where(R[i] > 0)[0]
    counts = _category_counts(i)
    item = DATA["items"][int(j)]
    category = item["category"]
    cat_count = counts.get(category, 0)

    if is_fresh:
        evidence = {
            "basis": "fresh",
            "item_id": item["item_id"],
            "published_at": (fresh_meta or {}).get("published_at"),
            "user_category_interactions": cat_count,
        }
        fact = (f"这是刚发布的新内容，你历史有 {cat_count} 次同类交互"
                if cat_count else "这是站内刚发布的新内容，按新鲜度优先展示")
    elif fallback:
        popularity = int(R[:, int(j)].sum())
        evidence = {"basis": "popularity", "popularity": popularity}
        fact = f"当前未读候选不足，该内容全站累计交互 {popularity} 次，按热度补位"
    else:
        evidence = {"category": category}
        matched = None
        if len(read) and ENGINE.get("rec") is not None and hasattr(ENGINE["rec"], "S_"):
            sims = np.asarray(ENGINE["rec"].S_[int(j), read]).ravel()
            if len(sims) and float(sims.max()) > SIM_EPS:
                pos = int(np.argmax(sims))
                matched = (int(read[pos]), round(float(sims[pos]), 4))
        if matched is not None:
            other, similarity = matched
            evidence = {
                "basis": "item_knn",
                "matched_item_id": DATA["items"][other]["item_id"],
                "matched_title": DATA["items"][other]["title"],
                "similarity": similarity,
            }
            fact = f"它与你交互过的《{DATA['items'][other]['title']}》物品相似度为 {similarity:.2f}"
        elif cat_count > 0:
            evidence = {"basis": "category", "user_category_interactions": cat_count}
            fact = f"你历史有 {cat_count} 次《{category}》类交互，该内容与你的偏好同类"
        else:
            evidence = {"basis": "model_score", "score": round(float(score), 4)}
            fact = f"按物品协同过滤预测分 {round(float(score), 4):.3f} 选出"

    reason = ENGINE["llm"].explain(f"u{i + 1:04d}", item["title"], fact)
    return reason, evidence


def _build_recommend(user_id, k, S):
    i = int(user_id[1:]) - 1
    read = np.where(R[i] > 0)[0]
    fresh_cols = {int(item["col"]) for item in ENGINE["fresh"]}
    seq = []
    used = set()

    # 最多两个新鲜探索位，帮助刚通过审核的新内容进入冷启动推荐流。
    if k >= 5 and ENGINE["fresh"]:
        for fresh in ENGINE["fresh"][:min(2, k)]:
            col = int(fresh["col"])
            if col in used:
                continue
            used.add(col)
            seq.append((col, "fresh", fresh))
            if len(seq) >= k:
                break

    for raw_j in np.argsort(S[i])[::-1]:
        j = int(raw_j)
        if len(seq) >= k:
            break
        if j in used or j in fresh_cols or R[i, j] > 0:
            continue
        used.add(j)
        seq.append((j, "normal", None))

    # 如果旧候选不够，把剩余新内容也放进来。
    for fresh in ENGINE["fresh"]:
        if len(seq) >= k:
            break
        col = int(fresh["col"])
        if col in used:
            continue
        used.add(col)
        seq.append((col, "fresh", fresh))

    # 最后用全站热门补足，逐条标记为 fallback。
    if len(seq) < k:
        for raw_j in np.argsort(R.sum(axis=0))[::-1]:
            j = int(raw_j)
            if len(seq) >= k:
                break
            if j in used:
                continue
            used.add(j)
            seq.append((j, "popular", None))

    out = []
    for j, kind, fresh_meta in seq[:k]:
        item = DATA["items"][j]
        is_fresh = kind == "fresh"
        is_fallback = kind == "popular"
        score = 0.0 if is_fresh else float(S[i, j])
        reason, evidence = _build_reason(
            i, j, is_fallback, is_fresh, score, fresh_meta, read=read)
        out.append({
            "item_id": item["item_id"],
            "title": item["title"],
            "category": item["category"],
            "score": round(score, 4),
            "fallback": is_fallback,
            "reason": reason,
            "evidence": evidence,
        })
    return out


@app.on_event("startup")
def _warm():
    started = time.perf_counter()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["warm_sec"] = round(time.perf_counter() - started, 3)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in _known_users():
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """先审核，标签为 normal 的内容才进入推荐池。"""
    global R
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    result = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **result})
    if result["label"] != "normal":
        return {"audit": result, "published": False}

    category = (body.get("category") or "").strip() or _infer_category(text)
    title = (body.get("title") or "").strip() or text[:24]
    col = R.shape[1]
    item_id = f"i{col + 1:04d}"
    DATA["items"].append({
        "item_id": item_id,
        "title": title,
        "category": category,
        "owner_id": "runtime",
        "created_ts": 0,
    })
    R = np.pad(R, ((0, 0), (0, 1)))
    if ENGINE.get("rec") is not None and hasattr(ENGINE["rec"], "S_"):
        ENGINE["rec"].S_ = np.pad(ENGINE["rec"].S_, ((0, 1), (0, 1)))
    ENGINE["fresh"].append({
        "col": col,
        "item_id": item_id,
        "category": category,
        "title": title,
        "text": text,
        "published_at": int(time.time()),
    })
    ENGINE["cache"].clear()
    return {"audit": result, "published": True, "item_id": item_id, "category": category}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    if user_id not in _known_users():
        raise HTTPException(404, "user not found")
    if k < 1 or k > 50:
        raise HTTPException(400, "k must be between 1 and 50")
    cache_key = f"{user_id}:{k}"
    if cache_key in ENGINE["cache"]:
        return JSONResponse(ENGINE["cache"][cache_key])
    S = ENGINE["rec"].score(R)
    out = _build_recommend(user_id, k, S)
    ENGINE["cache"][cache_key] = out
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {
        "users": N_U,
        "items": len(DATA["items"]),
        "interactions": len(DATA["inter"]),
        "llm_backend": ENGINE["llm"].backend,
        "llm_model": ENGINE["llm"].model,
        "fresh_items": len(ENGINE["fresh"]),
        "cache_size": len(ENGINE["cache"]),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
