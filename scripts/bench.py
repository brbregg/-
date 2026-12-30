"""推荐接口性能压测：重复计算、缓存未命中构建、缓存命中与批处理。

该脚本测量服务端进程内耗时（不含浏览器/网络传输），使用与 app/main.py
相同的函数。若环境未安装 FastAPI，会注入最小的接口桩，仅用于离线计时。
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _ensure_fastapi():
    try:
        import fastapi  # noqa: F401
        return
    except ImportError:
        pass

    fastapi = types.ModuleType("fastapi")

    class HTTPException(Exception):
        def __init__(self, status_code, detail=None):
            self.status_code = status_code
            self.detail = detail

    class FastAPI:
        def __init__(self, *args, **kwargs):
            pass

        def mount(self, *args, **kwargs):
            return None

        def get(self, *args, **kwargs):
            return lambda fn: fn

        def post(self, *args, **kwargs):
            return lambda fn: fn

        def on_event(self, *args, **kwargs):
            return lambda fn: fn

    fastapi.FastAPI = FastAPI
    fastapi.HTTPException = HTTPException
    responses = types.ModuleType("fastapi.responses")

    class Response:
        def __init__(self, content=None, *args, **kwargs):
            self.content = content

    responses.HTMLResponse = Response
    responses.JSONResponse = Response
    staticfiles = types.ModuleType("fastapi.staticfiles")

    class StaticFiles:
        def __init__(self, *args, **kwargs):
            pass

    staticfiles.StaticFiles = StaticFiles
    fastapi.responses = responses
    fastapi.staticfiles = staticfiles
    sys.modules.update({
        "fastapi": fastapi,
        "fastapi.responses": responses,
        "fastapi.staticfiles": staticfiles,
    })


def _load_app():
    _ensure_fastapi()
    path = ROOT / "app" / "main.py"
    spec = importlib.util.spec_from_file_location("campus_app_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._warm()
    return module


def _p95(values):
    return round(float(np.percentile(values, 95)), 3)


def _summary(values):
    values = list(values)
    return {
        "n": len(values),
        "avg_ms": round(float(np.mean(values)), 3),
        "p50_ms": round(float(np.percentile(values, 50)), 3),
        "p95_ms": _p95(values),
        "max_ms": round(float(np.max(values)), 3),
    }


def run(cfg: dict, out_dir: Path, log) -> dict:
    main = _load_app()
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    n_users = main.N_U
    requests = int(cfg.get("n_requests", 100))
    users = [f"u{int(rng.integers(1, n_users + 1)):04d}" for _ in range(requests)]
    warm_users = list(dict.fromkeys(users))[:int(cfg.get("n_warm_users", 50))]

    def measure(fn):
        values = []
        for user in users:
            started = time.perf_counter()
            fn(user)
            values.append((time.perf_counter() - started) * 1000)
        return _summary(values)

    # 1) 优化前：每个请求重新计算打分矩阵（recompute=1 仅用于对照计时）。
    main.ENGINE["cache"].clear()
    before = measure(lambda uid: main.recommend(uid, k=10, recompute=1))
    log(f"recompute(优化前对照): p95={before['p95_ms']}ms")

    # 2) 优化后缓存未命中：复用预热的 S，但仍要构建推荐与解释。
    main.ENGINE["cache"].clear()
    compute = measure(lambda uid: main.recommend(uid, k=10, nocache=1))
    log(f"compute(缓存未命中): p95={compute['p95_ms']}ms")

    # 预热指定用户，测缓存命中。
    for user in warm_users:
        main.recommend(user, k=10)
    hit_users = [f"u{int(rng.integers(1, n_users + 1)):04d}" for _ in range(requests)]
    hit_values = []
    for user in hit_users:
        started = time.perf_counter()
        main.recommend(user, k=10)
        hit_values.append((time.perf_counter() - started) * 1000)
    cache_hit = _summary(hit_values)
    log(f"cache_hit(缓存命中): p95={cache_hit['p95_ms']}ms")

    # 3) 批处理：一个请求内返回 20 个用户，共享打分矩阵。
    batch_users = [f"u{i + 1:04d}" for i in range(int(cfg.get("n_batch_users", 20)))]
    batch_times = []
    for _ in range(int(cfg.get("n_batch_rounds", 20))):
        main.ENGINE["cache"].clear()
        started = time.perf_counter()
        main.recommend_batch(",".join(batch_users), k=10, nocache=1)
        batch_times.append((time.perf_counter() - started) * 1000)
    batch = {
        "n_users": len(batch_users),
        "rounds": len(batch_times),
        "total_ms": _summary(batch_times),
        "per_user_ms": round(float(np.mean(batch_times)) / len(batch_users), 4),
    }
    log(f"batch({len(batch_users)} 用户): p95={batch['total_ms']['p95_ms']}ms, "
        f"per_user={batch['per_user_ms']}ms")

    speedup = None
    if cache_hit["p95_ms"] and before["p95_ms"]:
        speedup = round(before["p95_ms"] / cache_hit["p95_ms"], 2)

    result = {
        "scope": "服务端进程内计时，不含浏览器渲染与网络传输；cache_hit 含响应对象构造。",
        "before_recompute": before,
        "after_compute": compute,
        "after_cache_hit": cache_hit,
        "batch": batch,
        "p95_speedup_recompute_to_cache_hit": speedup,
        "notes": "recompute 为优化前路径的对照（每请求重算打分矩阵）；"
                 "compute 为优化后的首次构建，cache_hit 为相同用户再次请求。"
    }
    (out_dir / "bench.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()
    cfg = {"seed": args.seed, "n_requests": args.requests}
    out_dir = ROOT / "runs" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run(cfg, out_dir, print)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
