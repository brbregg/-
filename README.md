# 校园社群大模型推荐与内容审核平台

人工智能课程综合项目。项目在教师给定基线上修正了若干「注释与实现不一致」的问题，并补充了超参数实验、SocialMF 冷启动分析、大模型审核证据回溯、推荐缓存与批处理优化，以及可复现的实验记录。

## 快速开始

```powershell
pip install -r requirements.txt
python scripts/gen_data.py                 # 生成 D1-D4 数据（seed=20260101）
python scripts/repro.py --all              # 复现全部实验，结果写入 runs/
python app/main.py                         # 启动服务：http://127.0.0.1:8000
```

依赖：Python 3.10+、NumPy、FastAPI、Uvicorn。默认使用 `mock` 离线规则后端，不需要 GPU、网络或大模型 API Key。

## 目录

| 路径 | 内容 |
|---|---|
| `data/` | D1 交互、D2 文本、D3 社交、D4 情境数据 |
| `ml/` | 有监督模型、K-Means、ItemKNN/MF/SocialMF、离线大模型客户端 |
| `app/` | FastAPI 后端与单页四功能区前端 |
| `configs/` | 每个实验的固定随机种子与超参数 |
| `scripts/` | 数据生成、实验、压测、核验脚本 |
| `runs/` | 每次实验的配置快照、指标、日志与曲线 |
| `reports/` | 教师给定基线结果与本项目数字溯源表 |
| `docs/` | 数据说明、接口约定、模块图、不一致记录与实验记录 |

## 基线修正

基线中最关键的问题包括：推荐候选过滤条件取反、SocialMF 社交正则符号写反、逻辑回归梯度没有按样本平均、文本特征缺少二元项、D4 字段名与含义不符、大模型证据抽取未使用命中词、mock 配置错拿 local 参数，以及审核缺少解析重试与离线降级。逐条位置、依据与验证方式见 `docs/06_注释不一致记录表.md`。

## 实验入口

```powershell
python scripts/repro.py --experiment lr
python scripts/repro.py --experiment kmeans
python scripts/repro.py --experiment socialmf
python scripts/repro.py --experiment audit
python scripts/repro.py --experiment bench
python scripts/repro.py --experiment diversity
```

实验输出目录为 `runs/<exp_id>/`，包含 `config.json`、`metrics.json`、`log.txt` 和必要的 CSV 曲线。`reports/numbers.csv` 登记报告数字与实验产物的对应关系。

## 演示页面

1. 登录：输入 `u0001`（或任意有效用户编号）。
2. 发布：输入违规广告或正常内容，查看审核标签、证据片段与是否放行。
3. 推荐流：刷新后查看推荐理由、证据字段与热门补位标记。
4. 审核记录：查看最近审核结果及证据。

默认审核后端是离线规则替身 `mock`，结果只用于课程离线演示；接入真实模型时通过 `LLM_BACKEND`、`LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY` 切换，不属于本次已实测范围。
