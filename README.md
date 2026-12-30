# 面向校园社群的大模型推荐与内容审核平台

人工智能课程综合项目。两人一组，在教师给定基线上修正「注释与实现不一致」问题，并完成超参数验证、推荐与冷启动实验、审核证据回溯、缓存/批处理优化和可解释性界面。

## 快速开始

```powershell
pip install -r requirements.txt
python scripts/gen_data.py --seed 20260101
python scripts/repro.py --experiment all
python app/main.py
```

浏览器访问 `http://127.0.0.1:8000`。默认审核后端是离线 `mock` 规则，不需要 GPU、网络或真实 API Key。

## 主要结果

| 模块 | 结果 |
|---|---|
| LR 网格（5 折 × 3 seed） | 最高 C=1.0 Macro-F1=0.9067；1-SE 选 C=0.1（0.8964） |
| K-Means | k=4，轮廓系数 0.2989 ± 0.0029 |
| 推荐对比 | ItemKNN P@10=0.2153；SocialMF=0.1856；MF=0.1791 |
| 冷启动 | 自然冷 SocialMF=0.025；强制全冷 0.034 → 0.077/0.086 |
| 审核（mock） | Accuracy=0.9200，Macro-F1=0.9147，证据 200/200 |
| 性能（服务端） | P95：0.705 ms → 0.173 ms（约 4.08×） |
| 选做 | 多样性/新颖性；审核空格扰动与归一化恢复 |

全部数字与文件对应关系见 [reports/numbers.csv](reports/numbers.csv)。

## 交付物

- [实验报告 PDF](report/实验报告_黄琮淇_李尚锦.pdf)（18 页，含分工表和 50/50 贡献占比）
- [答辩 PPT](report/答辩PPT_黄琮淇_李尚锦.pptx)（16 页）
- [演示视频录制指南](docs/08_视频录制指南.md)（视频由组员自行录制）
- [项目说明](docs/00_项目说明.md)、[接口约定](docs/01_接口约定.md)、[模块图](docs/02_模块图.md)
- [数据说明书](docs/03_数据说明书.md)、[注释不一致记录](docs/06_注释不一致记录表.md)
- [实验记录](docs/04_实验记录.md)、[复现与数字溯源](docs/07_复现与数字溯源.md)
- [分工与贡献](docs/05_分工与贡献.md)

## 目录

| 路径 | 内容 |
|---|---|
| `data/` | D1 交互、D2 文本、D3 社交、D4 情境 |
| `ml/` | 有监督模型、K-Means、ItemKNN/MF/SocialMF、离线审核客户端 |
| `app/` | FastAPI 后端与单页四功能区前端 |
| `configs/` | 实验配置与固定随机种子 |
| `scripts/` | 数据、实验、压测、核验、制图、报告/PPT 生成 |
| `runs/` | 每个实验的配置、指标、日志、曲线 |
| `reports/` | 教师给定基线结果与数字溯源表 |
| `docs/` | 设计、数据、问题、实验、复现、视频指南与图表 |
| `report/` | 报告源稿、PDF、DOCX、答辩 PPT |

## 运行与复现

```powershell
python scripts/verify_fixes.py
python scripts/repro.py --experiment lr
python scripts/repro.py --experiment kmeans
python scripts/repro.py --experiment recommend
python scripts/repro.py --experiment socialmf
python scripts/repro.py --experiment audit
python scripts/repro.py --experiment bench
python scripts/repro.py --experiment diversity
python scripts/repro.py --experiment robustness
python -m unittest discover -s tests -v
python scripts/make_figures.py
python scripts/build_report.py
python scripts/build_ppt.py
```

## 演示要点

- 推荐流建议用 `u0081` 登录；`u0001` 已读完全部内容，只会显示热门补位。
- 违规文本示例：`专业代写，课程资料包过，加微信`。
- 正常文本示例：`今晚七点图书馆自习，有人一起吗`。
- 发布正常内容后新内容会进入推荐池并清空缓存；README 不再假设“审核通过后未入池”。
- 页面展示推荐理由、证据字段、审核标签、置信度和 `fallback` 标记。

## 边界说明

- 审核结果来自离线 `mock` 规则后端，不是 Qwen/DeepSeek 在线模型成绩；本次没有真实 API Key 评测。
- D2 是模板合成数据且重复较多；审核准确率只用于流程验收。
- 服务为内存原型：没有数据库持久化、鉴权、生产级监控和端到端网络压测。
- 冷启动只有 20 个用户，未做显著性检验；性能数据为单机进程内测量。

## 提交历史

两个 GitHub 账号交替提交，新增 40 次提交（每个账号 20 次），含 feature 分支与带类型前缀的提交信息；完整历史见 `git log`。分工与贡献占比见 [docs/05_分工与贡献.md](docs/05_分工与贡献.md)。
