# 题目二：显存受限的 GPU 向量检索与 RAG 质量诊断

本项目完整实现《面向 AI 原生系统的智能运维》课程期末作业**题目二**的全部编程任务、GPU 必做实验、对照实验、局部修复与回滚验收。

## 1. 运行环境

- OS: Windows 11
- GPU: NVIDIA GeForce RTX 5060 (8GB VRAM, CUDA 12.8+ / PyTorch cu128)
- Python: 3.12 (`.venv`)
- Embedding 模型: `BAAI/bge-small-zh-v1.5` (GPU FP32, L2 归一化)
- 生成模型: MiniMax `MiniMax-M4` (`reasoning_effort=medium`, `temperature=0.01`, OpenAI 兼容接口)
- 存储: SQLite (`outputs/rag_ops.sqlite`)

配置文件位于 `configs/experiment.yaml`，依赖清单见 `requirements.txt`，环境变量模板见 `.env.example`（复制为 `.env` 并填入 API Key，`.env` 已加入 `.gitignore` 不会被提交）：
```powershell
# 安装依赖（RTX 50 系列需 cu128 版本 PyTorch）
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env
```

## 2. 核心源码入口

- **GPU 检索算法（必做实验 1）**: `src/gpu_retriever.py`
  - `cpu_exact_search`: CPU 精确检索基准 + 日期有效过滤 + 确定性并列打破规则
  - `gpu_full_matrix_search`: GPU 整库相似度矩阵基线
  - `gpu_chunked_search`: 显存预算受限的 GPU 分块流式 Top-K 合并算法（含 H2D / Compute / Merge / E2E 分段计时与峰值显存统计）
- **四阶段 RAG 与数据留痕**: `src/db.py`、`src/rag_pipeline.py`
- **故障注入与可回放实例**: `src/fault_injector.py`
- **基线诊断 vs 智能体多阶段诊断与告警合并**: `src/diagnostics.py`（严格不读取 `data/fault_labels.json`）
- **局部修复与版本回滚**: `src/remediation.py`
- **评测指标**: `src/evaluator.py`

## 3. 一键运行命令

```powershell
# 1. 初始化自编修订文档语料（v1/v2）、dev/test 标注集与 GPU 向量索引快照
.venv\Scripts\python.exe scripts\init_system.py

# 2. 运行 GPU 必做实验（1）：CPU 精确核对 + 日期过滤 + 10万向量显存受限分块检索压测
.venv\Scripts\python.exe scripts\run_gpu_bench.py

# 3. 运行对照实验（2）：同一旧答案的两种来源（旧索引 vs 上下文丢弃）及最小干预定位
.venv\Scripts\python.exe scripts\run_controlled_exp.py

# 4. 运行端到端 dev/test 评测、三类故障回放、告警合并、局部修复、回归测试与回滚验证
.venv\Scripts\python.exe scripts\run_e2e_eval.py

# 5. 运行验收脚本，自动核验所有作业交付指标
.venv\Scripts\python.exe scripts\verify_acceptance.py

# 6. 清理生成缓存与实验输出（保留源码）
Remove-Item -Recurse -Force outputs, data\embeddings_cache -ErrorAction SilentlyContinue
```

## 4. 数据划分与字段权限隔离

- **数据来源**：`data/corpus_v1.json` 与 `data/corpus_v2.json` 为自编《学院研究生培养与学位授予管理规定》修订语料（含 6 条修订条款与 6 条未变对照条款，修改前后对照见 `data/revision_diff.json`）。
- **Dev/Test 划分**：24 道标注测试题严格按条款组（`clause_group`）划分，`dev`（C01–C03, C07–C09，12 题）用于调参，`test`（C04–C06, C10–C12，12 题）冻结代码后用于最终评测。
- **权限隔离**：
  - 故障注入程序：写入 `data/fault_labels.json` 与请求记录；
  - 诊断程序（`src/diagnostics.py`）：仅读取 SQLite 中 `request_logs`、`documents`、`index_snapshots`、`prompt_versions`，**严禁读取 `data/fault_labels.json`**；
  - 评测程序（`src/evaluator.py`）：读取诊断输出与 `data/fault_labels.json` 计算根因定位准确率。
