# 《面向 AI 原生系统的智能运维》期末大作业（题目二）

**题目**：显存受限的 GPU 向量检索与 RAG 质量诊断  
**完成方式**：个人独立完成  
**GitHub 仓库**：https://github.com/HamburgerMonster727/sysu_AIOps_for_AI_Native_Systems

---

## 1. 本文件夹目录结构说明

本提交目录 `期末大作业/` 包含实验报告、运行与配置说明、依赖清单、数据许可及完整可运行源码与实验记录：

```text
期末大作业/
├── README.md                  # 本文件：总目录说明、运行环境、命令与源码入口
├── 期末作业要求.docx          # 课程期末作业题目与评分要求原件
├── DATA_LICENSE.md            # 自编数据生成方法与使用许可说明
├── requirements.txt           # Python 依赖清单
├── experiment.yaml            # 实验环境核心参数示例配置（种子、模型、top-k、显存预算等）
├── .env.example               # 外部大模型 API 环境变量模板（不含真实 API Key）
└── 源码/                      # 完整可复现项目工程
    ├── configs/
    │   └── experiment.yaml    # 项目实际读取的实验配置文件
    ├── src/
    │   ├── gpu_retriever.py   # 【GPU 必做核心入口】CPU精确核对 / GPU整库基线 / GPU分块Top-k + 日期过滤
    │   ├── embedder.py        # GPU 向量编码器（BAAI/bge-small-zh-v1.5, FP32, L2归一化）
    │   ├── db.py              # SQLite 四阶段留痕、版本管理、文档反查与修复归档
    │   ├── rag_pipeline.py    # 端到端 RAG 流水线（含 MiniMax-M4 接口调用与落库）
    │   ├── fault_injector.py  # 三类可控故障注入（stale_index / context_drop / generation_stale）
    │   ├── diagnostics.py     # 基线诊断（仅阶段4）vs 智能体多阶段诊断与告警合并（禁读真值标签）
    │   ├── remediation.py     # 局部索引重建、提示词版本切换与一键回滚
    │   └── evaluator.py       # Recall@5、Context Recall、答案正确率、引用支持率与诊断准确率评测
    ├── scripts/
    │   ├── build_dataset.py       # 生成自编 v1/v2 语料、修订对照与 dev/test 标注题库
    │   ├── init_system.py         # 初始化 SQLite 与构建 GPU 索引快照 idx_v1 / idx_v2
    │   ├── run_gpu_bench.py       # GPU 必做实验（1）：CPU 核对 + 日期过滤 + 10万向量显存受限压测
    │   ├── run_controlled_exp.py  # 对照实验（2）：同一旧答案的两种来源与最小干预定位
    │   ├── run_e2e_eval.py        # DEV/TEST 全流程评测、故障回放、局部修复、回归与回滚验证
    │   └── verify_acceptance.py   # 自动验收脚本（校验全部 10 项硬性指标）
    ├── data/                  # 自编语料（v1/v2）、修订对照、dev/test 标注集与故障真值标签
    └── outputs/               # 实验原始记录（逐事件结果、完整调查记录、GPU 压测表与 rag_ops.sqlite）
```

---

## 2. 运行环境与依赖安装

- **实测软硬件环境**：Windows 11，NVIDIA GeForce RTX 5060（8 GB VRAM，CUDA 12.8），Python 3.12，PyTorch `2.11.0+cu128`。
- **模型与存储**：
  - 本地 GPU 编码器：`BAAI/bge-small-zh-v1.5`（FP32，L2 归一化）
  - 外部问答生成模型：`MiniMax-M4`（`reasoning_effort=medium`，`temperature=0.01`，OpenAI 兼容接口）
  - 数据库：SQLite（`源码/outputs/rag_ops.sqlite`）

在 `源码/` 目录下安装依赖并配置环境变量：

```powershell
cd 源码
uv venv --python 3.12 .venv
# 1. 安装支持 CUDA 12.8 的 PyTorch（RTX 50 系列需 cu128）
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
# 2. 安装其余依赖
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
# 3. 复制环境变量示例文件为 .env 并填入你的 MINIMAX_API_KEY
Copy-Item .env.example .env
```

---

## 3. 启动、故障注入、回放、评测与清理命令

以下命令均在 `源码/` 目录下执行（国内网络下载 HuggingFace 模型可先执行 `$env:HF_ENDPOINT='https://hf-mirror.com'`）：

```powershell
# 1. 启动与初始化：生成自编语料、初始化 SQLite 并构建 GPU 索引快照 idx_v1 / idx_v2
.venv\Scripts\python.exe scripts\init_system.py

# 2. GPU 必做实验（1）：CPU 精确核对、日期过滤验证与 10 万段落显存受限分块检索压测
.venv\Scripts\python.exe scripts\run_gpu_bench.py

# 3. 对照实验（2）：复现“同一旧答案的两种来源”及最小干预（3 次重复）定位
.venv\Scripts\python.exe scripts\run_controlled_exp.py

# 4. 故障注入、回放与端到端评测：运行 DEV/TEST 三类故障回放、诊断对比、局部修复、回归测试与回滚验证
.venv\Scripts\python.exe scripts\run_e2e_eval.py

# 5. 一键自动验收：核验全部 10 项作业指标（预期输出 ALL ACCEPTANCE CHECKS PASSED）
.venv\Scripts\python.exe scripts\verify_acceptance.py

# 6. 清理运行缓存与实验输出（保留全部源码与数据生成脚本）
Remove-Item -Recurse -Force outputs, data\embeddings_cache -ErrorAction SilentlyContinue
```

---

## 4. 数据划分与字段权限隔离说明

- **DEV/TEST 按条款互斥划分**：24 道标注题按条款组（`clause_group`）严格切分为开发集 `dev`（`C01`–`C03`, `C07`–`C09`，12 题）与留出测试集 `test`（`C04`–`C06`, `C10`–`C12`，12 题），同一条款不同问法不跨集。
- **三方权限隔离**：
  - 故障注入程序（`src/fault_injector.py`）：写入 `request_logs` 与独立真值标签 `data/fault_labels.json`；
  - 诊断程序（`src/diagnostics.py`）：仅读取 SQLite 中的 `request_logs`、`documents`、`index_snapshots`、`prompt_versions`，**严禁读取 `data/fault_labels.json`**；
  - 评测程序（`src/evaluator.py`）：联合读取诊断输出与 `data/fault_labels.json` 计算根因定位准确率。
- **实验记录附件位置**：
  - 对应原始机器可读文件保存在 `源码/outputs/e2e_eval_summary.json`、`源码/outputs/investigation_trace.json`、`源码/outputs/gpu_benchmark_table.csv`、`源码/outputs/controlled_experiment.json` 及 `源码/outputs/rag_ops.sqlite`。
