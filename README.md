# 流程工业四智能体协同原型

2026-11-30 [运行中接管与阶段接续](docs/L3系统接续_20261130.md)：网页可在目标运行期间提交暂停，主线程保留 SMPL 原生超时，停止后需确认才能恢复。公开原生 mAb 验证及后续集群研发缺口均有记录。

[2026-12-01 审查修复与复验](docs/audit_repairs_20261201.md)涵盖大模型预览、mAb 消息路由和故障重分配。[运行镜像](docs/runtime_release.md)给出基于固定版本的双环境复现入口。

[2026-12-02 原生 mAb 四进程与 A08 公开演练](docs/mab_research_integration_20261202.md)提供数值目标、故障恢复和三臂配对的复现入口。[公开工作台第 15 版](https://l3-pharma-workbench.ratedsnapdragon7.chatgpt.site/)提供五个浏览器仿真环境。

[公开仿真收尾验收](docs/final_simulation_closeout.md)提供一次运行的复验入口，覆盖两套原生环境、mAb 联合资源调度、跨进程恢复、D 专项与 D24/A08 完整公开对照。

2026-11-28 按《项目修改后的版本》修复与逐项核验见 [本轮说明](docs/项目书对齐修复_20261128.md)。本地 mAb 已接入可选液位比例控制和默认模型液位围栏；目标判据使用裁剪前状态。科研指标、跨工序协同和外部成果仍按原要求保留，不能用软件测试代替结题验收。

[仿真研究候选版安装、运行与 A01–A10 验收](docs/A_20261127_发布与验收.md)。完整复现命令覆盖本地运行、ZeroMQ Atropine、mAb 数值目标和 Flask 接管。
按《项目修改后的版本.doc》的 SMPL、四角色、HTN/CNP 路线，完成决策 A、调度 C、执行 B、监管 D 的本地同步互联。根目录只有一个运行入口，代码集中于 `l3_system/`。

```mermaid
flowchart LR
    G[生产目标] --> A[A 决策与 HTN 分解]
    A --> C[C 依赖管理与 CNP 授予]
    C --> B[B 观测与候选动作准备]
    B --> D[D 独立动作审核]
    D -->|放行| E[B 执行 SMPL]
    D -->|拒绝或异常| F[C 失败反馈与锁释放]
    E --> F
    F --> A
```

使用 Python 3.11 或 3.12，在仓库根目录运行：

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --scenario normal
python main.py --scenario reject
python main.py --scenario inspect
python main.py --cycles 5
```

`reject` 是预期拒绝验收场景，通过时退出码为 0。实际执行失败、连续轮数不足或锁未释放时退出码为 1。`--offline-preview` 仅查看 HTN 计划。运行记录默认保存在 `outputs/` 的独立目录。

```bash
python -m unittest discover -s l3_system/tests -t . -v
python -m experiments.run_validation --output outputs/validation
python -m experiments.compare --output outputs/comparison
python -m experiments.validate_session --output outputs/session_validation
python -m experiments.check_docs
```

本轮复核修复与验证记录见 [复核记录](docs/复核记录.md)。

新增持续运行会话 `MultiAgentSystem`，主入口在多轮运行中复用 A/C/B/D，
监管拒绝或模块异常后保持 `takeover_requested`，须显式人工确认才能继续。
候选动作有限重生成、人工确认恢复 API 和本轮修复见 [系统集成与恢复](docs/系统集成与恢复.md)。

需求对应情况见 [需求验收矩阵](docs/需求验收矩阵.md)，实验设计与指标见 [实验说明](docs/实验说明与指标.md)。

详细接口与限制见 [运行说明](docs/四智能体运行说明.md)、[代码分析与清理说明](docs/代码分析与清理说明.md)、[当前中期状态](docs/项目中期报告.md)。本次实测证据见 [验证汇总](evidence/review/smpl/summary.json)。`requirements-lock.txt` 保存本次 Linux/Python 3.12 验证的完整依赖版本。

本地闭环支持真实 AtropineEnv 和 mAb 数值目标。ZeroMQ 提供 Atropine 与 mAb 四进程复现路径。多模态与 MADDPG 目前有独立研究组件。Atropine 默认中点与 mAb 默认稳态动作是参考基线。本地控制台的 mAb 液位调节使用 `--controller buffer-p`，独立四进程检查使用 `--backend mab --numeric-goal`。

GitHub Actions 配置见 [自动检查](.github/workflows/verify.yml)：检查 Python 3.11/3.12 契约测试、文档文件链接，并在 Python 3.12 下运行真实 SMPL 验收及配对对照，保存结果为运行附件。
