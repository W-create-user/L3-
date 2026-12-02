# 原生 mAb 四进程与 A08 公开演练

本轮基于主分支 `57fe1e8`，它已包含 PR #38。公开工作台在线版本为 13。以下验证从仓库启动原生 SMPL，硬件与进程信息取自实际运行。

## 四个独立进程

C10 支持 `--backend mab`。A 作为本地协调进程，C 负责调度与资源锁，B 单独拥有原生仿真器，D 以同一回合的模型空间和上下文加载 mAb 围栏。角色之间使用同机 ZeroMQ TCP 请求应答。恢复前由 B 提供未裁剪观测，D 审核；旧的进程边界缺少这项调用。此拓扑用于验证进程职责与故障恢复，采用源模型参考动作。

```bash
python -m experiments.setup_a_mab
python -m deliverables.C10.live --backend mab --timeout-ms 2000 --out outputs/mab-normal
python -m deliverables.C10.live --backend mab --numeric-goal --timeout-ms 2000 --out outputs/mab-goal
python -m deliverables.C10.live --backend mab --timeout-ms 1200 --lost-reply --out outputs/mab-delayed
python -m deliverables.C10.live --backend mab --timeout-ms 1200 --owner-exit --out outputs/mab-owner-exit
```

正常案覆盖 C 退出后暂停、重启和恢复、D 拒绝及重复请求去重。迟到案由 C 对账 B 已执行的关联回执，旧请求编号无法释放锁。执行所有者退出案保留当时的资源锁，阻断恢复及新动作，等待人工对账。各案的 `summary.json` 记录 PID、状态和实际步进。

数值目标案由 A 规划，C 授予任务，B 在独立进程按当前状态版本计算 P 候选动作，D 审核后 B 步进。公开夹具从液位约 15.30 dm 启动，随后三个有效步的液位均约为 15.00 dm。该案例使用单回合缓冲罐目标。

## A08 三臂共用同一围栏

```bash
python -m experiments.verify_b_freeze_receipts --output outputs/a08-receipt-faults
python -m experiments.verify_a08_public --output outputs/a08-public
```

入口只从仓库读取已公开开发条件。目标仍为液位连续三个有效步达标，仿真时钟和墙钟时限沿用原方案。传统 P、直连观测器和四角色观测器在同一初态和 D 围栏下对照。两条观测器臂只接收运行所需的液位观测和六字段执行回执，评分使用裁剪前观测。试验输出冻结方案、计划分母、失败、回执、配置和依赖哈希。

公开开发集中三组各 30/30。传统 P 平均 240 仿真分钟，两条观测器均为 180 仿真分钟。该数据支持可信重置条件下观测器对传统 P 的开发集改善为 25%。四角色相对同观测器的单角色改善为 0%。正式保留组仍依赖实际审核配置、运行版本、独立评分权限和联合授权。

## 工程平台与后续证据

[公开工作台第 13 版](https://l3-pharma-workbench.ratedsnapdragon7.chatgpt.site/?release=13)和[仓库原生控制台](llm_goal_reasoning.md)各自有运行入口。本页结果由仓库原生环境采集。全厂设备闭环、现场能耗的计量数据、彼此独立的三种模态、原生 mAb MADDPG 的训练评测仍需对应的输入、运行或结论。
