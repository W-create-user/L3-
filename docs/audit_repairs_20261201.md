# 项目验收问题修复及复验

对照前一轮 [项目书审查](项目书验收复核_20261201.md)，本次开发基线为 17dbd4bfa11f464c75d54cd7e42bdfc22bee8ef2。本页说明新修复的功能与可独立复验的入口，原始公开配对的研究结果不作事后调整。

## 修复的运行问题

- 大模型只返回意图字段。只读、显式控制和澄清使用相应的固定权限。任何附带未授权目标的指令无法凭相似片段触发控制预览。模型请求被中断时记录失败回执并清空预览。网页预览、状态版本、确认、结束事件通过请求 ID 串联。
- mAb 的 1970 维观测导致 A05 B→D 原消息超帧，模拟器在零步时退出。A05 现在传有界的候选动作和观测散列。D 继续检查同一运行时的完整候选和实时观测，B 日志保留完整数据。运行中暂停在传输确认之后再次检查，避免等待消息期间收到的暂停越过步进边界。
- A05 的进程内 ZeroMQ 使用共享上下文和 ROUTER/DEALER。C04 的独立进程继续使用 TCP，其启动失败会报告环境缺少的接口权限。
- mAb CNP 使用调用方登记的逻辑候选，不再自动把外部候选刷新为可用。确认原执行方未步进时可以重新授予，备用也不可用时阻止步进。步进后对未裁剪状态复核，复核失败锁定后续运行。实验使用原生 SMPL 和注入的逻辑资源故障。
- 固定 Linux 运行依赖补齐 Flask、ZeroMQ 及其依赖，增加 [双环境 CLI 镜像](runtime_release.md)。

## 复现入口

先按发布依赖配置原生 mAb，以及按 [大模型配置](llm_goal_reasoning.md)启动所需服务。每个输出目录须为新目录。

```bash
python -m unittest discover -s l3_system/tests -t . -v
python -m experiments.verify_llm_console --output outputs/repair-qwen
python -m experiments.verify_mab_cnp_orchestration --output outputs/repair-cnp
python -m experiments.verify_mab_cnp_failover --output outputs/repair-failover
python -m experiments.verify_operator_interruption --output outputs/repair-handover
```

## 能耗取证输入

D24 原始记录审查器新增可选 `--power-records`。数据文件遵守 `D24IntervalPower/1.0`，`plan_sha256` 绑定配对冻结计划，`power_unit` 为 `kW`。 `source` 记录 `kind`（经校验的实测表计或已验证仿真物理模型）、`reference`、同组计量边界 `scope` 及源文件 `sha256`。每条 `intervals` 记录含 `run_id`、从 1 开始的原生 `step` 和区间平均 `mean_kw`。审核要求覆盖每个已记录步进，没有缺值、重复记录或越界记录。

总能耗采用区间平均功率乘采样分钟除以 60 并求和，得到 kWh。比较按同一工况、共同达标的配对计算，报告覆盖数。供数文件和源证据分别记录 SHA-256。缺少功率证据的历史数据保留空值，报告不使用奖励、流量、温度或计算机墙钟时长评价能耗。

```bash
python -m l3_system.monitoring.mab_comparison_audit \
  --root outputs/d24 --source-root . --power-records path/to/verified-power.json \
  --output outputs/d24-energy-audit.json
```

## 仍需的验收证据

公开 D24 数据只覆盖缓冲液位，三组均值仍为 240 仿真分钟、四智能体相对单智能体改善为 0%。原生故障脚本验证同一模型中多个逻辑候选的调度和接管。全厂设备、多工序质量与实测能耗、独立三模态泛化、 mAb MADDPG 合同与训练仍待验收。正式保留组使用团队联签的配置和独立评分，外部发表与授权凭证按实登记。
