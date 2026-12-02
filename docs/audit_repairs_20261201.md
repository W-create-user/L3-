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

D24 配对审查以同一工况、随机种子和初始偏移量核对计划。初始化失败保留在计划分母中，已开始但没有取得原生返回的调用另计。没有完整运行证据的组仍会显示，成功周期只使用共同达标的配对。

功率输入采用 `D24IntervalPower/1.1`。供数方须将 `plan_sha256`、`run_report_sha256` 和 `trace_sha256_by_run` 与本次运行对应。先按下面第一条命令生成审查结果，取得计划、运行报告和逐回合原始 `steps.json` 的 SHA-256。即使使用同一计划，另一次运行也有单独的执行标识和报告清单。历史 1.0 功率文件如需迁移，供数方需要根据可追溯的原始记录重新核对对应关系。

`source` 记录 `kind`（经校验的实测表计或已验证的物理仿真模型）、`reference`、同组计量边界 `scope` 及来源文件 `sha256`。功率单位为 `kW`。每个区间包含 `run_id`、从 1 开始的原生 `step` 和区间平均功率 `mean_kw`。证据须覆盖逐步完整采样的区间。任一调用结果未核实，或无法确认对应完整采样区间时，整份功率输入拒绝积分。

将区间平均功率乘采样分钟数除以 60，再按回合求和，得到 kWh。相对降低量使用同工况共同达标配对的均值计算。功率计算接口校验文件对应关系，计量校准及范围仍需来源方提交证据。没有有效功率输入时，`energy_metric` 保持空值。

```bash
python -m l3_system.monitoring.mab_comparison_audit \
  --root outputs/d24 --source-root . --output outputs/d24-trace-audit.json
python -m l3_system.monitoring.mab_comparison_audit \
  --root outputs/d24 --source-root . --power-records path/to/verified-power.json \
  --output outputs/d24-energy-audit.json
```

## 仍需的验收证据

公开 D24 数据只覆盖缓冲液位，三组均值仍为 240 仿真分钟、四智能体相对单智能体改善为 0%。原生故障脚本验证同一模型中多个逻辑候选的调度和接管。全厂设备、多工序质量与实测能耗、独立三模态泛化、 mAb MADDPG 合同与训练仍待验收。正式保留组使用团队联签的配置和独立评分，外部发表与授权凭证按实登记。
