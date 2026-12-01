# mAb A/C/B/D 单周期 CNP 联合执行链

日期：2026-12-01  
实现：\`l3_system/mab_joint_runtime.py\`  
入口：\`experiments/verify_mab_cnp_orchestration.py\`

## 1. 本次要补的缺口

此前 mAb 的 \`JointActionGateway\` 探针直接提交三个过程单元的稳态动作切片，验证了 B 唯一执行与 D 审核，但没有调用 A 的任务规划入口或 C 的 LeasedScheduler/CNP 派发。本模块把这两步接入同一个 mAb 单周期流程。

## 2. 当前执行顺序

1. A 的 \`DecisionAgent.create_mab_component_plan()\` 依据冻结的动作分区配置，创建一个 \`mab_joint_cycle\` 父任务和三个过程单元子任务。
2. C 的 \`WorkerRegistry\` 根据能力、环境、负载和心跳生成投标；\`LeasedScheduler\` 使用 CNP 对每个子任务签发 assignment_id、attempt 和 lease deadline。
3. 三个逻辑组件 worker 使用同一 state_version / episode_id 的局部观测产生动作分量。
4. B 的 \`JointActionGateway\` 收集分量、检查状态版本与离散动作语义，拼接成 9 维联合动作。
5. D 的 live-space \`MonitoringAgent\` 对完整联合动作进行审核；通过后 B 的唯一执行所有者最多调用一次 SMPL step。
6. 只有收到确定的执行回执，C 才完成对应租约。D 拒绝且确认零步进时记录 failed/not_executed；真实 step 已发生但回执未知时不回报“未执行”，保留租约并锁止下一轮。

## 3. 三个组件当前实际使用的策略

- \`upstream\`：SMPL 稳态参考动作，动作索引 0–6。当前没有启用 L3 仓库自有的闭环上游 MPC。
- \`buffer\`：B04 \`BufferLevelPID\` 的局部观测接口，只接收 buffer height index 17，输出 action index 7。PI 的积分状态仅在 B 确认执行成功后提交。
- \`capture\`：固定 no-switch=0，动作索引 8。虽然分区和网关验证了二值动作约束，但本次没有启用捕获柱闭环切换策略。

三个 worker 是同一进程内的逻辑资源，不是三个独立 OS 进程。当前每个过程单元只有一个符合能力的候选 worker；该探针证明 CNP 派发、租约和回执接入，不证明多候选竞争优势。C08 的三候选资源调度对照仍是独立的逻辑资源仿真实验。

## 4. 安全与研究边界

- 完整联合动作仍须经 D 审核；任何拒绝均不得推进仿真。
- action index 8 只接受精确的 0 或 1。
- 不启用 R-03，不启用学习推理，不产生 MADDPG 训练转移。
- 配置保持 \`C05_contract_confirmed=false\`、\`training_ready=false\`、\`production_acceptance=false\`。
- 该单周期验证不代表 mAb 液位已达到目标区间，也不代表完成全流程生产任务、能耗优化或产品质量验证。
- ZeroMQ 四进程传输未在本入口调用；此处是本地函数调用的 A/C/B/D 集成探针。

## 5. 复现命令

\`\`\`bash
python -m experiments.setup_a_mab
python -m unittest l3_system.tests.test_mab_component_plan -v
python -m unittest l3_system.tests.test_mab_buffer_pid_component -v
python -m experiments.verify_mab_cnp_orchestration --output outputs/mab-cnp-orchestration
\`\`\`

输出包括每一轮 A 父计划、C 的投标/授予/反馈、B/D gateway 记录、请求动作和实际执行动作，以及逐步缓冲罐液位。验收脚本最多运行配置的 horizon_steps，并要求目标区间内连续 hold_steps 个有效步；单次通过只是一组研究种子的闭环证据，不等于 30 组正式保留测试或 90% 总体成功率。若真实 step 后执行回执未知，实验必须保留未决租约并阻止自动重试。
