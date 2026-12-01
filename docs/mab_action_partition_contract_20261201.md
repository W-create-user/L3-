# mAb 三个过程单元动作分区（研究接口草案）

核验日期：2026-12-01  
配置：\`configs/training/mab_action_partitions.draft.json\`  
环境：仓库固定版本的 \`SMPL.MAbEnvGym\`

## 1. 先区分两种“智能体”

项目的四个监督角色仍然是：

- A：项目主链中的任务理解与 HTN 任务规划角色；
- C：项目主链中的 CNP 调度与租约/回执管理角色；
- B：唯一持有 MAbAdapter 的执行所有者，收集组件分量、组装 9 维联合动作并调用执行入口；
- D：对完整联合动作及当前观测进行审核，拒绝时阻止环境步进。

**本次 mAb gateway 探针没有调用 A 的任务规划入口，也没有调用 C 的 LeasedScheduler/CNP 派发。** 探针脚本直接向 B 的 JointActionGateway 提交三组由稳态参考动作切片得到的测试分量，再由 D 审核完整向量。因此，本次探针验证的是 B 的动作收集/拼接/唯一执行权与 D 的审核边界，不是 A-C-B-D 四角色完整联调。CNP 到三个过程单元分量生产者的任务派发、租约与回执对账仍是待集成项。

配置中的 \`upstream\`、\`buffer\`、\`capture\` 是 B 执行边界内的三个**过程单元动作分量生产者**，不是 A/B/C/D 四个监督角色，也不表示三个独立训练完成的控制智能体。不能把“3 个过程单元分区”表述成“四智能体控制策略已完成”。

## 2. 源码确定的环境维度

\`vendor/smpl/smpl/envs/mabenv.py\` 将过程状态分为 \`[17, 2, 1951]\`，输入分为 \`[7, 1, 1]\`，因此总观测为 1970 维、总动作 9 维。源代码中前 7 个动作名称为 \`F_in, F_1, F_r, F_2, GLC_in, GLN_in, Tc\`。

\`vendor/smpl/smpl/envs/helpers/mab_helpers.py\` 给出各动作含义：

| 动作索引 | 名称 | 物理含义 | 单位 |
|---:|---|---|---|
| 0 | F_in | 上游进料流量 | L/min |
| 1 | F_1 | 生物反应器出口流量 | L/min |
| 2 | F_r | 回流流量 | L/min |
| 3 | F_2 | 分离器出口流量，同时是缓冲罐进料 | L/min |
| 4 | GLC_in | 进料葡萄糖浓度 | mM |
| 5 | GLN_in | 进料谷氨酰胺浓度 | mM |
| 6 | Tc | 冷却介质温度 | degC |
| 7 | F_out_bf | 缓冲罐出口流量，也是捕获柱进料流量 | L/min |
| 8 | column_switch | 捕获柱切换请求 | 二值 0/1 |

适配器的动作坐标是 \`physical_divided_by_uscale\`，不是 [-1,1] 归一化坐标。SMPL 源码中的 \`uscale\` 为 \`[50, 50, 50, 50, 2000, 2000, 50, 50, 1]\`，故物理量等于提交分量乘以对应缩放因子。不得将物理单位数值直接当作适配器动作向量提交。

## 3. 动作分区与最小观测权限

配置采用三个过程单元分量：

### upstream

- 动作索引：0–6。
- 观测索引：0–16。
- 对应 SMPL 上游 17 维状态与 7 个输入。
- 当前联调探针提交的是 SMPL 稳态参考动作，不代表 L3 仓库已经接入独立上游 MPC 策略。

### buffer

- 动作索引：7。
- 观测索引：17。
- 观测 index 17 是缓冲罐液位，物理投影单位 dm。
- B04 的 \`BufferLevelPID\` 已在单变量研究实验中验证；它尚未作为本配置下的正式组件策略启用。液位闭环成功不代表缓冲罐浓度或全流程质量闭环完成。

### capture

- 动作索引：8。
- 观测索引：1956。
- SMPL 将下游状态切片为 \`x_down = observation[19:]\`。源 \`ControllerHelper._switcher\` 读取 \`x_down[-14]\`，其绝对观测索引为 \`19 + 1951 - 14 = 1956\`。
- 源切换逻辑在突破信号达到 \`xss[18] * 0.01\` 时输出 1，否则输出 0。环境仿真器在动作索引 8 达到 \`switch_threshold\`（默认 0.5）时重置下游捕获柱状态。因此该轴是离散切换请求，不是普通连续控制量。
- 当前联调探针使用稳态动作中的 0（不切换），不代表已验证闭环捕获柱切换策略。

观测权限是当前动作逻辑所需的最小字段映射，不是对全体 1970 维状态的开放访问。后续若改变任一组件策略，必须重新审查它所需的观测索引及其数据来源。

## 4. 联合执行和失败语义

\`JointActionGateway\` 在一个周期内：

1. 固定环境 \`state_version\`、\`episode_id\` 和截止时间；
2. begin() 返回各组件声明的局部观测切片；当前探针没有把这些切片转发给独立 worker 进程；
3. 接收与同一版本、同一 episode、同一动作坐标匹配的组件分量；当前探针的分量来自稳态参考动作切片，而非独立策略推理；
4. 校验动作分区无重叠且完整覆盖 0–8；
5. 对索引 8 执行二值域校验，只接受 0 或 1；
6. 仅在所有分量齐备后，由唯一执行所有者拼接完整动作；
7. 将完整动作交由 D 审核；
8. 审核通过后最多调用一次 SMPL step。

缺分量超时、重复分量、版本过期、非法离散值或 D 拒绝都不能用默认动作补齐，不能产生仿真步。D 拒绝会按现有网关逻辑锁存接管要求；若真实 step 已发生但回执未知，同样锁存接管，禁止自动重放。

## 5. 验证入口与证据边界

安装固定依赖和 MPCTools 后，在仓库根目录运行：

\`\`\`bash
python -m experiments.setup_a_mab
python -m unittest l3_system.tests.test_joint_action_gateway -v
python -m experiments.verify_joint_gateway --output outputs/mab-joint-gateway
\`\`\`

\`verify_joint_gateway\` 在真实 SMPL mAb 环境中验证完整联合动作、重复 finish 不重复步进、缺分量超时、重复分量、离散切换命令拒绝、D 拒绝、过期状态、训练 wrapper 门控和执行后回执丢失。CI 保存原始记录和摘要。

即使该探针全部通过，也只能证明分区配置、B 网关组件消息、唯一执行权和 D 审核边界可复现；它不证明 A/C 已接入本次 mAb 组件分发链。配置明确保持 \`C05_contract_confirmed=false\`、\`training_enabled=false\`、\`physical_safety_verified=false\`。它不构成 MADDPG 训练验收、mAb 全流程闭环控制、产品质量验证、能耗优化、生产验收或真实工厂安全认证。


## 6. 实际 CI 运行记录

2026-12-01 的 GitHub Actions 运行 \`46593083256\` 在提交 \`41926dc6ac9cc2c1844cb34c8cfc1d102a22a21c\` 上完成，整个 workflow 和 \`b04-mab-control\` job 均为 success。运行包为 Actions Artifact \`b03-b04-mab-control-evidence\`，下载后 SHA-256 为：

\`b56598b4e9d235592da662411443579b891391eb9cc72e28568546fcb4e44282\`

mAb gateway 实际 SMPL 探针的汇总结果：

- 8 项检查均通过：乱序组件合成后一次步进、非二值切换拒绝且零步进、缺组件超时零步进、重复组件零步进、D 拒绝零步进、过期 episode 零步进、研究 wrapper 不放行训练、执行后丢失回执锁存接管并禁止重放。
- 实际 step 调用 3 次：2 次完整成功转移，1 次在真实 step 后注入回执丢失。最后一项验证的是未知执行结果时的保守锁止，不是成功恢复。
- 汇总明确记录 \`A_planner_called=false\`、\`C_scheduler_called=false\`、\`C05_contract_confirmed=false\`、\`training_ready=false\`、\`R03_runtime_enabled=false\`。

机器可读摘要位于 \`evidence/mab_action_partition_20261201/summary.json\`。该运行证明 B 网关与 D 审核的接口边界可复现；不证明完整 A-C-B-D mAb 编排、三策略独立控制或 MADDPG 学习已完成。
