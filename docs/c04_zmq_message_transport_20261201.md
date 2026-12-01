# C04：A/B/C/D 四进程消息传输与故障接管

状态：实现分支待 CI 验收  
日期：2026-12-01  
实现分支：\`research/zmq-four-process-20261201\`

## 1. 目标与责任边界

C04 要求在保留本地调用回归能力的前提下，增加 ZeroMQ 进程间收发、序列化、帧大小限制、超时、心跳、请求确认和幂等去重，并用本机四角色进程验证启动、退出、重连与乱序消息。

本模块只负责消息传输和监督事件上报，不调用 SMPL \`env.step()\`。B 的 \`JointActionGateway\` 仍是唯一环境步进所有者；A/C/D 不得绕过 B 直接推进环境。网络层不宣称 exactly-once。

## 2. 模块与接口

实现位于：

- \`l3_system/scheduling/transport.py\`：底层 ZeroMQ ROUTER/DEALER 端点，以及原有的 libzmq REQ/REP 端点。
- \`l3_system/scheduling/message_bus.py\`：统一消息路由核心、local 客户端、ZeroMQ broker 和 DEALER 客户端。
- \`l3_system/runtime.py\`：把 transport supervision event 转为 \`takeover_requested\` 状态；人工恢复后才允许清除路由器的 takeover latch。
- \`experiments/verify_four_process_zmq.py\`：A/B/C/D 四个独立 OS 进程通信探针。
- \`l3_system/tests/test_message_bus.py\`：本地后端、心跳、TTL、重复消息和执行结果未知测试。
- \`l3_system/tests/test_transport_takeover.py\`：消息路由事件与系统接管状态联动测试。

统一客户端 API：

\`\`\`python
client.register()
client.heartbeat()
client.send(recipient, payload, kind=..., task_id=..., correlation_id=...)
client.receive()
client.ack(message_id, delivery_id)
client.close()
\`\`\`

\`LocalMessageClient\` 与 \`ZmqMessageClient\` 使用同一套业务字段和 \`MessageRouterCore\` 语义。ZeroMQ 模式由一个 ROUTER broker 提供 loopback TCP endpoint；四个角色各自使用独立 DEALER socket 和独立 OS 进程。

## 3. 消息字段与关联关系

每条消息包含：

| 字段 | 用途 |
|---|---|
| \`message_id\` | 消息级幂等标识 |
| \`sender\` / \`recipient\` | 发送与目标角色（A/B/C/D） |
| \`kind\` | 消息类型 |
| \`correlation_id\` | 请求—响应关联 |
| \`task_id\` / \`subtask_id\` | A 任务与 C 子任务关联 |
| \`attempt\` | 调度/任务尝试编号 |
| \`episode_id\` | 仿真 episode 关联 |
| \`state_version\` | 观测或状态版本 |
| \`execution_intent\` | 是否会导致物理仿真执行的意图消息 |
| \`created_at\` / \`expires_at\` | 消息创建与 TTL |
| \`payload\` | JSON 对象负载 |

每次 RPC 另有 \`request_id\`。接收端每次投递附加 \`delivery_id\` 和 \`delivery_attempt\`。这些标识不可互相替代：request_id 去重 RPC 重试；message_id 去重业务消息；delivery_id 防止旧投递回执确认新投递；task/subtask/attempt 关联 CNP 授予。

## 4. 投递与故障语义

1. 注册成功后分配 session_id；同一角色已有活跃会话时拒绝重复注册。
2. 每次已认证请求刷新 liveness；空闲 worker 必须在 heartbeat timeout 内主动调用 \`heartbeat()\`。
3. 发送端以 request_id 重试相同 RPC；broker 对相同 request_id 返回缓存响应。相同 message_id、相同内容返回 duplicate；相同 ID、不同内容返回 conflicting_duplicate。
4. 接收端按到达顺序取消息。不同 state_version 的先后顺序不代表任务新旧，消费者必须用 correlation_id、attempt 和 state_version 做自己的版本核验。
5. 非执行类协调消息采用 at-least-once 语义；同一 session 的投递租约到期或新 session 注册后可重投，并生成新的 delivery_id/attempt。消费者必须幂等处理。
6. \`execution_intent=true\` 的消息必须由 B 在唯一执行网关完成状态对账并持久记录执行结果后才 ACK。若 B 在 ACK 前失联，消息进入 \`outcome_unknown\`，不自动重投，也不自动分配给其他 worker。
7. 任一关键角色心跳超时，路由器产生 \`agent_lost\` 事件并锁存 \`takeover_required\`。执行意图消息结果未知时另附 \`execution_outcome_unknown\` 记录。
8. 清除 takeover latch 前，必须完成未知执行结果对账，并确认所有必需角色重新注册。普通重连不会自动清除接管状态。
9. \`MultiAgentSystem.consume_transport_events(router)\` 将事件写入运行状态机。人工恢复还需满足现有资源锁、执行请求、观测复核等条件；若选择 reset=True，未知执行结果按新 episode 明确结案。

### 为什么不做“自动重发所有消息”

如果 B 已调用 SMPL step，但在发送 ACK 前进程崩溃，传输层无法仅凭超时判断动作是否执行。自动重发可能造成重复物理步进。因此执行意图消息必须进入结果未知状态，先核对 B 网关记录、可追溯执行日志和环境 state_version/step 计数，再由人工确认继续或开启新 episode。确认“已执行/未执行”必须提供具体 message_id 与 evidence_ref；开启新 episode 则记录新 episode_id。当前 JointActionGateway 的结果台账是进程内状态，并非跨进程持久化 exactly-once 账本，不能把它描述为分布式持久执行凭据。

## 5. 复现

环境依赖：

\`\`\`bash
python -m pip install -r requirements-a-release.txt
python -m pip check
\`\`\`

本地后端和接管桥测试：

\`\`\`bash
python -m unittest l3_system.tests.test_message_bus -v
python -m unittest l3_system.tests.test_transport_takeover -v
\`\`\`

四个独立进程 ZeroMQ 探针：

\`\`\`bash
python -m experiments.verify_four_process_zmq --output outputs/four-process-zmq
\`\`\`

该探针验证 A/B/C/D 启动注册、重复消息抑制、重复 ACK 幂等、state_version 逆序到达时 correlation_id 保持、B 进程退出、非执行消息重连重投，以及失联触发 takeover event。此通信探针的 \`physical_environment_step_calls=0\` 是设计预期，不是执行控制验证。

CI 由 \`.github/workflows/verify.yml\` 的 \`c-deliverables\` job 安装 release 依赖、运行 C10 既有验收和四进程探针，并上传 \`c-public-acceptance\` artifact。

## 6. 当前限制与尚未验收项

- broker 和去重状态目前驻留内存；broker 自身进程重启后的消息恢复/持久化尚未实现。
- endpoint 仅绑定 \`127.0.0.1\`，本实现不是跨主机部署方案；没有 TLS、远程身份认证或工业网络安全认证。
- 当前 broker 是一个进程内服务线程，不是高可用消息集群。
- 四个 agent 进程测试的是传输与消息关联，不代表四个独立策略模型都在运行。
- 本分支尚未把消息总线接入 A05 配置式主入口和完整 A→C→B→D→B-step→C-feedback 路由；这项需与主链联调。
- 传输测试没有调用环境 step，不能单独证明重复投递不会造成重复 step。该保证必须由 B 网关 request_id 幂等、step 计数和结果对账的联合测试证明。
- C05 MADDPG 问题定义和 C06 训练/安全推理接口是独立任务，不能用 C04 通信验收抵扣。

## 7. 验收记录

CI 未通过前，本任务状态为“实现中、待修复与复验”。每次复验应保留 workflow run、commit SHA、artifact、原始日志和哈希；不得把代码已提交等同于验收完成。
