# C04：A/B/C/D 四进程 ZeroMQ 消息传输与故障接管

状态：**C04 传输与故障语义验收测试通过；主入口完整路由集成仍有边界项**  
日期：2026-12-01  
实现分支：\`research/zmq-four-process-20261201\`

## 1. 任务范围

C04 的任务要求是在保留本地回归能力的前提下，增加 ZeroMQ 进程间收发、序列化、帧大小限制、超时、心跳、请求确认和幂等去重；用本机四角色进程开展启动、退出、重连和乱序测试。执行相关消息需要请求标识、确认和幂等处理；普通 PUB/SUB 不能被当作可靠投递保证。

本模块负责传输和监督事件，不拥有仿真环境步进权。B 的 \`JointActionGateway\` 仍是唯一环境步进所有者。网络层不承诺 exactly-once；对执行结果未知采取 fail-closed 处理。

## 2. 代码与入口

- \`l3_system/scheduling/transport.py\`：原有 libzmq REQ/REP endpoint；新增 pyzmq ROUTER/DEALER endpoint，提供 loopback TCP 传输、帧大小上限和发送/接收超时。
- \`l3_system/scheduling/message_bus.py\`：统一消息路由核心、local 客户端、ZeroMQ broker 和 DEALER 客户端；负责角色注册、session、心跳、TTL、消息去重、delivery lease、ACK、失联事件和执行结果未知状态。
- \`l3_system/runtime.py\`：把 transport supervision event 转为 \`takeover_requested\` 状态；恢复时复核运行条件，必要时记录新 episode 并完成未知执行结果对账，最后才清除 router takeover latch。
- \`l3_system/tests/test_message_bus.py\`：本地后端、TTL、心跳、消息去重、ACK 幂等、同 session 轮询、租约到期和执行结果未知测试。
- \`l3_system/tests/test_transport_takeover.py\`：消息路由事件与系统接管状态联动测试。
- \`experiments/verify_four_process_zmq.py\`：A/B/C/D 四个独立 OS 进程的消息往返、乱序关联、重复消息、B 退出和非执行消息重连探针。
- \`experiments/verify_zmq_gateway_execution.py\`：四进程 B 网关与 D 独立进程审核探针，使用测试专用 FakeAdapter 验证重复执行意图去重、B 步进后未 ACK 失联、未知结果隔离、禁止自动重放和人工对账。
- \`experiments/verify_message_bus_gateway.py\`：本地消息总线接入真实 \`MAbEnvGym\` 与 B 网关的单步探针，检查重复消息、重复 ACK、重复 finish 不会产生第二次 SMPL 步进。

## 3. 统一消息接口与关联字段

\`LocalMessageClient\` 和 \`ZmqMessageClient\` 使用同一套业务 API：

\`\`\`python
client.register()
client.heartbeat()
client.send(
    recipient, payload,
    kind=..., task_id=..., correlation_id=...,
    message_id=..., subtask_id=..., attempt=...,
    episode_id=..., state_version=...,
    execution_intent=...,
)
client.receive()
client.ack(message_id, delivery_id)
client.close()
\`\`\`

每条业务消息包含 \`message_id\`、\`sender\`、\`recipient\`、\`kind\`、\`correlation_id\`、\`task_id\`、\`subtask_id\`、\`attempt\`、\`episode_id\`、\`state_version\`、\`execution_intent\`、\`created_at\`、\`expires_at\` 和 JSON \`payload\`。每次 RPC 另有 \`request_id\`；每次投递另有 \`delivery_id\` 和 \`delivery_attempt\`；角色注册另有 \`session_id\`。

这些字段不可互相替代：
- \`request_id\`：RPC 超时重试时识别同一请求，避免 broker 重复处理。
- \`message_id\`：业务消息级去重；相同 ID、相同内容返回 duplicate，相同 ID、不同内容返回 conflicting_duplicate。
- \`delivery_id\`：ACK 必须匹配当前投递，旧 delivery 的 ACK 不能确认新 delivery。
- \`correlation_id\`：请求与响应关联。
- \`task_id/subtask_id/attempt\`：与 A 任务和 CNP 调度尝试关联。
- \`episode_id/state_version\`：防止跨 episode 或过期状态的动作被误用。

## 4. 投递、超时和故障语义

1. 每个角色注册后获得唯一 session。角色仍有活跃 session 时拒绝同角色重复注册。
2. 认证请求刷新 liveness；空闲 worker 需要在心跳超时前调用 \`heartbeat()\`。ZeroMQ client 可启动 heartbeat pump。
3. 同一 RPC 的超时重试沿用相同 request_id；DEALER 重连使用新 socket identity，避免旧连接迟到响应被误认作新请求响应。
4. broker 限制 JSON frame 大小，拒绝非有限数值、无效字段、未知角色、过期消息和超 TTL 消息。
5. 非执行协调消息采用 at-least-once 语义。同 session 在 ACK 前重复轮询不会反复得到同一个 inflight delivery；ACK 前租约到期或新 session 接管后，允许以新的 delivery_id/attempt 重投。
6. \`execution_intent=true\` 的消息不能因租约超时自动重投。若同 session 租约到期，或 B 的 session 在 ACK 前失联，消息进入 \`outcome_unknown\`，路由器锁存 \`takeover_required\`。
7. B 只有在网关返回执行结果、完成状态对账后才应 ACK 执行意图消息。ACK 丢失或 B 进程在步进后退出时，传输层不能推断动作未执行。
8. 普通重连不会清除 takeover。必须先用具体 message_id 和 evidence_ref 对未知执行结果进行人工对账，再确认所有必需角色重新注册，最后才能人工确认 takeover。
9. \`MultiAgentSystem.consume_transport_events(router)\` 把失联/未知执行事件写入运行状态机。若人工选择 \`reset=True\`，系统创建新 episode，并将此前未知执行记录为新 episode 对账后再确认恢复。

**重要边界：** \`JointActionGateway\` 当前结果台账是进程内状态，不是跨进程持久 exactly-once 账本。ZeroMQ 消息去重不能替代 B 的执行网关、step 计数和结果对账。

## 5. 复现命令

依赖：

\`\`\`bash
python -m pip install -r requirements-a-release.txt
python -m pip check
\`\`\`

本地消息契约和接管回归：

\`\`\`bash
python -m unittest l3_system.tests.test_message_bus -v
python -m unittest l3_system.tests.test_transport_takeover -v
\`\`\`

四个独立进程的 ZeroMQ 往返与失联探针：

\`\`\`bash
python -m experiments.verify_four_process_zmq --output outputs/four-process-zmq
\`\`\`

四进程 B 网关、D 独立审核和执行结果未知对账探针（测试专用 FakeAdapter，不是 SMPL）：

\`\`\`bash
python -m experiments.verify_zmq_gateway_execution --output outputs/zmq-gateway-execution
\`\`\`

本地消息总线接入真实 MAbEnvGym 与 B 网关的单步探针：

\`\`\`bash
python -m experiments.setup_a_mab
python -m experiments.verify_message_bus_gateway --output outputs/message-bus-gateway
\`\`\`

GitHub Actions 的 \`c-deliverables\` job 执行 C10 既有验收、四进程 ZeroMQ 探针和跨进程网关探针；\`b04-mab-control\` job 执行真实 mAb 环境单步消息总线探针。

## 6. 2026-12-01 验收记录

GitHub Actions run \`46630597514\`，提交 \`18c4b28a0af29d32314567115009b3601eca4305\`，五个 job 全部通过：contracts Python 3.11、contracts Python 3.12、c-deliverables、fusion-cpu、b04-mab-control。

### 6.1 四进程 ZeroMQ 传输探针

- A/B/C/D 四个独立 OS 进程注册成功。
- 接受 8 条消息；8 次重复发送被抑制；8 条消息完成 ACK；8 次重复 ACK 返回幂等结果。
- 逆序 state_version 与 correlation_id 保持原值，task/episode/attempt 关联字段保留。
- B 进程退出触发 agent_lost 和 takeover_required；非执行消息在 B 重连后以 delivery_attempt=2 重投。
- 所有会话与队列释放；该传输探针的环境步进数为 0，这是通信探针的设计边界。

### 6.2 四进程 B 网关与 D 独立审核探针

- A/B/C/D 四个独立进程参与；A 对同一 execution-intent message_id 重复发送，重复消息被抑制。
- D 在独立进程运行 MonitoringAgent，审核结果为 pass。
- B 的 JointActionGateway 在测试专用 FakeAdapter 上执行 1 步。
- B 在步进后、ACK 前退出，消息状态进入 outcome_unknown；该执行意图没有自动重投，新执行意图被 takeover gate 阻断。
- 测试以明确 operator、reason、message_id 和 evidence_ref 完成 confirmed_executed 对账；四角色重新注册后才清除 takeover。
- 该探针使用 FakeAdapter，\`smpl_step_calls=0\`；它证明跨进程消息/审核/网关故障语义，不是 SMPL 实验。

### 6.3 本地消息总线与真实 MAbEnvGym

- \`environment_id=MAbEnvGym\`，B 网关实际执行 1 次 SMPL 仿真步进。
- D 审核 pass；重复发送在 B 接收前和 ACK 后均被抑制；重复 ACK 返回 duplicate_ack。
- 重复调用 gateway.finish 返回同一结果，环境步进总数仍为 1。
- 该探针验证本地 backend 与真实 mAb 仿真环境兼容；网关结果台账仍是进程内状态。

### 6.4 C10 既有验收

C10 acceptance.json 状态为 passed；main-tests、scheduling-tests、wire-tests、local-communication、local-atropine、paired-scheduling、train-candidates、atropine-delayed、atropine-owner-exit 和 learning-gated 均通过。较早的 run 46630567467 中，重建权重哈希为 `6f35629b61148b3f17d97537a5355ab5652c2401dca0679f66c40c1b61d0074d`，与归档参考哈希不同；最新 run 46631431127 中，重建与归档哈希均为 `577f457e0fb252916264c0bb674569854a7782e026489afb201d97a868bde602`。由于两次运行出现不一致，当前最新结果与归档一致，但仍需对固定提交重复运行，才能把逐字节权重可复现性作为稳定结论。

证据：
- Workflow: https://github.com/W-create-user/L3-/actions/runs/46630597514
- C 公共验收 Artifact ID: \`15477334129\`，SHA-256: \`461b5d2c9ba8f4ff3707709a6ae9fe5c075aa873f8bc02f84271b67e6ff1f2c2\`
- mAb 控制证据 Artifact ID: \`15477748637\`，SHA-256: \`0d2a216de5854eaaa8880306f5ce80d8bb4d0cc5149f4eb251f23afbb368ee40\`

## 7. 尚未完成或不可宣称的内容

- broker、消息去重表和 gateway 结果台账当前均为进程内状态；broker 自身进程重启后的持久恢复尚未实现。
- endpoint 仅绑定 \`127.0.0.1\`；没有 TLS、远程身份认证、跨主机部署或工业网络安全认证。
- broker 是单个服务线程，不是高可用消息集群。
- 主入口 A05 尚未把所有 A→C→B→D→B-step→C-feedback 业务流全面改为该消息总线；当前测试分别验证四进程消息环、B 网关/D 审核跨进程故障语义和本地真实 SMPL 网关。
- 四进程跨进程网关探针使用测试专用 FakeAdapter；真实 MAbEnvGym 的消息总线单步证据走 local backend。不能把两者合并描述成“真实 SMPL 已在四个独立进程上完成控制”。
- C05 MADDPG 问题定义、C06 训练/安全推理、正式保留组、90% 成功率、产品质量、能耗和生产验收均不由 C04 通过来证明。
