# A：可配置大模型任务意图解析

## 目的与边界

DecisionAgent 现有 HTN 模板是确定性执行结构。本模块补充一个可选的 LLM 意图结构化层，使自然语言任务可以被归类到**已有模板**。模型输出不生成控制动作、不设置工艺设定值、不提出安全阈值，也不授予执行权限。

处理链：

1. 操作员输入自然语言任务。
2. \`LLMGoalParser\` 请求 OpenAI-compatible Chat Completions 接口。
3. 模型只能从 \`DecisionAgent.templates\` 当前存在的 \`task_type\` 中选择。
4. 若语义不清楚或超出模板范围，必须返回澄清问题，不能猜测。
5. 本地校验 JSON 字段、类型、优先级和约束字段。
6. \`DecisionAgent.create_task_from_natural_language()\` 再调用现有 \`create_task()\` / HTN 模板校验。
7. 返回 \`Task\` 与独立 \`LLMPlanningReceipt\`，供调用方一并归档。

LLM 解析结果不直接进入 \`env.step()\`。当前模板仍只有 \`inspect_state\` 和 \`control_cycle\` 两类；它不是任意自然语言工艺规划器，也没有完成 mAb 上下游工序规划。当前执行入口只接受空的前置条件、空的外部依赖及 \`all_subtasks_completed\` 判据。

## 配置

通过运行环境注入以下变量，不要提交真实密钥：

- \`L3_LLM_BASE_URL\`：OpenAI-compatible API 根地址，例如供应商的 \`/v1\` 根地址。
- \`L3_LLM_MODEL\`：供应商实际提供的模型标识。
- \`L3_LLM_API_KEY\`：API 密钥。

远程 API 必须使用 HTTPS。仅允许 loopback 地址使用 HTTP。用户访问的项目展示网页不是模型 API 地址，除非服务商另行提供明确的 API 契约与鉴权方式。

## 调用示例

\`\`\`python
from l3_system.decision_agent import DecisionAgent
from l3_system.planning.llm_goal_parser import LLMGoalParser

agent = DecisionAgent()
parser = LLMGoalParser()  # 从环境变量读取配置
task, receipt = agent.create_task_from_natural_language(
    "检查当前仿真状态",
    parser,
    context={"environment_id": "AtropineEnvGym"},
)
# 将 task_to_dict(task) 与 receipt 写入同一运行记录。
# 这里仅生成任务结构；不启动仿真，也不执行动作。
\`\`\`

CLI 实际入口：

\`\`\`powershell
$env:L3_LLM_BASE_URL = "https://<provider-api-root>/v1"
$env:L3_LLM_MODEL = "<provider-model-id>"
$env:L3_LLM_API_KEY = "<secret-from-local-secret-store>"
python main.py --goal "检查当前仿真状态" --llm-intent --scenario inspect --output-dir outputs/llm-intent
\`\`\`

请在本地安全配置真实环境变量，不要把占位符或密钥提交到 GitHub。首次调用会产生外部模型 API 请求及费用。

## 审计与安全

- 仅保留请求/响应 SHA-256、模型标识、request_id、状态与时间，不保存密钥。
- 模型返回额外字段、未知任务类型、非整数优先级、非空控制约束、额外工序依赖或不支持的完成判据时拒绝。
- 网络错误、超时或格式错误时抛出异常；没有静默回退到规则模板。
- 解析成功只代表任务结构通过本地契约，不代表任务目标可达或工艺安全。
- LLM 只参与任务意图结构化；执行动作仍由 B 产生，并且必须通过 D 的审核。
- 本次 CI 使用注入的离线测试响应验证协议和拒绝路径；没有实际模型 API 凭据及服务地址时，不能声称已经完成真实模型推理验收。

## 本轮验收

新增测试覆盖：合法结构、DecisionAgent 二次校验、澄清请求、未知任务、额外动作字段、非空工艺约束、非法优先级、非法响应、缺少配置、TLS 限制、上下文长度、非有限数值，以及从 LLM 结构化意图到 A/C/D/B 仿真主链的调用边界。

## 本地大模型控制台

启用 `--llm-intent` 后，先在「下达控制任务」输入自然语言，再检查任务预览并确认运行。预览与当前状态版本绑定，仅可确认一次。只读检查推进 0 步。mAb 的控制请求使用预先配置的 GoalSpec、液位控制器和监管规则，模型输出只负责选择任务类型。模型不能把控制目标改成自然语言里指定的数值。

本次用 Ollama 的 CPU 本地模型 `qwen2.5:1.5b` 验证。先启动 Ollama 并执行 `ollama pull qwen2.5:1.5b`。以下 PowerShell 命令从仓库根目录执行。mAb 依赖按 README 安装。

```powershell
$env:L3_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:L3_LLM_MODEL = "qwen2.5:1.5b"
$env:L3_LLM_API_KEY = "ollama"
python -m l3_system.ui.app --llm-intent --environment MAbEnvGym --controller buffer-p --goal-spec configs/goals/mab_public_buffer_goal.json --goal-registry configs/goals/mab_public_buffer_registry.json --output-dir outputs/llm-web
```

浏览器访问 http://127.0.0.1:5000/。使用 Atropine 时，省略环境、控制器、GoalSpec 和 registry 参数。复验证据的命令为 `python -m experiments.verify_llm_console --output outputs/llm-verify-new`。

本地模型的 `ollama` 是回环接口占位值，不能用于外部接口认证。公开浏览器网站继续使用固定模板进行仿真，其浏览器运行环境与本地 Ollama 服务各自独立。真实测试覆盖两个环境中的只读与控制路径，仍需单独评估歧义、越权提示、多轮对话与泛化。mAb 组件 CNP、MADDPG 和项目 90%／20% 指标各有独立验收范围。


## 只读和控制的权限

命令行的 `--scenario inspect` 只允许状态检查。控制台默认权限为「仅检查状态」。需要控制时，在生成预览前显式选择「允许预览受监管的仿真控制」，随后检查页面显示的实际动作类别并确认该预览。确认请求同时绑定任务 ID、表单版本和当前仿真状态。模型输出只能在所选权限内分类。

接口拒绝含重复字段、非有限 JSON 字面量的响应，也拒绝截断、工具调用或供应商拒绝的响应。模型提供的文字解释可用于复核，是否推进仿真由程序批准的任务类型决定。已配置的液位范围、执行和监管边界仍由原有契约负责。

研究对照、通信路径和全项目验收缺口见 [项目书复核](项目书验收复核_20261201.md)。
