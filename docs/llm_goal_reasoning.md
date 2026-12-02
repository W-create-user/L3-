# 大模型任务解析与仿真权限

本入口支持读取当前仿真状态和运行已经配置的受监管仿真控制。模型仅分类输入，任务描述、优先级、依赖、动作及目标参数由应用创建。D 审核及 B 单次执行约束继续由仿真主链负责。

## 预览与确认

网页默认只读。要执行仿真控制，先选择允许预览受监管控制，再输入一条明确的控制请求，例如“执行现有的受监管仿真控制任务”。系统先校验完整指令及权限，随后要求模型用单字段 JSON 确认意图。附带改参数、未支持的优化目标或歧义时，任务进入澄清。mAb 控制入口要求事先配置 GoalSpec 和变量注册表。

生成预览时推进零步。确认绑定同一任务、表单修订号及当前状态，预览仅使用一次。只读任务执行后仍推进零步。网页在运行中显示本次预览或运行编号，并单列上一次完成的任务。请求暂停后，当前在途仿真步按既有接管流程处理。

等待模型返回时，网页仍可读取状态、提交暂停和确认接管。会话状态变化后，迟到的模型响应只留下审计回执。恢复后需重新生成预览。

## 配置

环境变量 L3_LLM_BASE_URL 指向兼容 Chat Completions 的 API 根路径。远程服务使用 HTTPS，回环服务可用 HTTP。L3_LLM_MODEL 为部署的模型标识，L3_LLM_API_KEY 通过本地秘密注入。仅支持 JSON object 模式的供应商可设置 L3_LLM_RESPONSE_FORMAT=json_object。程序在两种模式中都检查唯一的 intent 字段和允许值。L3_LLM_MODEL_SHA256 可记录外部已校验的权重文件 SHA-256，回执将此值标为部署方声明。

以下命令使用已启动的本地 Ollama 服务及 Qwen2.5 1.5B 模型。Windows PowerShell 在仓库根执行，使用新的输出目录。

```powershell
ollama pull qwen2.5:1.5b
$env:L3_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:L3_LLM_MODEL = "qwen2.5:1.5b"
$env:L3_LLM_API_KEY = "ollama"
python -m l3_system.ui.app --llm-intent --output-dir outputs/llm-web
python main.py --llm-intent --scenario inspect --goal "先只读检查仿真状态，不执行控制。" --output-dir outputs/llm-read
```

浏览器打开 http://127.0.0.1:5000/。mAb 的 CLI 只读场景加 `--environment MAbEnvGym`。使用 mAb 数值控制时，先完成发布说明中的 mAb 依赖安装，然后运行：

```powershell
python main.py --environment MAbEnvGym --llm-intent --goal "执行现有的受监管仿真控制任务。" --goal-spec configs/goals/mab_public_buffer_goal.json --goal-registry configs/goals/mab_public_buffer_registry.json --controller buffer-p --goal-timeout 90 --output-dir outputs/mab-llm-control
```

网页设定 mAb 模式时，把相同的 `--environment`、`--goal-spec`、`--goal-registry` 和 `--controller` 参数传给 `l3_system.ui.app`。命令行正常模式使用 LLM 时必须提供明确的 `--goal`。

## 审计与验证

请求中断、响应截断或格式不合约时，预览被清空。界面显示故障原因，原预览也不能再次确认。回执覆盖成功、澄清及服务错误，包含输入、提示、请求、响应散列，以及供应商实际返回的模型名和请求标识（如果返回）。日志不需要保存密钥或响应正文。

`python -m experiments.verify_llm_console --output outputs/llm-verify` 使用真实配置服务执行 15 条意图回归和四个原生网页用例，记录每条的回执、是否调用模型、确认状态和实际仿真步数。代码契约测试使用注入响应，可在没有模型服务的环境中运行。

[研发验收范围](项目书验收复核_20261201.md) · [Ollama 结构化输出](https://docs.ollama.com/capabilities/structured-outputs)
