# B03/B04 mAb 配置修复与复现

## 发现的阻断缺陷

2026-12-01 对 main 分支静态检查发现，以下已提交实验入口引用了仓库中不存在的配置文件：

- \`experiments/verify_b03_b04.py\` 引用 \`configs/controllers/mab_buffer_pi.json\` 与 \`configs/environments/mab_physical_registry.json\`
- \`experiments/run_b04_control_study.py\` 引用相同的两个路径
- \`experiments/run_b04_mpc_closed_loop.py\` 引用不存在的物理变量注册表

这使得 B03/B04 的复现命令在进入 SMPL 环境初始化前就会因文件缺失失败。之前的主分支 CI 没有运行这三个入口，因此未捕获此问题。

## 修复内容

1. 新增 \`configs/controllers/mab_buffer_pi.json\`，作为 B04 的研究候选控制配置。
2. 将三个实验入口的注册表引用统一到已存在、版本绑定的 \`configs/goals/mab_public_buffer_registry.json\`，避免维护两份可能漂移的 1970维/9维映射。
3. 在默认 GitHub Actions 增加 \`b04-mab-control\` 工作：安装 mAb 依赖、执行 \`experiments.setup_a_mab\`、复现 B03/B04 的真实 SMPL 运行，并上传轨迹和汇总。

## 配置来源

- 被控量：mAb 缓冲罐液位，观测 index 17，物理投影单位 dm；注册表为 \`D24-buffer-model-1\`。
- 设定值：15.0 dm，目标区间为 14.95–15.05 dm，连续保持 3 步，最多 10 步。
- 采样周期：60 min，来自 \`MAbAdapter.metadata.sampling_period\`。
- 控制量：物理动作 index 7，\`BufferLevelPID\` 的源码注释和实现将其定义为缓冲罐出口流量，单位 L/min；其余动作轴保持 SMPL 稳态向量。
- PI 参数：Kp=0.2777777777777778 L/min/dm，Ki=0.0000462962962962963 L/min/(dm·min)，Kd=0。该数值与 \`l3_system/monitoring/b05_supervised.py\` 中 mAb 正常轨迹构造所使用的 PI 候选一致；不是本轮在测试集上调参所得，也不是生产最优参数。
- 公开实验配置：训练候选 seed 1610，评估 seed 1611/1612，初始液位偏移 +0.15 dm/-0.20 dm。它们来自已提交的 B04 实验脚本的预设 case。

## 复现命令

在 Linux/WSL、Python 3.12、仓库根目录运行：

\`\`\`bash
python -m pip install -r requirements-a-release.txt
python -m experiments.setup_a_mab
python -m experiments.verify_b03_b04 --output outputs/b03-b04-new
python -m experiments.run_b04_control_study --output outputs/b04-control-study-new
\`\`\`

输出目录必须不存在，避免覆盖既有失败记录。CI 会执行同样的两个验收入口并上传原始日志、轨迹、控制曲线和 JSON 汇总。

## 结论边界

本修复恢复的是一个 mAb 缓冲罐单变量 PI 研究对照的可复现入口。它不构成全流程控制、MADDPG、能耗优化、产品质量保证或工业安全认证；其余 8 个模型动作轴没有被拆分为独立控制 Agent。若 PI 在真实 SMPL 运行中未达到冻结的目标判据，实验应失败并保留原始轨迹，不得降低目标区间或删去失败 seed。


## 实际 CI 运行结果（2026-12-01）

修复分支 CI 在提交 \`36e38273d7f6e74b815a8eee222a0058abf4ab45\` 上执行成功。原始运行包由 Actions Artifact \`b03-b04-mab-control-evidence\` 保存，SHA-256 为 \`2ce7a7084e0833470bac141a140094d3727c3c8b14814ecc3732cc97717241a5\`；运行摘要已固定在 \`evidence/b03_b04_repair_20261201/summary.json\`。

- B03/B02：mAb 稳态 10 步成功；PI 训练候选和两个预设评估初态均完成 10 步，目标判据通过；动作拒绝与请求重放均未增加环境步数。
- B04：PI 训练组和两个预设评估组均在 3 步内达到液位目标，最终误差约为 -0.00240、-0.00120、+0.00160 dm；积分绝对误差分别约 2.926、1.463、1.951 dm·min。
- 负面结果保留：source steady 在 10 步后仍偏离约 0.30 dm；space midpoint 在第一次执行时返回 mAb error reward，未成功推进。它们不被删除或计为成功基线。
- MPC 未启用；本实验没有测量能耗、产品质量或全流程产能。

该证据仅支持单一缓冲罐液位的 PI 研究控制候选，不支持 mAb 全流程自主运行、MADDPG、多设备协同、20% 提效或生产验收。
