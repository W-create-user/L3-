# L3 公开仿真收尾验收

运行环境为 Linux x86-64 或 WSL 和 Python 3.12。先在干净的 Git 工作树安装锁定运行环境及可选 CPU 监管依赖。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt -r requirements-monitoring.txt -r deliverables/D01/requirements-d01.txt
python -m experiments.setup_a_mab
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m experiments.verify_a_release --profile closeout --output outputs/final-closeout
```

使用新输出目录以保留各次结果。报告包含实际 Python 及安装包版本、运行源码哈希、命令、退出码和结果文件校验和。检查持续执行并保留失败日志，任一用例失败时整体返回非零。

公开仿真包括 Atropine、mAb、Flask 干预、四独立进程的 ZeroMQ 恢复、mAb 联合资源争用、D01/D04/D05/D06/D07、完整 D24 和 A08 公开配对。D24 的原始轨迹审查单独核对 90 个公开回归回合与 30 组初态配对。A08 报告分别给出控制策略相对传统比例控制、同策略四角色相对单角色的效应。

mAb 联合控制先为上游、缓冲罐和捕获分量寻找可行的不同执行者，再在可选投标中按现有 CNP 规则选择。D 审核返回后、B 尝试单次模型步进前，再确认三项授予未过期且执行者仍可用。任一授予失效时，B 保留阻断回执，C 释放已确认未执行的任务。外部重置或步进使联合回合失效，重新使用前须开新回合并确认。用例中的执行者为逻辑资源，故障为明确注入事件，求解使用原生 SMPL。

监管侧的已审核状态若出现版本断档，须重新积累连续观测并确认。推理期间上下文改变时拒绝使用该次准备结果。B26 的硬围栏读取裁剪前观测，模型仍读取其已定义的控制观测通道。D04 恢复模型时，解码的文件字节与被核验的字节一致。D04 公开夹具支持编码、训练与查验契约，独立现场视觉和文本需要另行提供。

正式保留组、经校验的计量输入、联合签字和成果凭证均由各责任方交付。该公开命令只读取已公开开发数据，保存的报告以公开仿真作为验收范围。
