# 固定版本的仿真运行镜像

镜像包含 Python 3.12.14、Linux x86-64 发布依赖、固定版本的 SMPL 源码和 mAb 所需的 MPCTools 补丁。应用以非特权用户执行。CI 分别运行原生 Atropine 只读和带进程内 ZeroMQ 的原生 mAb 液位任务，再归档镜像 ID、压缩包、SHA-256 与两段日志。

## 从源代码构建

在 GitHub 仓库根目录执行。GitHub Actions 使用被测提交号作为镜像标签和 OCI revision。

```bash
revision=$(git rev-parse HEAD)
docker build --build-arg "L3_REVISION=$revision" --tag "l3-runtime:$revision" .
docker run --rm --network none "l3-runtime:$revision" --scenario inspect
docker run --rm --network none "l3-runtime:$revision" --environment MAbEnvGym --transport zmq \
  --goal-spec /opt/l3/configs/goals/mab_public_buffer_goal.json \
  --goal-registry /opt/l3/configs/goals/mab_public_buffer_registry.json \
  --controller buffer-p --goal-timeout 90
```

## 使用 CI 产物

从对应提交的 `Verify four-agent prototype` 工作流下载 `smpl-runtime-image`。先执行 `sha256sum -c SHA256SUMS`，再用 `docker load -i l3-runtime.tar.gz` 导入。用对应提交号替换示例中的标签。模型供应商、训练依赖和 CA 文件独立配置。运行镜像验证覆盖仿真 CLI，网页和本地 Ollama 的演示由宿主机启动。

## 在 Linux 主机上使用 Python 环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m experiments.setup_a_mab
python -m pip check
```

镜像按仿真用途构建，只读检查和受监管运行都可以在断网状态复跑。第三方基础镜像固定到摘要，Git 依赖固定到源码及补丁提交。构建日志、镜像 ID 和产物哈希用于核对实际交付。
