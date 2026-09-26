# ChatGLM3-6B-32K 本地部署

模型固定为 `zai-org/chatglm3-6b-32k`，revision `5e12a231fe1640a5bac73363de0044be6e20b54a`。官方配置为 28 层、4096 隐藏维度、32768 上下文；已校验的 7 个分片权重共 12,487,241,337 字节。代码保存在 `vendor/chatglm3`，原始文件未修改，来源、SHA256 和许可证随代码保存。

这是 LatentWorld 的离线 Teacher。本地部署采用直接 PyTorch 调用，支持连续嵌入、隐藏状态和输入梯度，不需要启动 HTTP 聊天服务。Student 训练、评估和最终在线推理均不加载 GLM。

## 环境和权重

当前工程使用 Python 3.10、PyTorch 2.3.1+cu121、Transformers 4.44.2；v2 增加 Accelerate 0.29.2，用于低主机内存加载。保留旧 SGM Python 3.8 环境。

```bash
cd /gpfs/work/cpt/haoranzheng23/LatentWorld
source scripts/activate.sh
python -m pip install -r requirements-flow.txt
python scripts/download_models.py --model glm \
  --target-dir /gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k --list
python scripts/download_models.py --model glm \
  --target-dir /gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k \
  --weight-mirror modelscope
```

实际下载位置为 `/gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k`；校验记录保存在相邻的 `model/manifest.json`。当前集群使用 ModelScope 镜像传输大型权重，每个文件仍按 Hugging Face 固定 revision 的大小和 SHA256 校验。下载器不改动已有 ELF/T5 模型。分块下载会保留可恢复的分块，建议为模型和下载中间文件预留约 30GB 磁盘；不会自动删除中间文件或替换校验失败的已有权重。

也可以按 Hugging Face 官方方式下载同一 revision：

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="zai-org/chatglm3-6b-32k",
    revision="5e12a231fe1640a5bac73363de0044be6e20b54a",
    local_dir="/gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k",
)
```

采用第二种方式时，仍应记录自己的模型来源和文件校验值。运行只从本地加载，不会静默联网补齐文件。

## GPU 加载检查

RTX 3090/4090 的 24GB 显存可以作为短前缀加载检查的起点。官方约 13GB 的参考值针对普通半精度推理；Teacher 的实际需求还包含输入梯度、长前缀激活和瓶颈/Reader。32K 是模型上限，不是 24GB 显卡上的训练容量保证。首轮配置 batch size 为 1，BF16，逐块梯度检查点，不量化 GLM。

在 Slurm 分配内运行：

```bash
mkdir -p runs/slurm
sbatch --time=01:00:00 scripts/run_flow.slurm glm-check \
  --length 256 --output runs/glm_check.json
```

检查会加载真实本地权重，验证最终隐藏状态与输入梯度，记录 Job ID、GPU、输入长度和峰值显存。需要继续检查较长前缀时使用新的输出路径；本次代码实施没有执行这个完整权重检查。

训练正式启动前应估计用时，确认剩余时间覆盖预计用时加 `max(20%, 30分钟)` 缓冲；资源不足时另行提交合适作业，不终止已有会话。生产脚本不自动提交其他作业。

## Teacher 的调用方式

```python
import torch
from latentworld.glm_teacher import FrozenGLM

teacher = FrozenGLM.from_local(
    "/gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k",
    device=torch.device("cuda"),
    dtype=torch.bfloat16,
    gradient_checkpointing=True,
)

# graph_embeddings: 观测投影器输出 [B, L, 4096]，可带梯度。
# valid_mask: [B, L]，1 表示真实输入，0 表示 padding。
hidden = teacher(graph_embeddings, valid_mask)  # [B, L, 4096]
# memory = bottleneck(hidden)
# loss = structured_task_loss(reader(memory, queries), labels)
# loss.backward()
```

封装处理官方 GLM 的 `[L,B,H]` 内部布局、必要的占位 input_ids、整数 attention mask，关闭 KV cache，只取最终隐藏状态。冻结 GLM 参数不会阻断输入梯度；训练投影器时不要将这一段放入 `no_grad()`。只有整个 Teacher 冻结后的目标缓存使用无梯度前向。

Teacher 每次读取完整已观测前缀，保留 GLM 的因果注意力与时间顺序；局部观测内部使用规范化记录顺序。超过上下文容量会明确报错，不截断历史或使用循环压缩替代 Full-History Teacher。

## 独立聊天演示的兼容性

固定 GLM 源码的生成缓存接口与工程的 Transformers 4.44.2 不兼容，`chat()/generate()` 不是本项目的 Teacher 接口。若要另外聊天，使用隔离环境和官方仓库的 `transformers==4.40.0` 依赖，不降级现有工程：

```bash
python3 -m venv .venv-glm-chat
.venv-glm-chat/bin/python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
.venv-glm-chat/bin/python -m pip install \
  transformers==4.40.0 tokenizers==0.19.1 huggingface-hub==0.26.5 \
  sentencepiece==0.2.0 accelerate==0.29.2 protobuf==4.25.3
```

在已分配 GPU 的进程中，用该环境执行：

```python
import torch
from transformers import AutoModel, AutoTokenizer
path = "/gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k"
tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                 torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()
answer, history = model.chat(tokenizer, "你好，请简要介绍自己。", history=[], max_new_tokens=128)
print(answer)
```

此独立聊天环境与完整 6B 聊天示例尚未在本次实施中运行。已完成的是微型官方 GLM 的隐藏状态及输入梯度测试。

参考：[官方模型](https://huggingface.co/zai-org/chatglm3-6b-32k)、[官方部署说明](https://github.com/zai-org/ChatGLM3/blob/main/DEPLOYMENT.md)、[官方依赖](https://github.com/zai-org/ChatGLM3/blob/main/requirements.txt)、[Hugging Face 下载说明](https://huggingface.co/docs/huggingface_hub/v0.26.5/en/guides/download)。
