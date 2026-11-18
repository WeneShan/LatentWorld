# 联合位置预测与多物品搜索 · 300 个训练场景

模型根据截至当前的实际观测，预测四个物品在下一时刻的联合位置。数据来自 SGM 房屋生成器和 Agent 记忆更新程序，物品移动遵循本实验设定的四类受控动力学。两种方法共享观测、候选、标签和数据划分。NEP 使用显式图记忆预测单物品概率，以边际乘积构造联合预测。LatentWorld 在每节点 48 维的连续记忆和公开索引条件下，用离散 Flow 生成四个位置。[协议与实现边界](../../docs/JOINT_NEP_BENCHMARK_V2.md)

## 结果

20 个未见测试场景，每个场景取第 10、30、60 步预测，各报告三个训练种子的均值。搜索成功要求预先选定的位置集合覆盖四件物品。

| 指标 | NEP-product | LatentWorld |
|---|---:|---:|
| 单物品预测准确率 | 52.92% | 53.89% |
| 联合 Brier，越低越好 | 0.869382 | 0.804231 |
| 检查 2 个位置的实际找齐率 | 30.00% | 35.56% |
| 检查 3 个位置的实际找齐率 | 37.22% | 55.56% |
| 检查 4 个位置的实际找齐率 | 47.78% | 71.11% |

四位置搜索中，按真实条件分布计算的期望找齐率差为 +12.33 个百分点，按家庭聚类的配对 bootstrap 95% 区间为 [+8.08, +16.75]。单物品准确率差和联合 Brier 差的区间均覆盖零。两套系统的记忆特征和预测器都不同，单项贡献需单独验证。[原始报告](comparison_report.md) · [逐种子统计与区间](comparison_summary.json)

在 1,200 张测试快照上，1,181 张的节点和边全部重建正确，153 张还同时满足所有有效历史属性的容差。验证集的计数和时间指标仍有未达标项。本轮在重建训练结束后按配置自动启动 Flow；图记忆继续由 SGM 程序更新。[验证质量门](preservation.json) · [测试重建](test_memory_preservation.json)

## 训练记录

本次在原有 100 个训练场景基础上增加 200 个，沿用原有验证和测试场景各 20 个。每个场景 60 个窗口，每个窗口检查两个位置。重建器从上轮第 38,000 步的 checkpoint 开始，以新的 AdamW 追加 80,000 次更新，选择本轮第 79,000 步的权重。NEP 与 Flow 各用种子 41、42、43 独立训练。测试前锁定模型选择。[数据清单](dataset_manifest.json) · [数据审计](dataset_audit.json) · [配置](locked_config.json) · [权重选择和哈希](selection_locked.json)

本目录还包含每个种子的验证及测试记录、NEP 预测和训练曲线。Slurm 作业步骤为 `3204536.1`，单张 RTX 3090，退出码为 0。[命令与设备](launch.json) · [实际训练源码哈希](provenance.json) · [运行状态](status.json)

## 下载与复现

在本版本的 Git checkout 根目录执行以下命令。私有仓库需要对该仓库有读取权限的 GitHub CLI 登录。数据包包含完整的 300/20/20 划分，复用的场景已解引用为普通文件。模型包包含本次最佳和最后一步权重、归一化统计、缓存，以及重新训练所需的上一轮起始权重和协议。建议在新 checkout 中解包。[GitHub Release](https://github.com/WeneShan/LatentWorld/releases/tag/joint-location-300-v1) · [文件校验和](SHA256SUMS)

```bash
gh release download joint-location-300-v1 --repo WeneShan/LatentWorld --dir downloads
(cd downloads && sha256sum -c SHA256SUMS)
mkdir -p ../dataset
tar --zstd -xf downloads/sgm-joint-300-data.tar.zst -C ../dataset
tar --zstd -xf downloads/sgm-joint-300-models.tar.zst
```

使用项目的 LG-VAE 环境和独立的 SGM 兼容解释器。将官方离散 Flow 依赖安装到项目环境；需要独立 SGM 解释器时，设置环境变量 `SGM_PYTHON`。已有归档数据可直接进入训练。下列命令在有 CUDA 的 Slurm 分配中从原始起点重跑，输出路径须是新目录。[LG-VAE 环境](../../docs/REPRODUCING_GRAPH_RECONSTRUCTION.md) · [固定版本的 Flow 依赖](../../requirements-joint-location.txt)

```bash
.venv/bin/python -m pip install --no-deps -r requirements-joint-location.txt
bash scripts/run_joint_benchmark.sh \
  --config configs/joint_nep_300.json \
  --dataset ../dataset/joint_nep_300_3204536 \
  --output runs/joint_nep_300_reproduction \
  --max-seconds 28800
```
