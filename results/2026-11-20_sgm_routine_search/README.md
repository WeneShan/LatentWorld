# 家庭联动与四物品搜索

每个家庭有 4 个房间、16 处家具和 32 件物品。一次查询指定 4 件物品，每件都有两个公开候选位置，4 组候选互不重叠。模型读取截至当前的局部观测，预测移动后的配置，再一次选定要检查的家具。四件物品全部落在所选家具中计为成功。[任务、数据生成与各基线实现](../../docs/JOINT_ROUTINE_SEARCH.md)

训练、验证和测试分别使用 96、24 和 96 个家庭，各半数采用联动或独立移动。第 10、30、60 步会重新抽取位置，第 9、29、59 步用于评估日常移动。每个种子对每个测试家庭做 6 次决策，合计每种方法 1,728 条测试记录。三个种子共享这 96 个测试家庭，置信区间按家庭配对自举。[配置](protocol.json) · [模型选择和哈希](selection_locked.json) · [运行记录](execution.json)

## 主要结果

在主指标“联动家庭重新抽取位置，检查四处找齐四件”上，Flow 得到 **38.66%**，自回归模型为 **43.98%**，SGM 三种 NEP 中最高的 NEP-GCN 为 **16.67%**。Flow 相对 NEP-GCN 的差值为 **+21.99 个百分点**，95% 区间为 **+16.09 至 +27.89**。Flow 相对自回归模型的差值为 **−5.32 个百分点**，区间为 **−11.23 至 +0.69**。[四次检查测试报告](test_report.md)

单独打乱 Flow 样本中各物品的列会精确保留每件物品的经验位置分布，找齐率从 **38.66% 降到 26.39%**。放宽预算后，Flow 在同一组家庭上用 5、6、7 次检查的实测找齐率依次为 **45.37%、48.96%、52.20%**。已知联动规律的 Oracle 在重抽时面对两个等概率、逐物品互补的配置，4 至 7 次检查的理论期望均为 50%。表中另外给出有限样本上的实测值。[多预算测试报告](test_budgets.md)

| 结果 | 验证集 | 测试集 |
|---|---|---|
| 四次检查、单物品 Top-1、联合与成对 Brier 分数 | [报告](val_report.md) · [JSON](val_summary.json) | [报告](test_report.md) · [JSON](test_summary.json) |
| 4 至 7 次检查的找齐率及 Oracle 理论期望 | [报告](val_budgets.md) · [JSON](val_budgets.json) | [报告](test_budgets.md) · [JSON](test_budgets.json) |
| 逐条决策与所选训练步 | [种子 41](41/) · [种子 42](42/) · [种子 43](43/) | 每行用 `house`、`step`、`seed` 和 `method` 对齐 |

Random、Priors、Frequentist、Myopic、Bayesian、HMS 和各 NEP 版本沿用单物品输出，取四个边际分布的乘积参加联合搜索。HMS 使用作者的层级网络和本任务的符号输入。Oracle 知道初始位置和真实运动规律。原实验的 Flow、自回归模型与 NEP-HEAT 权重保持锁定，其原始四次检查记录已经逐条复核。[原始实验审计与选择清单](parent/) · [补充实验完成记录](completed.json)

## 在 CPU 上复算报告

从仓库根目录运行以下代码。Python 环境只需安装 NumPy。它在临时目录中从 72 个已归档的分种子文件复算两套报告，并逐文件核对结果。

```bash
PYTHONPATH=src:scripts python3 - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from report_routine_search import report
from finish_routine_paper_baselines import budget_report

archive = Path('results/2026-11-20_sgm_routine_search').resolve()
cfg = json.loads((archive / 'protocol.json').read_text())
with TemporaryDirectory() as tmp:
    output = Path(tmp)
    for seed in cfg['seeds']:
        (output / str(seed)).symlink_to(archive / str(seed), target_is_directory=True)
    for split in ('val', 'test'):
        report(output, cfg, split)
        budget_report(output, cfg, split)
        for suffix in ('report.md', 'summary.json', 'budgets.md', 'budgets.json'):
            name = f'{split}_{suffix}'
            assert (output / name).read_bytes() == (archive / name).read_bytes(), name
print('Verified all eight report files')
PY
```

## 从选定权重重新预测

Release 的数据包包含 216 个家庭的观测、标签、SGM 图张量及 HMS 使用的 SGM 文本特征缓存。模型包包含 18 份选定的预测器权重、冻结的记忆编码器、归一化参数、公开输入的潜在表示缓存和原实验核验所需的源码。结果 ZIP 可以单独下载。[GitHub Release](https://github.com/WeneShan/LatentWorld/releases/tag/sgm-routine-search-v1) · [SHA-256 校验和](https://github.com/WeneShan/LatentWorld/releases/download/sgm-routine-search-v1/SHA256SUMS) · [原实验冻结源码](https://github.com/WeneShan/LatentWorld/tree/7be2b63935a9d1e756ea47c1bf3703bda845c685)

在本 Release 对应的干净 checkout 根目录解包。GitHub CLI 需要对私有仓库有读取权限。

```bash
gh release download sgm-routine-search-v1 --repo WeneShan/LatentWorld --dir downloads/sgm-routine-search-v1
(cd downloads/sgm-routine-search-v1 && sha256sum -c SHA256SUMS)
mkdir -p ../dataset
tar --zstd -xf downloads/sgm-routine-search-v1/sgm-routines-data.tar.zst -C ../dataset
tar --zstd -xf downloads/sgm-routine-search-v1/sgm-routines-models.tar.zst
```

按仓库说明准备 `.venv` 中的现代 PyTorch/LG-VAE 环境，以及 `../reproduce/SGM/.venv` 中的 SGM 兼容环境。后者需要 PyG、torchvision 和 `en_core_web_sm`。在已分配的 CUDA/Slurm GPU 上执行下列命令。脚本读取随包提供的模型选择记录，检出固定提交的 HMS，重新生成验证和测试的逐条预测，然后校验原实验结果。使用新的空输出目录运行同一入口可重新训练追加的 NEP-MLP、NEP-GCN 与 HMS。[环境说明](../../docs/REPRODUCING_GRAPH_RECONSTRUCTION.md) · [联合预测依赖](../../requirements-joint-location.txt) · [训练与评估入口](../../scripts/run_routine_paper_baselines.sh)

```bash
bash scripts/run_routine_paper_baselines.sh \
  runs/sgm_paper_routines_20261120_0009 \
  runs/joint_routines_20261119_183057 \
  ../dataset/joint_routines_20261119_183057
```
