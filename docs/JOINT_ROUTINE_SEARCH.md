# Joint search with learned observation updates

The primary question is whether a conditional discrete Flow trained on partial household observations can select four pieces of furniture that contain all four target objects. We measure the advantage of preserving dependence within its generated configurations on previously unseen houses.

## Data and prediction timing

SGM samples four rooms, 16 furniture instances and 32 objects. A public search registry divides the objects into eight quartets. Each object has two public legal locations. The eight legal sites within any quartet are distinct. Each world step inspects four randomly selected pieces of furniture completely. A model predicts the next configuration after these inspections and before any new inspection.

Half of the houses have a randomly sampled, persistent household routine. The four objects in each quartet switch jointly between two complementary placements. In the remaining houses each object switches independently with the same single-object transition probability. The hidden initial orientations, dynamics family and actual moves are private. A public redraw occurs after inspections 10, 30 and 60. At a redraw either site is equally likely for each object, even given its entire observed history. At ordinary steps an object's switch probability is 0.1. The public registry and query schedule are chosen independently of private motion.

The splits contain 96 training, 24 validation and 96 held-out test houses. Acquisition uses real SGM scene moves and replays the partial sensor stream into SGMAgent. Test collection follows checkpoint selection. Household IDs label result rows and never enter a model.

## Models

The model combines frozen 48-dimensional LG-VAE public node embeddings with a learned encoder of the last 24 inspection windows for the two legal alternatives. The encoder produces continuous representations for all inventory items before query selection. During prediction the discrete Flow reads these representations, the query and the public redraw flag. Its all-MASK scores come from trainable parameters. A training-only single-object Bayesian filter supplies soft targets there. Partially revealed configurations are supervised by the actual simulated joint placement using the linear MASK-source discrete flow-matching loss. Sampling uses the absorbing path's continuous reveal times. The encoder and denoiser have no external location-probability input.

The random-order autoregressive baseline uses the same encoder, scorer, sampling budget, marginal supervision and training examples. It uses a next-coordinate objective. SGM NEP uses the official HEAT network and SGMAgent graph. Its candidate edge inputs include the same legal alternatives, public inspection features and redraw flag. It receives the same marginal teacher and hard labels, and its validated single-object distributions are sampled independently. These adaptations are reported as NEP on the new task.

## Evaluation

The primary result is four-check all-found success at public redraws in linked households. The independent-household control and ordinary decisions at steps 9, 29 and 59 are also reported. The independent analytical expectation at a redraw under uniform tie breaking is 6.25%. With knowledge of a linked quartet's routine, the best possible expected success is 50%. These are properties of the generator.

All models use the same four-check planner and 1,024 samples per context. The shuffled control independently permutes each object's column within Flow samples at the same context. This preserves the exact empirical single-object distribution. We report found-all success, single-object Top-1, joint and pair Brier scores, and paired differences with household-level bootstrap intervals. Checkpoints are selected on validation joint Brier across both dynamics and decision types. Three training seeds are fixed before evaluation. The result applies to the controlled dynamics defined here.

## SGM paper comparison on the same households

The supplement reuses all household splits and the nine selected Flow, autoregressive and NEP-HEAT checkpoints. It adds the methods in Table 1 of the [SGM paper](https://proceedings.mlr.press/v202/kurenkov23a/kurenkov23a.pdf). The four-object extension multiplies the single-object marginals of each SGM baseline and gives every predictor the same plan enumeration, tie rule and Monte Carlo budget.

| Method | Input and implementation |
|---|---|
| Random | Uniform choice between each target's two public legal furniture sites. |
| Priors | Released detailed SGM placement priors restricted to the legal sites, with uniform fallback when both weights vanish. |
| Frequentist | The released SGM agent's fraction of an object's sightings at each site. |
| Myopic | Most recent positive sighting. An unseen object gets a uniform distribution. |
| Bayesian | The released SGM agent updates its beta distributions from the same actual inspections. Prior variance is 0.05. The public sensor already returns all detections at inspected sites. |
| NEP-MLP and NEP-GCN | Pinned upstream model classes and YAML configuration, trained on the same SGM graph tensors, public alternatives, minibatches, soft targets and validation schedule as NEP-HEAT. |
| HMS | The released HMS container encoder, message layers and target-conditioned classifier are adapted to the floor–room–furniture hierarchy. The adapter uses SGM's 96-dimensional symbolic label vectors and a zero volume coordinate. A site's score is its room score times its within-room score. Occupant identities, inspection history, images and true locations are unavailable to this static model. [HMS source revision](https://github.com/StanfordVL/HMS/tree/06d24fefdfd91980d08479471a4f5a02402f1631) |
| Routine Oracle | A privileged Bayesian filter knows the true motion law and initial placement. After initialization it sees the same sensor prefix. The report gives both realized sampled-policy success and the exact conditional expected optimum. |

For budgets of five to seven checks, enumerate plans that cover both alternatives of one to three targets and one alternative of each remaining target. Choose the plan with maximum sampled joint probability and average over tied plans. The number of distinct households, decision times and model samples is the same as for four checks. Each search plan is committed before revealing its outcomes.

Inside an allocated GPU job, run `bash scripts/run_routine_paper_baselines.sh NEW_RUN ORIGINAL_ROUTINE_RUN DATASET`. It fits the additional networks, locks the selected checkpoints, and writes the four-check and extended-budget test reports under the new run. Original checkpoint hashes and per-context four-check scores for all three existing models are verified before publication.

## 四物品联合搜索的消融设计

本轮设计以已发布的完整 Flow 为参照。SGM 论文表 2 分别检验了查询边之间的自注意力、时间特征、语义特征和位置先验。我们沿用逐项移除、在同一任务上比较的设计，并增加一项直接检验离散 Flow 训练目标的对照。[SGM 论文第 6.2 节与表 2](https://proceedings.mlr.press/v202/kurenkov23a/kurenkov23a.pdf#page=8)

### 模型与单因素改动

五个版本使用同一批局部观测、查询、候选和公开重抽标记。每个版本从与完整模型匹配的随机初始化重训预测器，只实施表中一行的改动。沿用已冻结的图编码器和归一化参数。关闭输入分支时，将该分支投影后的输出置零，再经过公共 LayerNorm，以便把分支的偏置一并移除。[预测器与训练损失](../src/latentworld/routine_flow.py) · [节点编码与训练入口](../scripts/train_routine_flow.py)

| 参照的设计问题 | 拟训练的版本 | 唯一改动 | 可以检验的贡献 |
|---|---|---|---|
| SGM 的查询边交互 | 去掉跨物品交互 | 训练和采样均只返回单物品分数 `unary`，去掉由其他已揭示位置产生的 `weight * change`。各物品仍可读取公共图记忆。 | 在同一次生成中，知道杯子选了哪个位置，能否帮助决定茶包的位置？ |
| SGM 的时间特征 | 去掉显式观测窗口 | 移除 `events(role_history(history))` 整项，保留图输入。SGM 图里仍有截至当前的观测证据。 | 已有累积图记忆时，再读最近 24 步的检查记录有多少收益？ |
| SGM 的语义特征（节点输入） | 去掉图编码 | 移除 `graph(...)` 整项，保留 24 步观测、查询和候选。 | 在显式观测记录之上，48 维节点表示中包含的结构与累积证据有多少增量价值？ |
| SGM 的位置先验 | 去掉训练期贝叶斯软标签 | 把 `distill_weight` 从 0.5 调为 0，保留真实位置的单物品交叉熵及联合训练损失。 | 已知单物品移动概率的滤波器在训练时提供了多少帮助？ |
| 本项目的生成目标 | 用遮蔽位置交叉熵替换 Flow 联合损失 | 仅将 `MixturePathGeneralizedKL` 换成遮蔽位置上真实二选一答案的交叉熵。保留同一时间采样、遮蔽路径、打分网络、单物品辅助损失和推理采样器。 | 在相同的联合生成过程下，Flow 的训练目标是否比普通的遮蔽预测更有利于搜索？ |

SGM 的词向量主要表达节点语义。我们的图编码同时使用拓扑和观测证据，所以第三行衡量整个图输入的贡献。要进一步比较编码方式，可以让另一种等宽编码器读取相同的公开图。SGM 的先验还参与候选边生成，本实验所有版本始终保留每件物品的两个公开合法位置，使每次比较具有相同的候选覆盖率。[SGM 的表示与假设边](https://arxiv.org/html/2305.17537#S4.SS2) · [本项目的图证据编码](../src/latentworld/joint_pair_codec.py)

第五行保留两个合法位置作为分类类别。对一个批次中所有仍被遮蔽的物品取交叉熵均值。若整批没有遮蔽项，该次联合损失记为零，单物品辅助损失照常计算。该对照检验损失函数。完整 Flow 与自回归生成的比较见已有主结果。[Flow 损失实现](https://github.com/facebookresearch/flow_matching/blob/11568d37f8d5a080e12aa7b5305d9c35ae07d136/flow_matching/loss/generalized_loss.py)

### 评价与结果判读

- **主指标**沿用未见联动家庭在第 10、30、60 步重抽后的四次找齐率。每次先选定四处家具，再按四件是否全部命中计分。同步报告单物品 Top-1 和联合 Brier（越低越好）。独立家庭和日常移动分别报告，检查效果是否随联动条件改变。
- **配对比较**使用相同的 96/24/96 个训练、验证和测试家庭，以及种子 41、42、43。每个种子对齐训练样本与初始化，训练 3,000 次更新，批量 16，AdamW 学习率 0.0004，宽度 64。每 750 步用 256 个样本估计验证集四种条件合并的联合 Brier，取最低者。最终每次决策采样 1,024 套配置，沿用同一个搜索规划器和并列规则。主结果报告“完整 Flow 减去变体”的百分点差值，先在户内平均时刻与种子，再在 48 个联动家庭上配对自举 5,000 次，给出 95% 区间。[训练配置](../configs/joint_routines.json) · [配对统计](../scripts/report_routine_search.py)
- **组合诊断**额外保存每次预测对 16 种配置的采样计数。联动家庭的两套摆法互补，只需将真实四位配置逐位取反，就得到另一套。待采样结束后，用两套摆法的计数之和除以 1,024，得到样本落在该家庭两套真实摆法上的比例。若都押在其中一套，这个比例也能达到 100%，所以要结合联合 Brier 判断概率分配。已发布的逐条结果只存每次决策的指标，完整模型的这一项需从锁定权重重新采样。[计分代码](../src/latentworld/routine_metrics.py)

在同一查询内独立打乱完整 Flow 样本的四个物品列，单物品 Top-1 均为 51.16%，四次找齐率从 38.66% 降到 26.39%，配对差值为 +12.27 个百分点，95% 区间为 [+8.10, +16.67]。这是对已有预测的干预。第一行的重训可检验模型失去生成时的跨物品交互后，能否利用公共记忆弥补差距。[已发布测试报告](../results/2026-11-20_sgm_routine_search/test_report.md)

若首轮预算只够两项，优先去掉图编码、替换 Flow 联合损失，分别检验记忆表示和训练目标。完整五项共需 15 次预测器训练。设计形成于现有测试结果发布之后，新增变体的结果待测。

## 一次生成两件物品的位置

原模型要先生成一个物品的位置，其他物品才能利用这个选择。新版本每次独立抽取四件物品的一种均匀随机配对。每对都有四种合法位置组合，生成第一对时就能表达“各自的两个位置都合理，但某些搭配更常一起出现”。第二对的分布以第一对的已采样位置为条件，结果还原为原查询顺序交给四次检查规划器。

组合打分器读取原有图表示，以及两件物品在同一公开检查窗口的记录。它区分已检查、看到物品和未检查，并通过训练学习哪些位置搭配相容。配对和打分都只使用公开输入。Flow 将一对作为一项四分类变量，沿线性 MASK 路径训练和采样。配对 AR 使用完全相同的打分器和配对分布，以随机顺序预测下一对。两个版本每套摆法都调用两次生成网络，原版调用四次。[模型与采样](../src/latentworld/routine_pair_flow.py) · [离散 Flow Matching](https://arxiv.org/abs/2407.15595)

该比较设计于原测试结果发布后。使用原 96 个训练家庭、24 个验证家庭和三个种子，按原验证联合 Brier 选择检查点。每次决策采样 1,024 套，和锁定检查点的原 Flow、原 AR 配对比较。增加两个事后诊断量，分别统计样本落在该家庭两套真实摆法的比例，以及规划器选择有效摆法的比例（并列时均分）。真实摆法只供评分程序在采样完成后核对。在联动重抽时，两套等概率，所以选中有效摆法的条件期望找齐率是 50%。[验证入口](../scripts/run_routine_pair_validation.py) · [统计代码](../scripts/report_routine_search.py)

2026-11-25 的验证作业 3230259 中，联动重抽四次找齐率分别为原 Flow 41.67%、原 AR 46.76%、配对 Flow 53.70%、配对 AR 56.48%。配对 Flow 和配对 AR 的联合 Brier 分别为 0.5823 和 0.5871，选中有效摆法的比例均为 92.59%。两者找齐率的配对差值为 −2.78 个百分点，按家庭自举的 95% 区间为 [−11.11, +5.56]。12 个联动验证家庭共经历 36 次重抽，三个种子共享这些环境结果。配对 Flow 在第 10、30、60 步选到有效摆法的次数依次为 29/36、35/36、36/36。原始逐次预测和报告保存在 `runs/routine_pair_validation_20261125_103410`。

## 观测较少时的联合生成

对每个查询，计算四件物品的六个物品对在最近最多 24 步里分别共同受检多少次。共同受检指同一步里，两件物品各有至少一个合法位置被检查。只要有一对累计零次或一次，就把这次决策归入稀疏组。主分析使用验证集的联动重抽时刻，额外报告第 10 步和普通移动的第 1、2、4、8 步。每个子集内各家庭等权，三个训练种子共享家庭的实际结局。[公开观测计数](../src/latentworld/routine_data.py)

第一项实验冻结两种配对模型。在稀疏查询中先采样两对位置，再遮住最早生成的一对，用第二对和原观测重新采样第一对。每次决策比较原来的 1,024 套样本、修正后的同一批样本，以及等计算量的 1,536 套原始样本。作业 3230360 逐项复现了原验证面板中六个检查点的 16 种配置计数。12 个联动家庭共有 16 次稀疏重抽。Flow 的四次找齐率修正前后均为 48.61%，有效摆法的样本占比由 59.95% 升至 69.00%。独立家庭稀疏重抽的联合 Brier 从 1.0953 升至 1.1434。[修正与等预算比较](../scripts/evaluate_sparse_pair_revision.py)

第二项是后续探索。冻结原图编码、检查记录编码及所有原有打分参数，仅学习一个小型打分网络，读取相隔 1、2、3 步的检查记录。每个物品对都要满足共同受检至多一次、有跨步证据、两次检查之间没有公开重抽的条件。对两种模型都使用原训练家庭的稀疏查询和相同的更新预算，按原验证联合 Brier 在第 0、750、1,500 步选择权重。推理仍为两次生成、1,024 套样本。两项实验分别评估。[跨步观测模块](../src/latentworld/routine_lag_pairs.py) · [训练与验证入口](../scripts/train_sparse_pair_lags.py)

作业 3230387 训练了 1,697 个新增参数。稀疏联动重抽中，Flow 四次找齐率由 48.61% 升至 51.39%，有效方案率由 81.94% 升至 84.72%。按家庭配对的找齐率增量为 +2.78 个百分点，95% 区间为 [0.00, +8.33]。48 条带训练种子的记录中，仅第 10 步的一户在一个种子上新增一次找齐。相同模块下 AR 的找齐率为 56.94%。普通早期第 1、2、4、8 步的稀疏联动样本中，Flow 从 48.96% 升至 52.08%。独立家庭的稀疏重抽中，Flow 联合 Brier 由 1.0953 升至 1.1185。逐次预测、选择的权重和验证报告分别位于 `runs/routine_sparse_revision_20261125_105431` 和 `runs/routine_sparse_lags_20261125_110239`。

## 离散 Flow 的联合跳转

一个查询有四件物品，每件有两个公开候选位置。原配对 Flow 把物品随机分成两对，给每对一个独立的均匀揭示时刻。新过程以预先固定的概率 0.5 让两对共用一个时刻，在这次跳转中直接抽取四件物品的摆法。其余样本沿原来的两次跳转生成。每个物品对在时刻 $t$ 已揭示的概率仍为 $t$。两对同时仍被遮住的概率从 $(1-t)^2$ 变成 $0.5(1-t)^2+0.5(1-t)$。模型根据当次公开观测，以四个单物品分数和六个物品对分数之和给 16 种摆法打分。同步概率对所有家庭相同。[实现](../src/latentworld/routine_jump_flow.py) · [离散 Flow Matching 的概率路径框架](https://arxiv.org/abs/2407.15595)

训练对照沿用原路径，将两个 MASK 的可能数目在广义 KL 中求期望。每次更新都监督全遮挡时的第一次跳转，以及给定已揭示一对后的第二次跳转。加入同步路径时，再用真实整组摆法监督同步跳转的目的地。按平均每条路径的跳数归一化后，独立路径的损失权重为 2/3，整组跳转为 1/3。各模型使用同一观测网络、训练前缀、3,000 次更新、检查点选择标准和搜索预算。还用同一组训练好的权重单独评估两条生成路径。[训练和验证入口](../scripts/run_routine_jump_validation.py)

主要指标是在至少一对物品共同受检至多一次的联动重抽时刻，检查四处家具后四件全找到的比例。同时报告全部联动重抽、独立家庭和联合 Brier。联合跳转的 16 种选项来自当前的四物品二选一设定，配置枚举的成本随物品数指数增长。

三个训练种子共用 24 个验证家庭。稀疏联动重抽包含其中 12 户的 16 次决策。下表按家庭等权汇总四次检查找齐率。枚举列对 16 种摆法、物品分组和揭示顺序求和，并数值积分第二次跳转时刻。8 点与 16 点积分的最大端点概率差为 $1.6\times10^{-8}$。[枚举实现](../scripts/audit_routine_jump_distribution.py)

| 模型 | 稀疏，1,024 次采样 | 稀疏，枚举 | 全部联动，1,024 次采样 | 全部联动，枚举 |
|---|---:|---:|---:|---:|
| 原配对 Flow | 48.61% | 51.39% | 53.70% | 53.70% |
| 仅改损失估计 | 51.39% | 51.39% | 50.00% | 50.00% |
| 联合跳转 Flow | 48.61% | 51.39% | 57.41% | 57.41% |
| 配对 AR | 54.17% | 55.56% | 56.48% | 57.41% |

同一新检查点按枚举分布做决策时，两步生成、同步直接生成、混合生成在稀疏联动家庭的找齐率分别为 48.61%、51.39%、51.39%。新 Flow 在独立家庭稀疏重抽的联合 Brier 为 1.1325，原 Flow 为 1.0957。按既定的 1,024 次采样，稀疏联动上新 Flow 减 AR 的找齐率差为 −5.56 个百分点，按家庭配对的 95% bootstrap 区间为 [−16.67, +5.56]。实验数据、逐决策概率和 Slurm 日志保存在 `runs/routine_jump_flow_20261125_113839`。
