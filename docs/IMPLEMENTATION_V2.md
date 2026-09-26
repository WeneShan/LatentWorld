# v2 实现约定与验收边界

本实现以根目录 `LatentWorld_完整架构设计.md` 为模型依据。根据用户后续要求，实验范围仅包含完整 LatentWorld 和 SGM＋NEP-HEAT；原文第 14、15 节的其他对照与容量消融不进入当前工作。记忆容量固定 128×512，无自由语言训练。

## 参数与数据流

- Teacher：冻结 GLM；训练观测投影、两层 Cross-Transformer 瓶颈和 ELF-B＋NEP 风格 Reader。Stage 0 合并到 Teacher 阶段。
- Teacher 输出和初始查询定义固定潜在坐标；冻结后复制槽位坐标给 Student，不为槽位绑定实体。
- Writer 与 Reader 使用两个独立 ELF-B 参数集合。Teacher 与 Student 使用同一份冻结 Reader 权重。
- WRITE 显式区分旧记忆、当前观测、噪声新记忆与 self-conditioning 四种角色。所有记忆/观测集合不使用阅读序号 RoPE；GLM 历史路径保留原本的位置机制。
- Reader 对记忆行置换不敏感；Writer 的对应测试同时置换记忆、噪声及槽位坐标。没有递归到达顺序不变性的主张。
- 文本特征由已有冻结 T5 提供；固定位置字符串使用稳定内容编码。特征缓存不作为可查询的世界历史，在线模型不保存事件列表。

## 阶段与标签对齐

`M[p]` 表示消费前 p 条观测之后的记忆，`M[0]` 只含公开布局。状态监督读取 `M[p]` 预测第 p+1 步，发生在该步观测之前。历史监督只从前 p 条实际观测产生；未观测对象为 unknown，不用模拟器真值补写历史。

- Teacher：状态 BCE＋历史 BCE，GLM 参数无梯度，但输入投影器有梯度。
- Student：Teacher 旧记忆条件下，单个随机流时间的 velocity MSE＋逐候选 Bernoulli KL＋状态/历史 BCE。
- Rollout：使用 Student 自身记忆、完整 Euler 写入，优化目标记忆 MSE＋状态/历史 BCE；四步截断反向传播。
- 默认 16 个 Euler 步、噪声标准差 1、分母下限 0.05、self-conditioning 概率 0.5。各项权重初始为 1。这些是实现默认值，不代表已经完成超参数验证。

Teacher 先用验证集选取目标空间，再冻结、缓存训练/验证场景。缓存带 Teacher 权重和配置指纹、数据 manifest 摘要、实际 public 前缀摘要及张量校验。Student 不随训练改变 Reader 或缓存目标。部署不加载 Teacher；文件中保留目标空间标识用于追溯。

模型 checkpoint v2 与旧检查点分离。继续训练须使用同一阶段、配置、数据和目标空间；优化器、随机状态与 rollout 窗口边界记忆一并恢复。旧 `model.py/training.py/evaluation.py` 保留给 `legacy_cli`。

## SGM 适配

SGM 原始 `predict_location_heterogeneous` 未提供 `return_probs`。补充该返回分支，将同位置的多条关系边按最大原始分数聚合，保持原始边 argmax 的位置结果和并列处理。正常 `return_probs=False` 路径保持原算法。改动保存在 `vendor/sgm/v2_score_export.patch`，固定源版本及原文件摘要保留在 vendor manifest。

统一评估不改 SGM 的网络、训练损失、先验和图更新；只增加得分输出及状态大小记录。固定轨迹用同一观测序列；交互搜索使用同一世界/检测机制，允许两种策略访问不同位置。报告检查数据、场景、世界摘要和预测时序。

## 验收记录

验收使用 CPU 微型模型，不进行正式收敛训练。覆盖冻结 GLM 输入梯度、Reader 梯度、信息隔离、多标签/unknown、排列性质、流采样条件、跨时刻梯度、训练恢复、缓存校验与无 Teacher 导出。SGM 另外用已有 NEP-HEAT 在 CPU 比较原始位置预测与新得分接口。

具体通过数量、耗时与日志见本目录的 `VALIDATION_V2.md`。完整 GLM 权重加载、长前缀显存、真实 Teacher/Student 训练和主方法比较尚未执行。
