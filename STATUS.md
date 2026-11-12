# Current status — 2026-11-13

最新工作为 SGM Agent 图记忆重建与 latent-refinement 训练，详细结果见[实验归档](results/2026-11-13_graph_reconstruction/README.md)。

- 固定 decoder 训练完成：20,000 outer updates，验证最后一步整图正确率 44.25%，新训练 checkpoint 最好为 47.55%（6k）；均未超过同起点 48.30%。
- 对照联合训练最后一步为 38.25%，新 checkpoint 最好 46.40%。
- 两轮 best checkpoint 都保留 update 0；不得把保留起点误报为提升。
- 冻结轮次 decoder 参数／缓冲区 SHA-256 完全一致；任务 3163643.6 正常 exit 0。
- 最新这些图重建实验没有启动 Flow、没有读取 test；逐图 oracle 使用验证标签，只能说明可解码 latent 的存在，不能当作泛化成绩或 Flow 训练目标。
- 当前表示是 N×24 加注册表/q，未达成固定容量完整世界记忆；历史属性保留仍未验证。

旧状态记录见 [LEGACY_STATUS](docs/LEGACY_STATUS.md)。
