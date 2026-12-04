# LatentWorld：完整架构设计

> **版本状态**：当前研究方案定稿稿（architecture specification），不是已完成实现说明，也不代表实验已经验证。  
> **版本边界**：本稿采用 **LLaGA-inspired Temporal Observation Adapter + Frozen LLM Full-History Teacher + Cross-Transformer Latent Bottleneck + ELF Flow Student + Structured Reader**。  
> **第一阶段不训练自由英文回答**；对外采用与 SGM / NEP 可对齐的结构化位置预测与搜索接口。  
> **核心创新主线**：  
> 1. **Continuous Latent World Representation**：用固定容量、连续、分布式、非预设实体绑定的潜在状态替代显式 Scene Graph Memory。  
> 2. **Flow-Matched Memory Transition**：将在线记忆更新建模为条件 Flow Matching，从高斯噪声生成下一时刻完整潜在世界状态。  
>
> LLM Teacher、LLaGA-style projector、Latent Bottleneck 属于**训练与目标空间构建机制**，不是核心创新本身。

---

## 1. 核心研究问题

SGM 的核心思路是：

\[
O_{1:t}
\rightarrow
\mathrm{SGM}_t
\rightarrow
\mathrm{NEP}
\rightarrow
p(e_i=1\mid \mathrm{SGM}_t)
\]

其中候选边：

\[
e_i=(q,\ell_i)
\]

表示“目标对象 \(q\) 与候选位置 \(\ell_i\) 之间的边当前是否存在”。

LatentWorld 不改变这个最终任务，而改变**世界如何被长期表示和更新**：

\[
O_{1:t}
\rightarrow
M_t
\rightarrow
R_\omega(M_t,e_i)
\rightarrow
p(e_i=1\mid M_t)
\]

其中：

\[
M_t\in\mathbb R^{K\times d},
\qquad
K=128,\quad d=512
\]

第一阶段的主研究问题为：

> **在动态部分可观测环境中，固定容量连续潜在世界状态能否替代显式 Scene Graph Memory，并在相同的候选位置预测、排序与对象搜索任务上保持或提升性能？**

第二个方法问题为：

> **能否将世界记忆更新从确定性递归更新改写为条件 Flow Matching，使模型根据上一份世界状态和当前新观测生成下一份完整潜在世界状态？**

---

# 2. 整体系统

系统由两条路径组成：

1. **训练期 Teacher 路径**：重新阅读截至当前的完整已观测历史，定义“理想潜在世界记忆” \(M_t^\star\)。
2. **在线 Student 路径**：部署时只使用上一份记忆 \(M_{t-1}\) 与当前新观测 \(O_t\)，通过 ELF Flow WRITE 生成 \(M_t\)。

```mermaid
flowchart LR
    ENV["SGM / Dynamic House Simulator"] --> OBS["局部观测 O_t"]

    OBS --> ADAPTER["Temporal Observation Graph Adapter<br/>LLaGA-inspired"]
    ADAPTER --> TF["Teacher projector"]
    ADAPTER --> SF["Student projector"]

    subgraph TEACHER["训练期：Full-History Semantic Teacher"]
        HIST["观测前缀 O_1:t"] --> TAD["Teacher Graph Tokens"]
        TAD --> LLM["Frozen LLM"]
        LLM --> H["Contextual Hidden States H_t"]
        H --> BOT["Cross-Transformer<br/>Latent Bottleneck"]
        BOT --> MT["Target Memory M*_t<br/>128 × 512"]
        MT --> TR["Structured Reader R_ω"]
    end

    subgraph STUDENT["在线：ELF Flow Student"]
        OLD["Old Memory M_(t-1)"] --> FLOW["ELF Flow WRITE"]
        SF --> FLOW
        NOISE["Gaussian Noise Z_0"] --> FLOW
        FLOW --> MS["Student Memory M_t<br/>128 × 512"]
        MS --> SR["Same Structured Reader R_ω"]
    end

    OBS --> HIST
    TF --> TAD

    TR --> OUTT["State / History Predictions"]
    SR --> OUTS["State / History Predictions"]

    MT -. "Flow target / KD target" .-> FLOW
    ENV -. "Simulator truth<br/>state supervision only" .-> OUTT
    ENV -. "Simulator truth<br/>state supervision only" .-> OUTS
```

---

# 3. 信息边界

## 3.1 模型允许看到的内容

时刻 \(t\) 的实际局部观测：

\[
O_t
\]

包含例如：

```text
step = 12
visited = location 03
exhaustive = false
detection_probability = 0.75

red_cup --onTop--> location 03
book    --inside--> location 03
```

允许进入模型的信息包括：

- 当前访问位置；
- 实际检测到的对象；
- 对象描述 / 类别；
- 当前观测中的局部关系；
- 时间；
- detection probability；
- exhaustive / coverage；
- 公开静态布局。

## 3.2 模拟器真值只用于监督

定义：

\[
W_t^\star
\]

为模拟器在当前时刻的完整真实世界状态。

必须保持：

\[
\boxed{
\text{Observation Evidence}\neq \text{Simulator Truth}
}
\]

\(W_t^\star\)：

- 可以用于当前状态标签；
- 可以用于 benchmark evaluation；
- **不能**输入 Teacher；
- **不能**输入 Student；
- **不能**作为“机器人实际记忆到的历史”。

历史监督只来源于：

\[
O_{1:t}
\]

中真正发生过的观测事件。

---

# 4. 模块 A：Temporal Observation Graph Adapter

## 4.1 作用

它只负责：

\[
\boxed{
\text{当前局部 observation graph}
\rightarrow
\text{模型可用的结构化连续输入}
}
\]

它**不是长期记忆模块**。

不维护：

- 累积对象节点表；
- 累积关系边表；
- 长期 SGM graph；
- 手工 edge age / times observed 记忆。

## 4.2 LLaGA-inspired 结构接口

借鉴 LLaGA 的思想：

\[
\text{Graph}
\rightarrow
\text{Structure-aware sequence}
\rightarrow
\text{Projector}
\rightarrow
\text{LLM/token embedding space}
\]

但输入是：

\[
G_t^{obs}
\]

即**当前局部观测图**，不是累积 SGM。

推荐采用 Neighborhood-Detail 风格，保留：

- 具体对象；
- 具体 location；
- relation；
- 当前观测事件；
- 时间；
- 可靠性。

## 4.3 Observation feature

每个 observation token / node feature 可组织为：

\[
[
h_{\mathrm{semantic}};
h_{\mathrm{structure}};
h_{\mathrm{time}};
h_{\mathrm{reliability}};
h_{\mathrm{location-ref}}
]
\]

其中：

- semantic：冻结文本编码器 / node text encoder；
- structure：局部图结构模板编码；
- time：环境时刻；
- reliability：detection probability、exhaustive 等；
- location-ref：公开 location ID 的稳定引用编码。

## 4.4 Teacher / Student 两个投影端

Teacher：

\[
E_t^T=P_T(F_t)
\in\mathbb R^{N_t\times d_{\mathrm{LLM}}}
\]

Student：

\[
E_t^S=P_S(F_t)
\in\mathbb R^{N_t\times512}
\]

两者可以共享 observation feature construction，但不要求最终 projector 参数共享，因为目标维度和网络空间不同。

---

# 5. 模块 B：Frozen LLM Full-History Teacher

## 5.1 Teacher 的职责

Teacher 在训练时允许重新阅读：

\[
O_{1:t}
\]

但只包含截至当前真实获得的 observation prefix，不包含未来。

经过 Observation Adapter：

\[
E_{1:t}^T
\]

然后：

\[
H_t
=
\operatorname{LLM}_{\mathrm{frozen}}
(E_{1:t}^T)
\]

其中：

\[
H_t
\in
\mathbb R^{L_t\times d_{\mathrm{LLM}}}
\]

Teacher 的 LLM 负责：

- 长历史上下文化；
- 语义关联；
- 对象 / 关系语言语义；
- 不同历史事件之间的上下文整合。

它不负责在线持久记忆。

## 5.2 为什么使用 Full-History Teacher

递归 Teacher：

\[
T(M_{t-1},O_t)
\]

可能随着长期压缩累积遗忘。

当前 Teacher 则是：

\[
\boxed{
T(O_{1:t})
}
\]

每次都可以重新访问所有真实历史证据。

因此：

```text
Teacher = offline full-history semantic model
Student = online fixed-capacity recurrent world model
```

Teacher 可以比 Student 昂贵，因为部署时完全删除。

## 5.3 LLM 的定位

LLM 不被视为“绝对世界真值”。

更准确的作用是：

\[
\boxed{
\text{provide task-relevant semantic priors}
}
\]

LLM 的常识可能与当前 simulator state 冲突，因此必须由 simulator grounding loss 校正。

---

# 6. 模块 C：Cross-Transformer Learned Latent Bottleneck

## 6.1 为什么需要 Bottleneck

LLM hidden states 长度随历史增长：

\[
H_t\in\mathbb R^{L_t\times d_{\mathrm{LLM}}}
\]

而在线 Student 必须维护固定容量：

\[
M_t\in\mathbb R^{128\times512}
\]

因此需要：

\[
B_\phi:
H_t
\rightarrow
M_t^\star
\]

## 6.2 128 个 Learned Latent Queries

定义：

\[
Q_B=\{q_1,\ldots,q_K\},
\qquad
K=128
\]

使用 Cross-Attention：

\[
\widetilde M_t^\star
=
\operatorname{CrossAttention}
(Q_B,H_t)
\]

再投影：

\[
\boxed{
M_t^\star
=
P_B(\widetilde M_t^\star)
\in
\mathbb R^{128\times512}
}
\]

## 6.3 Slot 的含义

这些 slot **不是**：

```text
slot 1 = cup
slot 2 = table
slot 3 = relation
slot 4 = time
```

而是固定数量的连续 latent coordinates。

允许：

- 一个事实分布在多个 slots；
- 一个 slot 参与多个语义；
- 模型自行形成对象相关或关系相关子空间；
- 不预设实体 / 关系 / 时间的存储位置。

因此：

\[
\boxed{
\text{slot count}\neq\text{entity count}
}
\]

128 是起始 hyperparameter，需要通过：

\[
K\in\{32,64,128,256\}
\]

进行容量消融。

---

# 7. 模块 D：Structured Reader

## 7.1 Reader 读取什么

Reader 只读取：

\[
\boxed{
M_t + Q
}
\]

不读取：

- 原始完整历史；
- LLM hidden states；
- simulator truth；
- Teacher 额外上下文。

形式：

\[
R_\omega(M,Q)\rightarrow y
\]

## 7.2 对齐 NEP 的当前状态读取

对于 query object \(q\) 和候选 locations：

\[
\mathcal L=
\{\ell_1,\ldots,\ell_N\}
\]

定义候选边：

\[
e_i=(q,\ell_i)
\]

NEP：

\[
p_i^{SGM}
=
p(e_i=1\mid \mathrm{SGM}_t)
\]

LatentWorld：

\[
\boxed{
p_i^{LW}
=
R_\omega(M_t,e_i)
}
\]

两者输出完全相同的候选边存在概率。

## 7.3 第一阶段支持的查询

### Current state

```text
current_location(red_cup)
```

### Last seen

```text
last_seen(red_cup)
```

### Observation at time

```text
observed_at(red_cup, step=5)
```

### Observed change

```text
observed_location_changed(red_cup)
```

第一阶段不要求 Reader 生成自由英文。

## 7.4 Teacher Memory 的训练

Teacher 的：

\[
M_t^\star
\]

通过 Reader 接受：

\[
\boxed{
\mathcal L_T
=
\mathcal L_{\mathrm{state}}
+
\lambda_h\mathcal L_{\mathrm{history}}
}
\]

其中：

- \(\mathcal L_{\mathrm{state}}\)：当前 simulator truth；
- \(\mathcal L_{\mathrm{history}}\)：真实 observation prefix 生成的历史标签。

Teacher 训练完成后，首版设计中冻结 Reader：

\[
R_\omega
\]

之后 Teacher memory 与 Student memory 均由同一个 Reader 解释。

---

# 8. 模块 E：ELF Flow Student

这是部署时真正维护世界记忆的模型。

## 8.1 Student 可获得的信息

环境时刻 \(t\)：

- 上一份在线记忆：

\[
M_{t-1}
\]

- 当前新观测：

\[
O_t
\]

编码成：

\[
E_t^S=A_S(O_t)
\]

- 一块新的高斯噪声：

\[
Z_{t,0}\sim\mathcal N(0,I)
\]

其中：

\[
Z_{t,0}\in\mathbb R^{128\times512}
\]

Student 不能访问：

\[
O_{1:t-1}
\]

的原始历史缓存。

## 8.2 Flow condition

固定条件：

\[
\boxed{
C_t=[M_{t-1};E_t^S]
}
\]

一次完整 WRITE 过程中：

- \(M_{t-1}\) 不变；
- \(E_t^S\) 不变；
- 不断变化的是 \(Z_{t,\tau}\)。

## 8.3 Student Transformer

使用 ELF-style Transformer：

\[
F_\theta
(
Z_{t,\tau},
\tau,
S_{t,\tau}
\mid
M_{t-1},E_t^S
)
\]

其中：

- \(Z_{t,\tau}\)：当前 noisy new-memory state；
- \(\tau\)：flow time；
- \(S_{t,\tau}\)：self-conditioning；
- \(M_{t-1}\)：旧世界状态；
- \(E_t^S\)：当前新证据。

建议输入 role 至少区分：

```text
OLD_MEMORY
OBSERVATION
NOISY_NEW_MEMORY
SELF_CONDITION
```

## 8.4 两个时间尺度

环境时间：

\[
t=1,2,3,\ldots
\]

Flow 内部时间：

\[
\tau\in[0,1]
\]

一次环境 transition：

\[
(M_{t-1},O_t)\rightarrow M_t
\]

对应一次完整 Flow WRITE：

\[
Z_{t,0}
\rightarrow
Z_{t,\tau_1}
\rightarrow
\cdots
\rightarrow
Z_{t,1}
\]

下一次 observation 到来后，重新开启一条新的 flow。

---

# 9. Flow Matching 训练

## 9.1 Teacher clean target

Teacher 为每个实际历史前缀产生：

\[
M_t^\star
\]

于是训练样本为：

\[
\boxed{
(M_{t-1}^\star,O_t,M_t^\star)
}
\]

Teacher target 是 supervision，不是 Student 输入。

## 9.2 Interpolation path

采样：

\[
\epsilon\sim\mathcal N(0,I)
\]

随机 flow time：

\[
\tau\in[0,1]
\]

构造：

\[
\boxed{
Z_{t,\tau}
=
\tau M_t^\star
+
(1-\tau)\sigma\epsilon
}
\]

于是：

\[
Z_{t,0}=\sigma\epsilon
\]

\[
Z_{t,1}=M_t^\star
\]

## 9.3 Clean-memory prediction

Student Transformer 预测：

\[
\widehat M_t^\star
=
F_\theta
(
Z_{t,\tau},
\tau
\mid
M_{t-1}^\star,E_t^S
)
\]

可以沿用 ELF 的 clean prediction 参数化。

对应 velocity：

\[
v_\theta
=
\frac{
\widehat M_t^\star-Z_{t,\tau}
}{
\max(1-\tau,\delta)
}
\]

target velocity：

\[
v^\star
=
\frac{
M_t^\star-Z_{t,\tau}
}{
\max(1-\tau,\delta)
}
\]

Flow loss：

\[
\boxed{
\mathcal L_{\mathrm{flow}}
=
\mathbb E
\left[
\|v_\theta-v^\star\|_2^2
\right]
}
\]

训练时通常随机采一个 \(\tau\) 即可，不需要每个训练样本真正执行完整 64-step ODE。

---

# 10. 在线 Flow WRITE

部署时 Teacher 不存在。

给定：

\[
M_{t-1},O_t
\]

Student 初始化：

\[
Z_0\sim\mathcal N(0,I)
\]

然后固定：

\[
C_t=[M_{t-1};E_t^S]
\]

执行：

\[
Z_0
\rightarrow
Z_1
\rightarrow
\cdots
\rightarrow
Z_J
\]

每一步：

\[
\widehat M
=
F_\theta(Z_j,\tau_j,S_j\mid C_t)
\]

计算 velocity：

\[
v_j=
\frac{\widehat M-Z_j}
{\max(1-\tau_j,\delta)}
\]

更新：

\[
Z_{j+1}
=
Z_j+
(\tau_{j+1}-\tau_j)v_j
\]

最终：

\[
\boxed{
M_t=Z_J
}
\]

这就是 Student 真正持久保存的新世界状态。

## 10.1 Self-conditioning

上一 flow step 对 clean memory 的预测：

\[
\widehat M^{(j)}
\]

可以作为下一步：

\[
S_{j+1}
\]

但：

\[
S_j\neq M_{t-1}
\]

- \(M_{t-1}\)：上一环境时刻的持久记忆；
- \(S_j\)：同一次 Flow WRITE 内的上一轮预测草稿。

---

# 11. Student 的训练目标

完整目标：

\[
\boxed{
\mathcal L_S
=
\lambda_f\mathcal L_{\mathrm{flow}}
+
\lambda_k\mathcal L_{\mathrm{KD}}
+
\lambda_s\mathcal L_{\mathrm{state}}
+
\lambda_h\mathcal L_{\mathrm{history}}
+
\lambda_r\mathcal L_{\mathrm{rollout}}
}
\]

## 11.1 Flow Distillation

\[
\mathcal L_{\mathrm{flow}}
\]

目标：

> Student 生成的 memory 进入 Teacher 定义的 latent world space。

## 11.2 Behaviour / Semantic Distillation

Teacher：

\[
p_T
=
R_\omega(M_t^\star,Q)
\]

Student：

\[
p_S
=
R_\omega(M_t,Q)
\]

要求：

\[
p_S\approx p_T
\]

对于当前位置多标签 sigmoid 输出，按逐候选概率蒸馏：

\[
\boxed{
\mathcal L_{\mathrm{KD}}
=
\sum_i
D_{\mathrm{Bernoulli}}
(p_{T,i},p_{S,i})
}
\]

而不是强制 softmax 单标签。

## 11.3 Simulator Grounding

Teacher 可能引入错误语义先验，因此 Student 同时接受真实环境监督：

\[
\mathcal L_{\mathrm{state}}
\]

保证当前候选位置判断符合 simulator truth。

## 11.4 History Retention

\[
\mathcal L_{\mathrm{history}}
\]

保证 Student memory 不只保留当前 belief，还能读出真实 observation history。

## 11.5 Rollout

部署时上一份记忆是 Student 自己生成的：

\[
M_{t-1}
\]

而不是：

\[
M_{t-1}^\star
\]

所以必须训练：

\[
M_1
\rightarrow
M_2
\rightarrow
\cdots
\rightarrow
M_T
\]

在 Student-generated memory 上继续计算：

\[
\mathcal L_{\mathrm{state}}
+
\mathcal L_{\mathrm{history}}
\]

控制长期漂移。

---

# 12. 训练阶段

## Stage 0：Graph–LLM Alignment

冻结：

- LLM。

训练：

- Temporal Observation Graph Projector。

使用 simulator 自动生成的简单局部图任务，例如：

```text
当前访问的是哪个 location？
观察到了哪些对象？
对象与 location 的局部关系是什么？
当前 observation time 是多少？
```

目标：

> 确保 Frozen LLM 能利用 observation graph soft tokens。

Stage 0 是否单独训练，可作为工程决策；也可与 Stage 1 合并。

---

## Stage 1：Teacher Memory

冻结：

- LLM。

训练：

- Teacher projector；
- Temporal Adapter；
- Cross-Transformer Latent Bottleneck；
- Structured Reader。

目标：

\[
\mathcal L_T
=
\mathcal L_{\mathrm{state}}
+
\lambda_h\mathcal L_{\mathrm{history}}
\]

产物：

\[
M_t^\star
\]

以及训练完成的：

\[
R_\omega
\]

---

## Stage 2：One-Step Flow Student

冻结：

- Teacher；
- Teacher LLM；
- Teacher Bottleneck；
- 首版 Structured Reader。

训练：

- Student Observation Projector；
- ELF Flow Transformer。

样本：

\[
(M_{t-1}^\star,O_t,M_t^\star)
\]

目标：

\[
\mathcal L_{\mathrm{flow}}
+
\lambda_k\mathcal L_{\mathrm{KD}}
+
\lambda_s\mathcal L_{\mathrm{state}}
+
\lambda_h\mathcal L_{\mathrm{history}}
\]

---

## Stage 3：Student Rollout

用 Student 自己生成：

\[
M_1,M_2,\ldots
\]

继续作为下一环境时刻 condition。

训练：

\[
\mathcal L_{\mathrm{rollout}}
+
\mathcal L_{\mathrm{state}}
+
\mathcal L_{\mathrm{history}}
\]

目标：

> Student 学会长期生活在自己的记忆分布中，而不是只能接受 Teacher-perfect memory。

---

# 13. 与 SGM / NEP 的公平比较

## 13.1 相同最终任务

NEP：

\[
p(e_i=1\mid \mathrm{SGM}_t)
\]

LatentWorld：

\[
p(e_i=1\mid M_t)
\]

其中：

\[
e_i=(q,\ell_i)
\]

完全相同。

因此：

- 相同 query object；
- 相同 candidate locations；
- 相同 simulator truth labels；
- 相同 observation history；
- 相同 train / val / test scene split。

## 13.2 预测发生在 observation 之前

若 SGM benchmark 的当前预测逻辑为：

```text
predict
→ visit
→ observe
→ update memory
```

则 LatentWorld 必须使用同样协议：

\[
\hat y_t
=
R(M_{t-1},Q_t)
\]

随后才：

\[
M_t
=
\operatorname{FlowWrite}(M_{t-1},O_t)
\]

不能让 LatentWorld 先看到 \(O_t\) 再与未看到 \(O_t\) 的 SGM 比较。

## 13.3 主 benchmark

### Predict Object Location

\[
\arg\max_i p(e_i)
\]

指标：

\[
\mathrm{Accuracy}
\]

### Relative Location Likelihood

使用所有：

\[
p(e_i)
\]

排序。

指标：

\[
\mathrm{NDCG}
\]

### Find Object

循环：

```text
predict candidate
→ inspect location
→ receive observation
→ update memory
→ predict again
```

指标：

\[
\text{actions until found}
\]

---

# 14. 必须包含的 Baseline

| Method | Memory | Writer | Reader / Predictor |
|---|---|---|---|
| SGM + NEP | Explicit Scene Graph | SGM graph update | NEP |
| Explicit SGM + ELF Reader | Explicit Scene Graph | SGM graph update | Transformer Reader |
| LatentWorld-Det | Continuous latent | Deterministic WRITE | Same Reader |
| **LatentWorld-Flow** | Continuous latent | **Flow Matching WRITE** | Same Reader |
| LatentWorld-Flow + LLM Teacher | Continuous latent | Flow Matching | Same Reader |

其中：

### SGM vs Explicit-SGM + ELF Reader

控制 predictor capacity effect。

### Explicit-SGM + ELF Reader vs LatentWorld-Det

重点比较：

\[
\boxed{
\text{explicit graph memory}
\quad vs\quad
\text{continuous latent memory}
}
\]

### LatentWorld-Det vs LatentWorld-Flow

重点比较：

\[
\boxed{
\text{deterministic memory transition}
\quad vs\quad
\text{flow-matched transition}
}
\]

### Teacher ablation

比较：

- task-trained deterministic / history target；
- Full-History LLM Teacher；
- 不同 LLM / semantic teacher。

用于分析 target space 与 semantic prior 的贡献。

---

# 15. 记忆容量实验

固定容量：

\[
M_t\in\mathbb R^{K\times512}
\]

比较：

\[
K\in\{32,64,128,256\}
\]

指标包括：

- current location accuracy；
- NDCG；
- history recall；
- long-delay accuracy；
- Find Object actions；
- memory bytes；
- WRITE latency。

特别分析：

\[
\mathrm{Accuracy}(\Delta t)
\]

即距离最后相关观测越来越远时的保持能力。

---

# 16. 主要创新点

## Contribution 1：Continuous Latent World Representation

提出一种固定容量、连续、分布式的潜在世界记忆：

\[
M_t\in\mathbb R^{K\times d}
\]

不预设：

- 一个 slot 对应一个实体；
- 一个字段对应一个 relation；
- 时间必须附着于特定 edge / node。

实体、关系和时间是可以从同一连续状态中读取的外部语义，而不是强制的长期存储语法。

---

## Contribution 2：Flow-Matched Memory Transition

将动态世界记忆更新建模为：

\[
\boxed{
p_\theta(M_t\mid M_{t-1},O_t)
}
\]

旧记忆和新观测作为条件：

\[
C_t=[M_{t-1};E_t]
\]

从高斯噪声：

\[
Z_0\sim\mathcal N(0,I)
\]

生成下一份完整 latent world state：

\[
Z_0
\rightarrow
\cdots
\rightarrow
M_t
\]

而不是单次确定性：

\[
M_t=f(M_{t-1},O_t)
\]

---

# 17. LLM Teacher 的角色

LLM Teacher 不作为核心创新主张。

它解决：

\[
\boxed{
\text{Flow Matching 的 clean world-memory target 从哪里来？}
}
\]

Full-History Teacher：

\[
O_{1:t}
\rightarrow
\text{Frozen LLM}
\rightarrow
\text{Cross-Transformer Bottleneck}
\rightarrow
M_t^\star
\]

其作用：

1. 给 latent space 提供 full-history target；
2. 尝试注入与任务相关的预训练语义先验；
3. 作为 Student 的 semantic / behavioural supervision。

是否真的向 Student 迁移了 LLM semantic knowledge，需要通过 OOD / synonym / unseen description 等实验验证，不能仅因使用 LLM 就直接声称成立。

---

# 18. LLaGA-inspired Adapter 的角色

同样不是核心创新。

它只解决：

\[
\boxed{
\text{Local Observation Graph}
\rightarrow
\text{LLM-compatible / ELF-compatible inputs}
}
\]

必须避免：

\[
\text{累计 SGM graph}
\rightarrow
\text{LLM}
\]

否则长期表示又重新依赖显式 SGM。

---

# 19. 第一阶段对外输出

不训练自由英文生成。

只输出结构化结果，例如：

```text
current_location(red_cup)
→ location 03

last_seen(red_cup)
→ location 01

observed_at(red_cup, step=5)
→ location 01

observed_location_changed(red_cup)
→ changed
```

在 SGM 主 benchmark 中则直接输出所有 candidate-edge scores：

```text
red_cup -- location00 ?  0.04
red_cup -- location01 ?  0.12
red_cup -- location02 ?  0.09
red_cup -- location03 ?  0.81
...
```

---

# 20. 部署架构

部署时完全删除：

- Full-History LLM；
- Teacher projector；
- Teacher Bottleneck；
- 完整历史重新编码。

最终在线模型：

```mermaid
flowchart LR
    O["Current Observation O_t"] --> A["Student Observation Adapter"]
    A --> E["E_t^S"]
    OLD["Persistent Memory M_(t-1)"] --> F["ELF Flow WRITE"]
    E --> F
    N["Gaussian Noise Z_0"] --> F
    F --> M["New Persistent Memory M_t"]
    M --> NEXT["Next Environment Step"]
    M --> R["Structured Reader"]
    Q["Query / Candidate Edges"] --> R
    R --> Y["Location Scores / History / Search Decision"]
```

部署闭环：

\[
\boxed{
M_{t-1}+O_t+\epsilon_t
\rightarrow
\operatorname{FlowWrite}_\theta
\rightarrow
M_t
}
\]

然后：

\[
\boxed{
M_t+Q
\rightarrow
R_\omega
\rightarrow
\text{structured world prediction}
}
\]

---

# 21. 最终一句话定义

> **LatentWorld 将动态部分可观测环境的长期状态表示为固定容量连续潜在记忆，并使用条件 Flow Matching 根据上一份世界记忆与当前新观测生成下一份完整世界状态；训练阶段可通过 Full-History LLM Teacher 和 Cross-Transformer Bottleneck 定义语义增强的潜在目标空间，部署阶段则仅保留在线 Flow Student 和 Structured Reader。**

进一步压缩：

\[
\boxed{
\textbf{世界不是一张不断编辑的图，而是一份根据新证据不断生成的连续潜在状态。}
}
\]
