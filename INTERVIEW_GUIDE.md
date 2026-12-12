# LLM-as-a-Judge 面试答题全攻略（工业标准 4 步闭环）

这份攻略与本项目代码一一对应，帮你用**绝不会被资深面试官挑刺的工业 4 步闭环**，完整回答 BOSS 直聘 5 大高频考点。

---

## 零、先搞清大方向：LLM-as-a-Judge 是方法论，不是单一框架

- **学术源头**：LMSYS FastChat 的 **MT-Bench**（NeurIPS 2023）最早系统定义了 Pointwise / Pairwise / Reference-based 三种模式与位置/长度/自我偏袒三大偏置。本项目内置其原版 `judge_prompts.jsonl` 作为经典基准对照。
- **2025–2026 企业生产主流框架**：
  - **Promptfoo**：CI/CD 自动化回归、多模型批量跑批；
  - **DeepEval**：G-Eval、自定义离散 Rubric、Pydantic 强校验；
  - **RAGAS**：专注 RAG 忠实度与上下文召回；
  - **Langfuse / LangSmith**：线上可观测 + 自动 LLM-as-a-Judge 评估；
  - **轻量自研（如本 Demo）**：80/20 代码硬断言前置 + 异构 LLM 裁判 + Golden Set 校准。

---

## 一、30 秒电梯版（工业 4 步闭环，直接背）

> “我落地 LLM-as-a-Judge 走标准 **4 步闭环**：
> 1. **评测前定标准**：按场景选 Pointwise / Pairwise / Reference-based，拆单一维度写死 **1/3/5 离散行为锚定**，强制 JSON **先 `reason` 后 `score/status`**，并配异构裁判模型；
> 2. **上岗前校裁判**：先拿 30–50 道 **Golden Set 黄金集**让真人盲标（埋隐藏重复题），算人机 **Cohen's κ**（`< 0.6` 拦回改 Prompt，达标才放行裁判持证上岗）；
> 3. **批量评测中稳执行**：走 **80/20 混合流水线**——80% 代码硬断言前置一票否决省费用，20% 语义题交给独立异构 LLM 裁判（3 维度拆评红线 1 分一票否决 + AB/BA Swap Test 去位置偏置 + 冗余扣分去长度偏置 + 强校验重试）；
> 4. **评测后归因下结论**：汇总分场景通过率，抽检 Badcase 定位模型短板与新边界，给出放量或打回决策，并定期复测 Golden Set 防裁判漂移。”

---

## 二、5 大高频考点逐条拆解（对应本项目代码）

### 1. 裁判模式选型（`data/official_mt_bench_prompts.jsonl` + `src/stage2_evaluate.py`）
- **常规批量回归 → Pointwise（单点，MT-Bench `single-v1`）**：成本 `O(N)`，适合每日 CI 看绝对通过率。
- **对比新老 Prompt / 模型选型（豆包 vs DeepSeek）→ Pairwise（成对盲测 PK，MT-Bench `pair-v2`）**：相对比较更稳。
- **测 RAG 规程 / 售后问答 → Reference-based（对照参考资料批卷，MT-Bench `single-math-v1`）**：必须注入参考标准答案，防模型瞎编承诺。

### 2. 评分细则 Rubric 设计（`src/stage1_prepare.py` + `src/stage2_evaluate.py`）
- **单一维度拆开评 + 一票否决**：事实准确、格式合规、安全红线拆成 3 次独立调用，红线 1 分直接一票否决，防止“格式 5 分 + 事实 5 分 + 安全 1 分”加权平均混到 3.67 分蒙混过关。
- **1/3/5 离散行为锚定**：写死每一档扣分证据。
- **先理后分（CoT）**：Schema 强校验 `reason` 必须排在 `score`/`status` 前，防先蒙结论再硬圆。

### 3. 裁判 3 大偏置纠偏（`src/config.py` + `src/stage2_evaluate.py`）
- **自我偏袒**：换异构裁判（如 DeepSeek 评 豆包/MiniMax）+ 每次新开空白单轮会话；代码层同源自动告警。
- **位置偏置**：强制 **AB/BA Swap Test**，两次归一化一致才算真赢，否则降级 `tie`。
- **长度偏置**：Rubric 显式扣冗余废话分，并用“短精准 vs 长废话”对照集验证。

### 4. 裁判校准（上岗前门禁 Gate，对应 `src/stage3_conclude.py`）
- **为什么在批量评测前做？** 避免未校准的裁判花钱跑完几千条全量评测后才发现 `κ = 0.4` 全作废。
- **关键指标**：隐藏重复题测人工自一致性 + 人机 **Cohen's κ**（`≥0.6` 初筛 / `≥0.8` 自动回归；`<0.6` 拦回改 Prompt）+ Bootstrap 95% CI + 程序客观锚点仲裁（**κ 高只说明一致，不说明正确**）。

### 5. 工程化落地与混合控费（`src/stage2_evaluate.py`）
- **80/20 混合判定**：前置代码硬断言一票否决（0 次调 LLM，Demo 实测直接省 60% 费用），仅语义题调独立 LLM 裁判。
- **强校验 + 重试 + 并发**：校验字段/类型/枚举/顺序 + 失败重试 + `ThreadPoolExecutor` 并发加速（生产可再加 Pydantic + 哈希缓存防重复扣费）。
