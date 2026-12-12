# LLM-as-a-Judge 工业 4 步闭环实战与面试 Demo

一个**零第三方依赖、支持离线 Mock 与真实 DeepSeek/OpenAI 异构模型切换**的独立项目，内置 **LMSYS MT-Bench 官方原版模板**，完整实现标准工业 4 步闭环：

> **① 评测前（定标准） → ② 上岗前（校裁判 Gate） → ③ 批量评测中（稳执行与控费） → ④ 评测后（归因下结论）**

## 30 秒快速开始

- **新手对照教程**：按步骤跟读 [USAGE_SOP.md](USAGE_SOP.md)（边点边学 + 面试复述演练），速查话术见 [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md)。
- **Web 交互工作台**：双击桌面快捷方式 **`LLM-as-Judge 评测实战`**，或运行 `python app.py` 后访问 `http://127.0.0.1:8765`。
- **CLI 一键演示**：
  - 离线 Mock：`python run_demo.py --mock`
  - 真实大模型（已配 `.env`）：`python run_demo.py`
- **单元测试**：`python -m unittest discover -s tests -v`

## 核心覆盖（对齐 BOSS 直聘 5 大高频考点）

1. **官方原生 MT-Bench 三模式**：`Pointwise (single-v1)`、`Pairwise (pair-v2 + Swap Test)`、`Reference-based (single-math-v1)`。
2. **Rubric 精设计**：1/3/5 离散行为锚定 + JSON 强校验先 `reason` 后 `score/status` + **3 维度独立拆评（调 3 次）红线 1 分一票否决**。
3. **3 大偏置纠偏**：位置偏置（AB/BA Swap Test）、长度偏置（短精准 vs 长废话扣分）、自我偏袒（异构检测告警 + 单轮空白会话）。
4. **上岗前校准门禁（Gate）**：Golden Set 盲标 + 隐藏重复题自一致性 + **Cohen's κ**（`< 0.6` 拦截改 Prompt）+ 95% CI + 客观锚点仲裁。
5. **80/20 混合控费与并发**：前置代码硬断言一票否决（0 次调 LLM，节省 60% 调用成本）+ 强校验重试 + 多线程并发加速。
