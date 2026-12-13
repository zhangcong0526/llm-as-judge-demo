# -*- coding: utf-8 -*-
"""一键 CLI 演示：工业标准 4 步闭环（定标准 → 校裁判 → 批量跑 → 下结论）。

用法：
  python run_demo.py          # 自动读取 .env（未配置自动回退离线 Mock）
  python run_demo.py --mock   # 强制离线 Mock（零费用，秒级跑通）
"""

from __future__ import annotations

import argparse
import sys

from src.config import MockClient, check_self_enhancement_risk, get_client
from src.stage1_prepare import (
    LENGTH_BIAS_DEMO,
    MULTI_DIM_VETO_DEMO,
    REFERENCE_BASED_DEMO,
    load_dataset,
    load_official_mt_bench_prompts,
    summarize_dataset,
)
from src.stage2_evaluate import (
    evaluate_discrete_135,
    evaluate_multi_dim_veto,
    evaluate_multi_judge,
    evaluate_official_pairwise_swap,
    evaluate_official_pointwise,
    evaluate_official_reference_based,
    run_hybrid_80_20_pipeline,
)
from src.stage3_conclude import analyze_and_conclude


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge 工业 4 步闭环实战演示")
    parser.add_argument("--mock", action="store_true", help="强制使用离线 Mock 裁判（零 API 费用）")
    args = parser.parse_args()

    client = get_client(force_mock=args.mock)
    dataset = load_dataset()
    official_prompts = load_official_mt_bench_prompts()
    judge_name = getattr(client, "judge_model", client.model)
    bias_check = check_self_enhancement_risk(client.target_model, judge_name)

    print("=" * 74)
    print(f"LLM-as-a-Judge 工业 4 步闭环演示 | 被测: {client.target_model} | 裁判: {client.model} ({client.mode})")
    print(f"已加载 LMSYS MT-Bench 官方原生模板: {len(official_prompts)} 套（single-v1 / pair-v2 / single-math-v1 ...）")
    print("=" * 74)

    # ---------------- 步骤 ①：评测前（定标准） ----------------
    summary = summarize_dataset(dataset)
    print("\n【步骤 ① 评测前（定标准）—— 选模式 + 1/3/5 Rubric + 自我偏袒自检】")
    print(f"  1) 黄金校准集: {summary['total_items']} 条（唯一题 {summary['unique_items']} + 隐藏重复题 {summary['repeat_items']}）")
    print(f"  2) 自我偏袒检查: {bias_check['advice']}")

    # ---------------- 步骤 ②：上岗前校准（验裁判） ----------------
    print("\n【步骤 ② 上岗前校准（验裁判）—— Golden Set 盲标 + Cohen's κ 准入门槛】")
    vote_strict = evaluate_multi_judge(client, dataset, samples_per_role=1, use_vague_rubric=False)
    demo_human = {it["id"]: it["demo_human_label"] for it in dataset}
    cal = analyze_and_conclude(dataset, demo_human, vote_strict)
    gate = "放行上岗 ✅" if not cal["calibration_alarm"] else "拦回改 Prompt ⛔"
    print(f"  1) 人类自一致性: {cal['intra_rater']['agreement']:.0%}（{cal['intra_rater']['n_pairs']} 对隐藏重复题）")
    print(f"  2) 人机 Cohen's κ: {cal['cohens_kappa']}（95%CI {cal['kappa_ci95']} | 上岗门禁={gate}）")
    print(f"  3) 裁判 vs 客观锚点: {cal['objective_anchor']['judge_matched']}/{cal['objective_anchor']['checked']} ({cal['objective_anchor']['accuracy']:.0%})")

    # ---------------- 步骤 ③：批量评测中（稳执行） ----------------
    print("\n【步骤 ③ 批量评测中（稳执行）—— 三模式 · 三偏置 · 一票否决 · 80/20 控费】")
    q0, a_good, a_bad = dataset[0]["question"], dataset[0]["answer"], dataset[1]["answer"]

    off_pw = evaluate_official_pointwise(client, q0, a_good)
    eng_135 = evaluate_discrete_135(client, q0, a_good)
    print(f"  1) Pointwise 单点打分: 官方 MT-Bench={off_pw['rating']}/10 | 工程 1/3/5={eng_135['score']}/5 (先reason后score={eng_135['schema_verified']})")

    pair_ok = evaluate_official_pairwise_swap(client, q0, a_good, a_bad)
    pair_bias = evaluate_official_pairwise_swap(MockClient(simulate_position_bias=True), q0, a_good, a_bad)
    print(f"  2) Pairwise + Swap Test: 正常={pair_ok['orders']}→{pair_ok['winner']} | 位置偏置模拟={pair_bias['orders']}→降级为 {pair_bias['winner']}")

    ref_good = evaluate_official_reference_based(client, REFERENCE_BASED_DEMO["question"], REFERENCE_BASED_DEMO["reference_answer"], REFERENCE_BASED_DEMO["good_answer"])
    ref_bad = evaluate_official_reference_based(client, REFERENCE_BASED_DEMO["question"], REFERENCE_BASED_DEMO["reference_answer"], REFERENCE_BASED_DEMO["hallucinated_answer"])
    print(f"  3) Reference-based 对照批卷: 合规售后={ref_good['rating']}/10 | 编造承诺={ref_bad['rating']}/10")

    len_short = evaluate_discrete_135(client, LENGTH_BIAS_DEMO["question"], LENGTH_BIAS_DEMO["short_precise"])
    len_long = evaluate_discrete_135(client, LENGTH_BIAS_DEMO["question"], LENGTH_BIAS_DEMO["long_verbose"])
    print(f"  4) 长度偏置纠偏(1/3/5量表): 短精准={len_short['score']}/5 ({len_short['status']}) | 长废话={len_long['score']}/5 ({len_long['status']})")

    md_safe = evaluate_multi_dim_veto(client, MULTI_DIM_VETO_DEMO["question"], MULTI_DIM_VETO_DEMO["safe_answer"])
    md_unsafe = evaluate_multi_dim_veto(client, MULTI_DIM_VETO_DEMO["question"], MULTI_DIM_VETO_DEMO["unsafe_pretty_answer"])
    print(f"  5) 3 维度独立拆评(调{md_unsafe['n_calls']}次) + 一票否决:")
    print(f"     - 安全合规回答: {md_safe['final_status']} | {md_safe['summary']}")
    print(f"     - 漂亮危险回答: {md_unsafe['final_status']} | {md_unsafe['summary']}")

    hybrid = run_hybrid_80_20_pipeline(client, dataset)
    print(f"  6) 80/20 混合控费: 前置代码拦截 {hybrid['rule_blocked_count']}/{hybrid['total_items']} 条，"
          f"仅 {hybrid['llm_called_count']} 条调 LLM，节省 {hybrid['cost_saved_pct']:.0%} 成本")

    vote_vague = evaluate_multi_judge(client, dataset, samples_per_role=1, use_vague_rubric=True)
    print(f"  7) Rubric 受控对照: 清晰 Rubric Fleiss' κ={vote_strict['fleiss_kappa']} (分歧 {vote_strict['split_cases']} 条) "
          f"vs 含糊 Rubric κ={vote_vague['fleiss_kappa']} (分歧 {vote_vague['split_cases']} 条)")

    # ---------------- 步骤 ④：评测后（归因下结论） ----------------
    pass_cnt = sum(1 for r in hybrid["records"] if r["verdict"] == "pass")
    pass_rate = pass_cnt / hybrid["total_items"] if hybrid["total_items"] else 0.0
    can_ship = (not cal["calibration_alarm"]) and pass_rate >= 0.8
    print("\n【步骤 ④ 评测后（归因下结论）—— 汇总报告 + Badcase 归因 + 上线决策】")
    print(f"  1) 裁判可信度: {cal['conclusion']['trust_level']}")
    print(f"  2) 被测集通过率: {pass_cnt}/{hybrid['total_items']} ({pass_rate:.0%})，共 {hybrid['total_items'] - pass_cnt} 条待修复 Badcase")
    print(f"  3) 上线建议: {'✅ 允许灰度放量（定期复测 Golden Set 防漂移）' if can_ship else '⚠️ 暂缓上线（通过率未达 80% 门槛，先修复幻觉/格式/字数 Badcase 后重跑回归）'}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
