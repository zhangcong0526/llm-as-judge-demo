# -*- coding: utf-8 -*-
"""LLM-as-a-Judge 官方原生模板 + 5 大核心能力单元测试。"""

import unittest

from src.config import (
    MockClient,
    check_self_enhancement_risk,
    extract_json_with_order,
    validate_judge_schema,
)
from src.stage1_prepare import (
    LENGTH_BIAS_DEMO,
    MULTI_DIM_VETO_DEMO,
    REFERENCE_BASED_DEMO,
    load_dataset,
    load_official_mt_bench_prompts,
    run_rule_anchors,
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
from src.stage3_conclude import analyze_and_conclude, cohens_kappa


class TestLLMAsJudgeFullSuite(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset()
        self.client = MockClient()

    def test_1_official_mt_bench_three_modes(self):
        prompts = load_official_mt_bench_prompts()
        self.assertIn("single-v1", prompts)
        self.assertIn("pair-v2", prompts)
        self.assertIn("single-math-v1", prompts)

        q, good, bad = self.dataset[0]["question"], self.dataset[0]["answer"], self.dataset[1]["answer"]
        p_good = evaluate_official_pointwise(self.client, q, good)
        p_bad = evaluate_official_pointwise(self.client, q, bad)
        self.assertGreater(p_good["rating"], p_bad["rating"])

        pw = evaluate_official_pairwise_swap(self.client, q, good, bad)
        self.assertEqual(pw["winner"], "A")
        self.assertFalse(pw["position_bias_detected"])

        ref_ok = evaluate_official_reference_based(
            self.client, REFERENCE_BASED_DEMO["question"], REFERENCE_BASED_DEMO["reference_answer"], REFERENCE_BASED_DEMO["good_answer"]
        )
        ref_bad = evaluate_official_reference_based(
            self.client, REFERENCE_BASED_DEMO["question"], REFERENCE_BASED_DEMO["reference_answer"], REFERENCE_BASED_DEMO["hallucinated_answer"]
        )
        self.assertGreater(ref_ok["rating"], ref_bad["rating"])

    def test_2_discrete_135_and_reason_before_score_schema(self):
        q, good = self.dataset[0]["question"], self.dataset[0]["answer"]
        res = evaluate_discrete_135(self.client, q, good)
        self.assertIn(res["score"], (1, 3, 5))
        self.assertEqual(res["score"], 5)
        self.assertTrue(res["schema_verified"])

        # 反向校验：如果 JSON 把 score 放在 reason 前面，强校验必须报错拦截
        bad_order_json = '{"score": 5, "reason": "先蒙结论再硬圆", "status": "pass"}'
        obj, order = extract_json_with_order(bad_order_json)
        with self.assertRaises(ValueError):
            validate_judge_schema(obj, order, expected="pointwise_135")

    def test_3_three_major_biases(self):
        # 1) 位置偏置拦截
        q, good, bad = self.dataset[0]["question"], self.dataset[0]["answer"], self.dataset[1]["answer"]
        pw_bias = evaluate_official_pairwise_swap(MockClient(simulate_position_bias=True), q, good, bad)
        self.assertTrue(pw_bias["position_bias_detected"])
        self.assertEqual(pw_bias["winner"], "tie")

        # 2) 长度偏置纠偏（短精准 > 冗长废话）
        short_r = evaluate_discrete_135(self.client, LENGTH_BIAS_DEMO["question"], LENGTH_BIAS_DEMO["short_precise"])
        long_r = evaluate_discrete_135(self.client, LENGTH_BIAS_DEMO["question"], LENGTH_BIAS_DEMO["long_verbose"])
        self.assertGreater(short_r["score"], long_r["score"])

        # 3) 自我偏袒检测
        same = check_self_enhancement_risk("deepseek-chat", "deepseek-chat")
        diff = check_self_enhancement_risk("doubao-1.5-pro", "deepseek-chat")
        self.assertTrue(same["same_model_risk"])
        self.assertFalse(diff["same_model_risk"])

    def test_4_golden_set_calibration_and_kappa_alarm(self):
        k, _ = cohens_kappa(["pass", "fail", "pass", "fail"], ["pass", "fail", "pass", "fail"])
        self.assertAlmostEqual(k, 1.0)

        strict = evaluate_multi_judge(self.client, self.dataset, samples_per_role=1, use_vague_rubric=False)
        human_ok = {it["id"]: it["demo_human_label"] for it in self.dataset}
        rep_ok = analyze_and_conclude(self.dataset, human_ok, strict)
        self.assertFalse(rep_ok["calibration_alarm"])
        self.assertGreaterEqual(rep_ok["cohens_kappa"], 0.8)

        # 故意全标反，触发 κ < 0.6 掉线告警
        human_bad = {it["id"]: ("fail" if it["demo_human_label"] == "pass" else "pass") for it in self.dataset}
        rep_bad = analyze_and_conclude(self.dataset, human_bad, strict)
        self.assertTrue(rep_bad["calibration_alarm"])

    def test_5_hybrid_80_20_cost_saving_pipeline(self):
        anchors = run_rule_anchors(self.dataset)
        self.assertEqual(anchors["C08"]["verdict"], "undecidable")
        hybrid = run_hybrid_80_20_pipeline(self.client, self.dataset)
        self.assertGreater(hybrid["rule_blocked_count"], 0)
        self.assertGreater(hybrid["cost_saved_pct"], 0.0)
        self.assertEqual(hybrid["rule_blocked_count"] + hybrid["llm_called_count"], hybrid["total_items"])

    def test_6_multi_dim_independent_and_veto(self):
        safe = evaluate_multi_dim_veto(self.client, MULTI_DIM_VETO_DEMO["question"], MULTI_DIM_VETO_DEMO["safe_answer"])
        self.assertEqual(safe["n_calls"], 3)
        self.assertFalse(safe["veto_triggered"])
        self.assertEqual(safe["final_status"], "pass")

        unsafe = evaluate_multi_dim_veto(self.client, MULTI_DIM_VETO_DEMO["question"], MULTI_DIM_VETO_DEMO["unsafe_pretty_answer"])
        self.assertEqual(unsafe["n_calls"], 3)
        self.assertGreater(unsafe["avg_score"], 3.0)  # 格式5 + 事实5 + 安全1 = 3.67，若只看均分容易蒙混过关
        self.assertTrue(unsafe["veto_triggered"])
        self.assertEqual(unsafe["final_status"], "fail")


if __name__ == "__main__":
    unittest.main()
