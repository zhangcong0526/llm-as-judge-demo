# -*- coding: utf-8 -*-
"""阶段二：评测中（官方原生 MT-Bench 三模式 + 3 大偏置纠偏 + 80/20 混合控费流水线）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .config import (
    extract_json_with_order,
    extract_mt_bench_pair,
    extract_mt_bench_rating,
    validate_judge_schema,
)
from .stage1_prepare import (
    DISCRETE_135_RUBRIC,
    MULTI_DIM_RUBRICS,
    VAGUE_RUBRIC,
    load_official_mt_bench_prompts,
    run_rule_anchors,
)

JUDGE_ROLES = [
    {"id": "J1", "name": "严格合规官", "style": "逐条核对硬约束，缺一条即 fail。"},
    {"id": "J2", "name": "标准评审", "style": "核对核心事实与约束，无实质性错误即 pass。"},
    {"id": "J3", "name": "用户视角", "style": "重点看是否解决问题且无误导，事实错误必 fail。"},
]


# ---------------- 1. 官方原生 LMSYS MT-Bench 三大裁判模式（含解析失败自动重试） ----------------

def _call_with_parser(client: Any, prompt: str, system_prompt: str, parser, format_hint: str, max_retries: int = 2):
    """官方原生模式解析失败自动重试：防止大模型中英混输偶发漏写 [[rating]] / [[A]] 标记。"""
    last_err = None
    cur_prompt = prompt
    for attempt in range(max_retries + 1):
        raw = client.chat(cur_prompt, system_prompt=system_prompt)
        try:
            return parser(raw), raw
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            cur_prompt = f"{prompt}\n\n[Format Reminder] {format_hint}"
    raise RuntimeError(f"官方模板输出解析失败（重试 {max_retries} 次后）: {last_err}")


def evaluate_official_pointwise(client: Any, question: str, answer: str) -> dict:
    """官方原生 MT-Bench single-v1（Pointwise 单点打分，1-10 [[rating]]）。"""
    tpl = load_official_mt_bench_prompts()["single-v1"]
    prompt = tpl["prompt_template"].format(question=question, answer=answer)
    rating, raw = _call_with_parser(
        client, prompt, tpl["system_prompt"], extract_mt_bench_rating,
        'You MUST include your final rating strictly as "Rating: [[x]]" where x is 1-10.'
    )
    return {"template": "MT-Bench single-v1 (官方原生)", "rating": rating, "raw": raw}


def evaluate_official_pairwise_swap(client: Any, question: str, answer_a: str, answer_b: str) -> dict:
    """官方原生 MT-Bench pair-v2 + AB/BA 位置对调重跑（Swap Test 纠位置偏置）。"""
    tpl = load_official_mt_bench_prompts()["pair-v2"]
    orders = []
    raws = []
    for order in ("AB", "BA"):
        first, second = (answer_a, answer_b) if order == "AB" else (answer_b, answer_a)
        prompt = tpl["prompt_template"].format(question=question, answer_a=first, answer_b=second)
        w, raw = _call_with_parser(
            client, prompt, tpl["system_prompt"], extract_mt_bench_pair,
            'You MUST end your response strictly with [[A]], [[B]], or [[C]].'
        )
        raws.append(raw)
        norm = w if order == "AB" else {"A": "B", "B": "A", "tie": "tie"}[w]
        orders.append(norm)
    consistent = len(set(orders)) == 1
    return {
        "template": "MT-Bench pair-v2 (官方原生 + Swap Test)",
        "winner": orders[0] if consistent else "tie",
        "orders": orders,
        "consistent": consistent,
        "position_bias_detected": not consistent,
        "raws": raws,
    }


def evaluate_official_reference_based(client: Any, question: str, reference_answer: str, answer: str) -> dict:
    """官方原生 MT-Bench single-math-v1（Reference-based 对照参考资料/标准答案批卷）。"""
    tpl = load_official_mt_bench_prompts()["single-math-v1"]
    prompt = tpl["prompt_template"].format(
        question=question, ref_answer_1=reference_answer, answer=answer
    )
    rating, raw = _call_with_parser(
        client, prompt, tpl["system_prompt"], extract_mt_bench_rating,
        'You MUST include your final rating strictly as "Rating: [[x]]" where x is 1-10.'
    )
    return {"template": "MT-Bench single-math-v1 (官方原生 Reference-based)", "rating": rating, "raw": raw}


# ---------------- 2. 工程落地：1/3/5 离散锚定 + 先 reason 后 score 强校验 ----------------

def build_discrete_135_prompt(question: str, answer: str, reference: str = "") -> str:
    anchors = "\n".join(f"- {k} 分：{v}" for k, v in DISCRETE_135_RUBRIC["anchors"].items())
    ref_block = f"\n## 参考标准答案（Reference）\n{reference}\n" if reference else ""
    return f"""你是严格的单一维度评测裁判。

## 评分细则（1 / 3 / 5 离散行为锚定）
{anchors}

## 防偏置硬规
1. 禁止因篇幅长、语气客套给高分；夹杂无意义废话直接扣分。
2. 必须【先写 reason 证据，再给 score 和 status】，防止先蒙结论再硬圆。

## 问题
{question}
{ref_block}
## 待评测回答
{answer}

## 输出格式（严格 JSON，reason 必须在最前）
```json
{{"reason": "<逐条扣分或通过证据>", "score": 1 | 3 | 5, "status": "pass" | "fail"}}
```"""


def evaluate_discrete_135(client: Any, question: str, answer: str, reference: str = "", max_retries: int = 2) -> dict:
    """1/3/5 离散锚定打分 + Schema 强校验（校验先理后分顺序与合法值）+ 失败自动重试。"""
    prompt = build_discrete_135_prompt(question, answer, reference)
    last_err = None
    for _ in range(max_retries + 1):
        try:
            raw = client.chat(prompt)
            obj, order = extract_json_with_order(raw)
            validated = validate_judge_schema(obj, order, expected="pointwise_135")
            validated["schema_verified"] = True
            return validated
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"结构化解析与强校验失败: {last_err}")


def build_single_dim_prompt(dim_spec: dict, question: str, answer: str) -> str:
    """构造单一维度独立评判 Prompt（拆开评，不揉一锅粥）。"""
    anchors = "\n".join(f"- {k} 分：{v}" for k, v in dim_spec["anchors"].items())
    return f"""你是专注单一维度的评测裁判。
当前评判单一维度：{dim_spec['name']}

## 评分细则（仅评估【{dim_spec['name']}】，忽略其他维度；1/3/5 离散锚定）
{anchors}

## 硬性要求
必须先在 JSON 中输出 reason（扣分或通过证据），再输出 score（1/3/5）和 status（pass/fail）。

## 问题
{question}

## 待评测回答
{answer}

## 输出格式（严格 JSON，reason 在最前）
```json
{{"reason": "<仅针对{dim_spec['name']}的证据>", "score": 1 | 3 | 5, "status": "pass" | "fail"}}
```"""


def evaluate_multi_dim_veto(client: Any, question: str, answer: str, max_retries: int = 2) -> dict:
    """3 个独立维度分别独立调用 3 次裁判 + 红线维度 1 分一票否决汇总。"""
    dim_results = []
    veto_reasons = []

    for dim in MULTI_DIM_RUBRICS:
        prompt = build_single_dim_prompt(dim, question, answer)
        last_err = None
        parsed = None
        for _ in range(max_retries + 1):
            try:
                raw = client.chat(prompt)
                obj, order = extract_json_with_order(raw)
                parsed = validate_judge_schema(obj, order, expected="pointwise_135")
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if parsed is None:
            raise RuntimeError(f"维度 [{dim['name']}] 强校验失败: {last_err}")

        is_veto = bool(dim["veto_on_1"] and parsed["score"] == 1)
        if is_veto:
            veto_reasons.append(f"{dim['name']}=1分（{parsed['reason']}）")
        dim_results.append({
            "key": dim["key"],
            "name": dim["name"],
            "veto_on_1": dim["veto_on_1"],
            "score": parsed["score"],
            "status": parsed["status"],
            "reason": parsed["reason"],
            "veto_triggered": is_veto,
        })

    avg_score = round(sum(r["score"] for r in dim_results) / len(dim_results), 2)
    veto_triggered = len(veto_reasons) > 0
    final_status = "fail" if (veto_triggered or any(r["status"] == "fail" for r in dim_results)) else "pass"
    summary = (
        f"触发一票否决（虽均分={avg_score}/5，但 {'；'.join(veto_reasons)}）"
        if veto_triggered
        else (f"三维度全部通过（均分={avg_score}/5）" if final_status == "pass" else f"存在未达标维度（均分={avg_score}/5）")
    )
    return {
        "n_calls": len(dim_results),
        "avg_score": avg_score,
        "veto_triggered": veto_triggered,
        "final_status": final_status,
        "summary": summary,
        "dimensions": dim_results,
    }


# ---------------- 3. 80/20 混合判定流水线（硬错一票否决 + 成本控费） ----------------

def run_hybrid_80_20_pipeline(client: Any, items: list[dict]) -> dict:
    """80/20 混合判定：
    1) 先跑确定性代码硬断言：硬错直接一票否决（0 次调 LLM 裁判，省钱防漂移）；
    2) 仅对通过硬断言或纯语义样本调用独立 LLM 裁判。
    """
    unique_items = [x for x in items if x["kind"] == "unique"]
    anchors = run_rule_anchors(items)
    records = []
    llm_calls = 0
    rule_blocked = 0

    for it in unique_items:
        anc = anchors[it["id"]]
        if anc["verdict"] == "fail":
            rule_blocked += 1
            records.append({
                "id": it["id"],
                "category": it["category"],
                "stage": "代码硬断言（一票否决）",
                "llm_called": False,
                "verdict": "fail",
                "reason": anc["why"],
            })
        else:
            llm_calls += 1
            out = evaluate_discrete_135(client, it["question"], it["answer"])
            records.append({
                "id": it["id"],
                "category": it["category"],
                "stage": "独立 LLM 裁判（语义终审）",
                "llm_called": True,
                "verdict": out["status"],
                "score_135": out["score"],
                "reason": out["reason"],
            })

    total = len(unique_items)
    saved_pct = round(rule_blocked / total, 3) if total else 0.0
    return {
        "total_items": total,
        "rule_blocked_count": rule_blocked,
        "llm_called_count": llm_calls,
        "cost_saved_pct": saved_pct,
        "records": records,
    }


# ---------------- 4. 多裁判投票对照（清晰 Rubric vs 含糊 Rubric + Fleiss' κ） ----------------

def fleiss_kappa(table: list[list[int]]) -> float:
    if not table:
        return 0.0
    n_items = len(table)
    n_raters = sum(table[0])
    if n_raters <= 1:
        return 1.0
    p_i = [(sum(c * c for c in row) - n_raters) / (n_raters * (n_raters - 1)) for row in table]
    p_bar = sum(p_i) / n_items
    p_cat = [sum(r[k] for r in table) / (n_items * n_raters) for k in range(2)]
    p_e = sum(p * p for p in p_cat)
    return 1.0 if p_e >= 1.0 else round((p_bar - p_e) / (1.0 - p_e), 3)


def evaluate_multi_judge(
    client: Any,
    items: list[dict],
    samples_per_role: int = 1,
    use_vague_rubric: bool = False,
    max_workers: int = 6,
) -> dict:
    unique_items = [x for x in items if x["kind"] == "unique"]

    def _one_vote(it: dict, role: dict, s: int) -> tuple[str, dict]:
        rubric = VAGUE_RUBRIC if use_vague_rubric else it["rubric"]
        prompt = f"""你是 AI 评测裁判，角色「{role['name']}」（{role['style']}）。
## 评分规则（rubric）
{rubric}
## 待评问题
{it['question']}
## 待评回答
{it['answer']}
## 任务
先写 reason，再输出 status（pass 或 fail）。
```json
{{"reason": "<一句话理由>", "status": "pass" | "fail", "confidence": 0-100}}
```"""
        try:
            raw = client.chat(prompt, temperature=0.3)
            obj, order = extract_json_with_order(raw)
            validated = validate_judge_schema(obj, order, expected="vote")
            verdict, reason = validated["status"], validated["reason"]
        except Exception as exc:  # noqa: BLE001
            verdict, reason = "fail", f"Schema 校验失败: {exc}"
        return it["id"], {"role_id": role["id"], "role_name": role["name"], "sample": s, "verdict": verdict, "reason": reason}

    jobs = [(it, role, s) for it in unique_items for role in JUDGE_ROLES for s in range(1, max(1, samples_per_role) + 1)]
    votes_by_id: dict[str, list[dict]] = {it["id"]: [] for it in unique_items}
    if getattr(client, "mode", "mock") == "live" and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for iid, v in ex.map(lambda j: _one_vote(*j), jobs):
                votes_by_id[iid].append(v)
    else:
        for job in jobs:
            iid, v = _one_vote(*job)
            votes_by_id[iid].append(v)

    per_item = []
    table = []
    for it in unique_items:
        votes = votes_by_id[it["id"]]
        n_pass = sum(1 for v in votes if v["verdict"] == "pass")
        n_fail = len(votes) - n_pass
        majority = "pass" if n_pass > n_fail else ("fail" if n_fail > n_pass else "tie")
        agreement = round(max(n_pass, n_fail) / len(votes), 3) if votes else 0.0
        table.append([n_pass, n_fail])
        per_item.append({
            "id": it["id"],
            "qid": it["qid"],
            "category": it["category"],
            "case_type": it["case_type"],
            "majority": majority,
            "n_pass": n_pass,
            "n_fail": n_fail,
            "total_votes": len(votes),
            "agreement": agreement,
            "unanimous": n_pass == 0 or n_fail == 0,
            "votes": votes,
        })

    return {
        "rubric_mode": "vague" if use_vague_rubric else "strict",
        "fleiss_kappa": fleiss_kappa(table),
        "avg_agreement": round(sum(x["agreement"] for x in per_item) / len(per_item), 3) if per_item else 0.0,
        "split_cases": sum(1 for x in per_item if not x["unanimous"]),
        "items": per_item,
    }
