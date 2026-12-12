# -*- coding: utf-8 -*-
"""阶段三：评测后（Golden Set 黄金集校准、Cohen's κ 告警、客观锚点仲裁与下结论）。"""

from __future__ import annotations

import random

from .stage1_prepare import run_rule_anchors


def cohens_kappa(a: list[str], b: list[str]) -> tuple[float, float]:
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = ("pass", "fail")
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if pe >= 1.0:
        return 1.0, po
    return (po - pe) / (1.0 - pe), po


def kappa_bootstrap_ci(a: list[str], b: list[str], n_boot: int = 500, seed: int = 42) -> list[float]:
    n = len(a)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    ks = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ks.append(cohens_kappa([a[i] for i in idx], [b[i] for i in idx])[0])
    ks.sort()
    return [round(ks[int(0.025 * len(ks))], 3), round(ks[min(len(ks) - 1, int(0.975 * len(ks)))], 3)]


def analyze_and_conclude(
    dataset: list[dict],
    human_labels: dict[str, str],
    judge_eval: dict,
) -> dict:
    unique_items = [x for x in dataset if x["kind"] == "unique"]
    repeat_items = [x for x in dataset if x["kind"] == "repeat"]
    judge_by_id = {x["id"]: x for x in judge_eval["items"]}
    anchors = run_rule_anchors(dataset)

    # 1) 人工标注自一致性（隐藏重复题）
    repeat_checks = []
    for rep in repeat_items:
        src_id = rep["repeat_of"]
        h_orig, h_rep = human_labels.get(src_id), human_labels.get(rep["id"])
        if h_orig and h_rep:
            repeat_checks.append({
                "repeat_id": rep["id"],
                "source_id": src_id,
                "orig_label": h_orig,
                "repeat_label": h_rep,
                "consistent": h_orig == h_rep,
            })
    intra_rate = (
        round(sum(1 for r in repeat_checks if r["consistent"]) / len(repeat_checks), 3)
        if repeat_checks else None
    )

    # 2) Golden Set 人机对齐
    human_seq, judge_seq = [], []
    confusion = {"hp_jp": 0, "hp_jf": 0, "hf_jp": 0, "hf_jf": 0}
    disagreements = []
    anchor_hits = anchor_total = 0

    for it in unique_items:
        iid = it["id"]
        h = human_labels.get(iid)
        j_info = judge_by_id.get(iid)
        if not h or not j_info:
            continue
        j = j_info["majority"]
        human_seq.append(h)
        judge_seq.append(j)
        confusion[f"h{'p' if h == 'pass' else 'f'}_j{'p' if j == 'pass' else 'f'}"] += 1

        anc = anchors.get(iid, {"verdict": "undecidable", "why": ""})
        if anc["verdict"] in ("pass", "fail"):
            anchor_total += 1
            if j == anc["verdict"]:
                anchor_hits += 1

        if h != j:
            if anc["verdict"] == j:
                arbitration = "程序硬断言支持裁判（疑似人工手滑漏标）"
            elif anc["verdict"] == h:
                arbitration = "程序硬断言支持人工（裁判误判，需修改裁判 Prompt/Rubric）"
            else:
                arbitration = "纯语义题无程序锚点，需多人复核并细化 Rubric 行为锚点"
            disagreements.append({
                "id": iid,
                "category": it["category"],
                "case_type": it["case_type"],
                "human": h,
                "judge": j,
                "anchor": anc["verdict"],
                "anchor_why": anc["why"],
                "arbitration": arbitration,
            })

    kappa, agreement = cohens_kappa(human_seq, judge_seq)
    ci95 = kappa_bootstrap_ci(human_seq, judge_seq)
    anchor_acc = round(anchor_hits / anchor_total, 3) if anchor_total else None
    judge_pass_rate = round(judge_seq.count("pass") / len(judge_seq), 3) if judge_seq else 0.0
    human_pass_rate = round(human_seq.count("pass") / len(human_seq), 3) if human_seq else 0.0

    calibration_alarm = kappa < 0.6
    if kappa >= 0.8 and (anchor_acc is None or anchor_acc >= 0.85):
        trust_level = "高可信（Golden Set 校准通过，可接入自动化回归流水线）"
        decision = "人机一致率达标且通过客观锚点校验，结论可采信；下一步针对失败样本优化被测模型/RAG。"
    elif kappa >= 0.6:
        trust_level = "基本达标（κ ≥ 0.6，可用于初筛，边界样本需人工复核）"
        decision = "裁判基本可用，建议复盘分歧样本、收紧 Rubric 行为锚点后再扩大评测规模。"
    else:
        trust_level = "🚨 校准掉线告警（κ < 0.6，禁止直接用于上线决策）"
        decision = "已触发一致率掉线告警！请先修改裁判提示词/Rubric 或检查人类标注一致性，重新校准至 κ ≥ 0.6 再放行。"

    return {
        "n_evaluated": len(human_seq),
        "human_pass_rate": human_pass_rate,
        "judge_pass_rate": judge_pass_rate,
        "cohens_kappa": round(kappa, 3),
        "raw_agreement": round(agreement, 3),
        "kappa_ci95": ci95,
        "calibration_alarm": calibration_alarm,
        "confusion": confusion,
        "intra_rater": {"n_pairs": len(repeat_checks), "agreement": intra_rate, "details": repeat_checks},
        "objective_anchor": {"checked": anchor_total, "judge_matched": anchor_hits, "accuracy": anchor_acc},
        "disagreements": disagreements,
        "conclusion": {
            "trust_level": trust_level,
            "decision": decision,
            "caveat": f"Demo Golden Set n={len(human_seq)}（生产建议 30~50+ 道黄金题，95%CI={ci95}），且 κ 高只代表一致、正确性由客观锚点兜底。",
        },
    }
