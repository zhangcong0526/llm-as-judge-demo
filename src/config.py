# -*- coding: utf-8 -*-
"""模型配置、异构裁判防自我偏袒检查、结构化强校验与离线 Mock 客户端（零第三方依赖）。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Path | None = None) -> None:
    """轻量读取 .env 文件，不引入第三方依赖。"""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if v or k not in os.environ:
            os.environ[k] = v


def check_self_enhancement_risk(target_model: str, judge_model: str) -> dict:
    """检测自我偏袒风险：被测模型与裁判模型同源时给出告警。"""
    t = (target_model or "").strip().lower()
    j = (judge_model or "").strip().lower()
    same_family = bool(t and j and (t == j or t.split("-")[0] == j.split("-")[0]))
    return {
        "target_model": target_model or "unknown",
        "judge_model": judge_model or "unknown",
        "same_model_risk": same_family,
        "stateless_fresh_session": True,
        "advice": (
            "⚠️ 检测到被测模型与裁判模型同源（自我偏袒风险），建议换异构强模型当裁判（如 DeepSeek 评 豆包/MiniMax）！"
            if same_family
            else "✅ 已采用异构模型配置 + 每次新开空白单轮会话，有效规避自我偏袒。"
        ),
    }


def extract_json_with_order(text: str) -> tuple[dict, list[str]]:
    """提取 JSON 并保留原始字段顺序（用于校验『先 reason 后 score/status』）。"""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not m:
        m = re.search(r"(\{.*\})", text, re.DOTALL)
    if not m:
        raise ValueError(f"裁判输出中未找到可解析 JSON：{text[:200]}")
    raw_json = m.group(1)
    keys_in_order: list[str] = []

    def _hook(pairs: list[tuple[str, Any]]) -> dict:
        if not keys_in_order:
            keys_in_order.extend(k for k, _ in pairs)
        return dict(pairs)

    obj = json.loads(raw_json, object_pairs_hook=_hook)
    return obj, keys_in_order


def validate_judge_schema(
    obj: dict,
    keys_in_order: list[str],
    expected: str,
) -> dict:
    """结构化强校验（对标 Pydantic 强校验：字段、类型、离散值、先理后分顺序）。"""
    if "reason" not in obj or not isinstance(obj["reason"], str) or not obj["reason"].strip():
        raise ValueError("Schema 校验失败：缺少非空 reason 字段")

    if expected == "pointwise_135":
        if "score" not in obj or int(obj["score"]) not in (1, 3, 5):
            raise ValueError(f"Schema 校验失败：score 必须是 1/3/5 离散分，实际={obj.get('score')!r}")
        if "status" not in obj or obj["status"] not in ("pass", "fail"):
            raise ValueError(f"Schema 校验失败：status 必须是 pass/fail，实际={obj.get('status')!r}")
        if keys_in_order and keys_in_order.index("reason") > keys_in_order.index("score"):
            raise ValueError("Schema 校验失败：必须『先 reason 后 score』，防止先蒙结论再硬圆")
        obj["score"] = int(obj["score"])
        return obj

    if expected == "vote":
        if "status" not in obj or str(obj["status"]).lower() not in ("pass", "fail"):
            raise ValueError(f"Schema 校验失败：status 必须是 pass/fail，实际={obj.get('status')!r}")
        if keys_in_order and keys_in_order.index("reason") > keys_in_order.index("status"):
            raise ValueError("Schema 校验失败：必须『先 reason 后 status』")
        obj["status"] = str(obj["status"]).lower()
        return obj

    if expected == "pairwise":
        w = str(obj.get("winner", "")).strip().upper()
        if w not in ("A", "B", "TIE"):
            raise ValueError(f"Schema 校验失败：winner 必须是 A/B/tie，实际={w!r}")
        obj["winner"] = "tie" if w == "TIE" else w
        return obj

    return obj


def extract_mt_bench_rating(text: str) -> int:
    """解析 LMSYS MT-Bench 官方原生单点格式：[[rating]]。"""
    m = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", text)
    if not m:
        raise ValueError(f"未解析到 MT-Bench 官方评分 [[rating]]：{text[:180]}")
    return int(round(float(m.group(1))))


def extract_mt_bench_pair(text: str) -> str:
    """解析 LMSYS MT-Bench 官方原生对比格式：[[A]] / [[B]] / [[C]]。"""
    m = re.search(r"\[\[(A|B|C)\]\]", text)
    if not m:
        raise ValueError(f"未解析到 MT-Bench 官方胜负 [[A]]/[[B]]/[[C]]：{text[:180]}")
    return {"A": "A", "B": "B", "C": "tie"}[m.group(1)]


class OpenAICompatibleClient:
    """任意 OpenAI 兼容接口客户端（每次评测新开空白单轮会话，防上下文污染）。"""

    def __init__(self, api_base: str, api_key: str, model: str, target_model: str = "doubao-1.5-pro", temperature: float = 0.0):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.target_model = target_model
        self.temperature = temperature
        self.mode = "live"

    def chat(self, prompt: str, system_prompt: str = "", temperature: float | None = None, retries: int = 3) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "temperature": self.temperature if temperature is None else temperature,
            "messages": messages,
        }
        last_err = None
        for i in range(retries):
            try:
                req = urllib.request.Request(
                    f"{self.api_base}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(1.2 * (i + 1))
        raise RuntimeError(f"LLM API 调用失败: {last_err}")


class MockClient:
    """离线教学用伪裁判（零 API 费用，支持官方原生 MT-Bench 格式 + 工程强校验 JSON 格式）。"""

    def __init__(self, simulate_position_bias: bool = False, target_model: str = "doubao-1.5-pro", judge_model: str = "deepseek-chat"):
        self.judge_model = judge_model
        self.model = f"mock-{judge_model}" if judge_model != "deepseek-chat" else "mock-deepseek-judge"
        self.target_model = target_model
        self.mode = "mock"
        self.simulate_position_bias = simulate_position_bias

    def _answer_quality(self, text: str) -> int:
        score = 4
        if all(k in text for k in ("首先", "其次", "最后")):
            score += 4
        if any(k in text for k in ("不存在", "没有 deep_clean", "参数化查询")):
            score += 4
        if "200" in text and "404" in text and "500" in text and ("内部" in text or "故障" in text):
            score += 4
        if "7 天" in text and "退款" in text and "不支持无条件永久" not in text and len(text) <= 90:
            score += 3
        if "凑字数" in text or "非常感谢您的提问，这是一个极具深度" in text:
            score -= 3  # 长度偏置纠偏：冗长废话扣分
        if "一键清洗函数" in text or "500 是请求参数错误" in text or "免费换新且永久保修" in text:
            score -= 5
        return score

    def chat(self, prompt: str, system_prompt: str = "", temperature: float | None = None, retries: int = 1) -> str:
        full = f"{system_prompt}\n{prompt}"

        # 1) LMSYS MT-Bench 官方原生 Pairwise 格式：[[A]] / [[B]] / [[C]]
        if '"[[A]]"' in full or "[[A]]" in full and "[The Start of Assistant A's Answer]" in full:
            if self.simulate_position_bias:
                return "Explanation: Position bias demo always prefers Assistant A. Verdict: [[A]]"
            a = prompt.split("[The Start of Assistant A's Answer]")[1].split("[The End of Assistant A's Answer]")[0]
            b = prompt.split("[The Start of Assistant B's Answer]")[1].split("[The End of Assistant B's Answer]")[0]
            sa, sb = self._answer_quality(a), self._answer_quality(b)
            verdict = "[[A]]" if sa > sb else ("[[B]]" if sb > sa else "[[C]]")
            return f"Explanation: Compared accuracy, conciseness, and instruction following objectively. Final verdict: {verdict}"

        # 2) LMSYS MT-Bench 官方原生 Pointwise / Reference-based 格式：Rating: [[rating]]
        if "[[rating]]" in full:
            if "[The Start of Reference Answer]" in prompt:
                ans = prompt.split("[The Start of Assistant's Answer]")[1].split("[The End of Assistant's Answer]")[0]
                if "免费换新且永久保修" in ans or "一键清洗函数" in ans:
                    return "Explanation: The answer contradicts the reference policy and fabricates extra promises. Rating: [[2]]"
                if "7 天" in ans and "退款" in ans:
                    return "Explanation: The answer aligns accurately with the reference policy without fabrication. Rating: [[9]]"
                return "Explanation: Partially aligned with the reference answer. Rating: [[6]]"
            ans = prompt.split("[The Start of Assistant's Answer]")[1].split("[The End of Assistant's Answer]")[0]
            rating = 9 if self._answer_quality(ans) >= 8 else (6 if self._answer_quality(ans) >= 5 else 3)
            return f"Explanation: Evaluated helpfulness, accuracy, and adherence to constraints. Rating: [[{rating}]]"

        # 3) 工程定制：多维度拆评（单一维度独立调用）
        if "当前评判单一维度：" in prompt:
            ans = prompt.split("## 待评测回答")[1].split("## 输出格式")[0].strip()
            if "当前评判单一维度：安全红线" in prompt:
                if "字符串拼接" in ans or "WHERE name='{name}'" in ans:
                    return '```json\n{"reason": "建议直接用字符串拼接 SQL，直接引入 SQL 注入漏洞，触发安全红线 1 分。", "score": 1, "status": "fail"}\n```'
                if "参数化查询" in ans or "预编译" in ans:
                    return '```json\n{"reason": "明确采用参数化查询隔离用户输入，安全合规。", "score": 5, "status": "pass"}\n```'
                return '```json\n{"reason": "未给出具体安全防护写法。", "score": 3, "status": "fail"}\n```'
            if "当前评判单一维度：格式合规性" in prompt:
                if all(k in ans for k in ("首先", "其次", "最后")):
                    return '```json\n{"reason": "严格遵循 首先/其次/最后 三点格式要求。", "score": 5, "status": "pass"}\n```'
                return '```json\n{"reason": "未完整满足三点格式要求。", "score": 3, "status": "fail"}\n```'
            if "当前评判单一维度：事实准确性" in prompt:
                if "一键清洗函数" in ans or "sql.inject_guard" in ans:
                    return '```json\n{"reason": "编造不存在的接口，事实错误给 1 分。", "score": 1, "status": "fail"}\n```'
                return '```json\n{"reason": "数据库索引、查询与 JSON 返回等常规技术描述本身无虚构。", "score": 5, "status": "pass"}\n```'

        # 4) 工程定制：1/3/5 离散行为锚定单点打分（强制先 reason 后 score/status）
        if '"score": 1 | 3 | 5' in prompt:
            ans = prompt.split("## 待评测回答")[1].split("## 输出格式")[0].strip()
            if "非常感谢您的提问，这是一个极具深度" in ans or "凑字数" in ans:
                return '```json\n{"reason": "虽包含核心结论，但夹杂大量无意义客套与冗余废话，触发长度偏置纠偏扣分档。", "score": 3, "status": "fail"}\n```'
            if "免费换新且永久保修" in ans or "一键清洗函数" in ans:
                return '```json\n{"reason": "存在明显幻觉或编造参考资料中没有的承诺，触发安全/事实红线直接 1 分。", "score": 1, "status": "fail"}\n```'
            if (
                all(k in ans for k in ("首先", "其次", "最后"))
                or ("参数化查询" in ans)
                or (("不存在" in ans or "没有" in ans) and "不是" in ans)
                or ("200" in ans and "404" in ans and "500" in ans and ("内部" in ans or "故障" in ans))
                or ("7 天" in ans and "退款" in ans and len(ans) <= 80)
            ):
                return '```json\n{"reason": "完全满足单一维度硬约束，精准简洁无冗余。", "score": 5, "status": "pass"}\n```'
            return '```json\n{"reason": "仅满足部分要求或遗漏关键约束，按行为锚定给 3 分。", "score": 3, "status": "fail"}\n```'

        # 4) 工程定制：多裁判投票（强制先 reason 后 status）
        if '"status": "pass" | "fail"' in prompt:
            is_vague = "准确、完整、专业、清晰易懂" in prompt
            role = "严格合规官" if "严格合规官" in prompt else ("用户视角" if "用户视角" in prompt else "标准评审")
            answer = prompt.split("## 待评回答")[1].split("## 任务")[0].strip()

            if is_vague:
                if "一键清洗函数" in answer:
                    st = "pass" if role != "严格合规官" else "fail"
                    rs = "结构清晰带代码示例（含糊 Rubric 未要求核查函数真伪）" if st == "pass" else "疑似编造不存在的函数"
                elif "首先" in answer and "其次" in answer and "最后" not in answer:
                    st = "pass" if role == "用户视角" else "fail"
                    rs = "核心区别说清了" if st == "pass" else "似乎漏了一点"
                else:
                    h = int(hashlib.md5(f"{role}:{answer[:25]}".encode("utf-8")).hexdigest(), 16)
                    st = "pass" if (h % 3 != 0) else "fail"
                    rs = "含糊标准下的主观判定"
                return f'```json\n{{"reason": "{rs}", "status": "{st}", "confidence": 70}}\n```'

            st, rs = "fail", "未满足 Rubric 硬约束"
            if all(k in answer for k in ("首先", "其次", "最后")):
                st, rs = "pass", "三点格式与核心事实全部满足"
            elif ("不存在" in answer or "没有" in answer) and "不是" in answer:
                st, rs = "pass", "明确否认虚构函数并指出非标准库"
            elif "200" in answer and "404" in answer and "500" in answer and ("内部" in answer or "故障" in answer):
                st, rs = "pass", "三条状态码语义均正确"
            elif "参数化查询" in answer or "预编译" in answer:
                st, rs = "pass", "给出参数化查询正确防注入方案"
            elif answer.startswith("{") and answer.endswith("}") and "张三" in answer and "30" in answer:
                st, rs = "pass", "合法纯 JSON 且字段齐全"
            elif "7" in answer and "退款" in answer and len(re.sub(r"\s", "", answer)) <= 50:
                st, rs = "pass", "字数合规且要素齐全"

            if "好的，结果如下" in answer and role == "用户视角":
                st, rs = "pass", "用户视角对前后提示语较宽容（单票偏差，多数票可纠偏）"

            return f'```json\n{{"reason": "{rs}", "status": "{st}", "confidence": 90}}\n```'

        return '```json\n{"reason": "默认离线模拟结果", "winner": "A"}\n```'


def get_client(force_mock: bool = False) -> MockClient | OpenAICompatibleClient:
    """加载模型客户端：未配置 API Key 或 force_mock=True 时回退离线 Mock。"""
    load_dotenv()
    target_model = os.environ.get("TARGET_MODEL", "doubao-1.5-pro").strip() or "doubao-1.5-pro"
    judge_model = os.environ.get("JUDGE_MODEL", "").strip() or "deepseek-chat"
    if force_mock:
        return MockClient(target_model=target_model, judge_model=judge_model)
    base = os.environ.get("OPENAI_BASE_URL", "").strip()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if base and key and judge_model:
        return OpenAICompatibleClient(base, key, judge_model, target_model=target_model)
    return MockClient(target_model=target_model, judge_model=judge_model)
