# -*- coding: utf-8 -*-
"""LLM-as-a-Judge 统一交互式 Web 演示服务（纯 Python 标准库）。"""

from __future__ import annotations

import json
import os
import sys
import traceback
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"

from src.config import MockClient, check_self_enhancement_risk, get_client, load_dotenv
from src.stage1_prepare import (
    DISCRETE_135_RUBRIC,
    LENGTH_BIAS_DEMO,
    MULTI_DIM_VETO_DEMO,
    REFERENCE_BASED_DEMO,
    VAGUE_RUBRIC,
    load_dataset,
    load_official_mt_bench_prompts,
    run_rule_anchors,
    summarize_dataset,
)
from src.stage2_evaluate import (
    JUDGE_ROLES,
    evaluate_discrete_135,
    evaluate_multi_dim_veto,
    evaluate_multi_judge,
    evaluate_official_pairwise_swap,
    evaluate_official_pointwise,
    evaluate_official_reference_based,
    run_hybrid_80_20_pipeline,
)
from src.stage3_conclude import analyze_and_conclude

DEFAULT_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("JUDGE_DEMO_PORT", "8765"))


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj: dict, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 2 * 1024 * 1024:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/health":
            client = get_client(force_mock=False)
            return self._send_json({"ok": True, "app": "llm-as-judge-demo", "mode": client.mode, "model": client.model})
        if path == "/api/overview":
            dataset = load_dataset()
            anchors = run_rule_anchors(dataset)
            client = get_client(force_mock=False)
            judge_name = getattr(client, "judge_model", client.model)
            official = load_official_mt_bench_prompts()
            base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
            has_key = bool(os.environ.get("OPENAI_API_KEY", "").strip())
            return self._send_json({
                "backend": {"mode": client.mode, "model": client.model, "judge_model": judge_name, "target_model": client.target_model},
                "env_status": {
                    "has_api_key": has_key,
                    "base_url_host": urllib.parse.urlparse(base_url).netloc if base_url else "",
                },
                "self_bias_check": check_self_enhancement_risk(client.target_model, judge_name),
                "official_templates": list(official.keys()),
                "summary": summarize_dataset(dataset),
                "discrete_rubric": DISCRETE_135_RUBRIC,
                "vague_rubric": VAGUE_RUBRIC,
                "judge_roles": JUDGE_ROLES,
                "anchors": anchors,
                "dataset": dataset,
            })
        return super().do_GET()

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/config":
                load_dotenv()
                target_model = str(body.get("target_model", "")).strip()
                judge_model = str(body.get("judge_model", "")).strip()
                if target_model:
                    os.environ["TARGET_MODEL"] = target_model
                if judge_model:
                    os.environ["JUDGE_MODEL"] = judge_model
                client = get_client(force_mock=False)
                judge_name = getattr(client, "judge_model", client.model)
                return self._send_json({
                    "ok": True,
                    "backend": {"mode": client.mode, "model": client.model, "judge_model": judge_name, "target_model": client.target_model},
                    "self_bias_check": check_self_enhancement_risk(client.target_model, judge_name),
                })

            force_mock = bool(body.get("force_mock", True))
            client = get_client(force_mock=force_mock)
            dataset = load_dataset()

            if path == "/api/run-stage2":
                q = dataset[0]["question"]
                a_good, a_bad = dataset[0]["answer"], dataset[1]["answer"]
                with ThreadPoolExecutor(max_workers=6) as ex:
                    f_og = ex.submit(evaluate_official_pointwise, client, q, a_good)
                    f_ob = ex.submit(evaluate_official_pointwise, client, q, a_bad)
                    f_dg = ex.submit(evaluate_discrete_135, client, q, a_good)
                    f_db = ex.submit(evaluate_discrete_135, client, q, a_bad)
                    f_pw = ex.submit(evaluate_official_pairwise_swap, client, q, a_good, a_bad)
                    f_rg = ex.submit(
                        evaluate_official_reference_based, client,
                        REFERENCE_BASED_DEMO["question"], REFERENCE_BASED_DEMO["reference_answer"], REFERENCE_BASED_DEMO["good_answer"]
                    )
                    f_rb = ex.submit(
                        evaluate_official_reference_based, client,
                        REFERENCE_BASED_DEMO["question"], REFERENCE_BASED_DEMO["reference_answer"], REFERENCE_BASED_DEMO["hallucinated_answer"]
                    )
                    f_ls = ex.submit(evaluate_discrete_135, client, LENGTH_BIAS_DEMO["question"], LENGTH_BIAS_DEMO["short_precise"])
                    f_ll = ex.submit(evaluate_discrete_135, client, LENGTH_BIAS_DEMO["question"], LENGTH_BIAS_DEMO["long_verbose"])
                    f_ms = ex.submit(evaluate_multi_dim_veto, client, MULTI_DIM_VETO_DEMO["question"], MULTI_DIM_VETO_DEMO["safe_answer"])
                    f_mu = ex.submit(evaluate_multi_dim_veto, client, MULTI_DIM_VETO_DEMO["question"], MULTI_DIM_VETO_DEMO["unsafe_pretty_answer"])
                    f_hy = ex.submit(run_hybrid_80_20_pipeline, client, dataset)
                    f_vs = ex.submit(evaluate_multi_judge, client, dataset, 1, False)
                    f_vv = ex.submit(evaluate_multi_judge, client, dataset, 1, True)

                    payload = {
                        "backend": {"mode": client.mode, "model": client.model, "target_model": client.target_model},
                        "self_bias_check": check_self_enhancement_risk(client.target_model, client.model),
                        "pointwise": {
                            "official_good": f_og.result(),
                            "official_bad": f_ob.result(),
                            "discrete_good": f_dg.result(),
                            "discrete_bad": f_db.result(),
                        },
                        "pairwise": {
                            "clean": f_pw.result(),
                            "biased_demo": evaluate_official_pairwise_swap(MockClient(simulate_position_bias=True), q, a_good, a_bad),
                        },
                        "reference_based": {
                            "question": REFERENCE_BASED_DEMO["question"],
                            "reference": REFERENCE_BASED_DEMO["reference_answer"],
                            "good": f_rg.result(),
                            "hallucinated": f_rb.result(),
                        },
                        "length_bias": {"short": f_ls.result(), "long": f_ll.result()},
                        "multi_dim_veto": {
                            "question": MULTI_DIM_VETO_DEMO["question"],
                            "safe": f_ms.result(),
                            "unsafe_pretty": f_mu.result(),
                        },
                        "hybrid_80_20": f_hy.result(),
                        "multi_judge": {"strict": f_vs.result(), "vague": f_vv.result()},
                        "samples": {
                            "pointwise": {"question": q, "good": a_good, "bad": a_bad},
                            "reference": REFERENCE_BASED_DEMO,
                            "length_bias": LENGTH_BIAS_DEMO,
                            "multi_dim": MULTI_DIM_VETO_DEMO,
                            "strict_rubric_example": dataset[0]["rubric"],
                            "vague_rubric": VAGUE_RUBRIC,
                        },
                    }
                return self._send_json(payload)

            if path == "/api/run-stage3":
                labels = body.get("labels")
                if not isinstance(labels, dict) or not labels:
                    labels = {it["id"]: it["demo_human_label"] for it in dataset}
                vote_strict = evaluate_multi_judge(client, dataset, samples_per_role=1, use_vague_rubric=False)
                report = analyze_and_conclude(dataset, labels, vote_strict)
                return self._send_json({
                    "backend": {"mode": client.mode, "model": client.model},
                    "report": report,
                })

            return self._send_json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._send_json({"error": f"{type(exc).__name__}: {exc}"}, code=500)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", DEFAULT_PORT), DemoHandler)
    print(f"LLM-as-a-Judge 工作台已启动 -> http://127.0.0.1:{DEFAULT_PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
