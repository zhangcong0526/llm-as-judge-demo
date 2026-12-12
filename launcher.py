# -*- coding: utf-8 -*-
"""桌面快捷方式一键启动器（无硬编码路径，可任意移动项目目录）。

逻辑：
1. 检查候选端口是否已运行本应用（通过 /api/health 校验 app 字段），已在跑则直接开浏览器。
2. 否则找一个可绑定的空闲端口，后台拉起 app.py，就绪后打开浏览器。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CANDIDATE_PORTS = [8765, 8766, 8767, 8768, 8769]
DETACHED = 0x00000008 | 0x20000000  # DETACHED_PROCESS | CREATE_NO_WINDOW


def is_our_server(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.2) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data.get("app") == "llm-as-judge-demo"
    except Exception:
        return False


def can_bind(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def main() -> None:
    for port in CANDIDATE_PORTS:
        if is_our_server(port):
            webbrowser.open(f"http://127.0.0.1:{port}/")
            return

    target_port = next((p for p in CANDIDATE_PORTS if can_bind(p)), None)
    if target_port is None:
        print(f"没有可用的本地端口: {CANDIDATE_PORTS}")
        return

    py_exe = sys.executable
    if os.name == "nt" and py_exe.lower().endswith("pythonw.exe"):
        candidate = Path(py_exe).with_name("python.exe")
        if candidate.exists():
            py_exe = str(candidate)

    subprocess.Popen(
        [py_exe, str(PROJECT_ROOT / "app.py"), str(target_port)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=DETACHED if os.name == "nt" else 0,
        close_fds=True,
    )

    for _ in range(60):
        time.sleep(0.25)
        if is_our_server(target_port):
            webbrowser.open(f"http://127.0.0.1:{target_port}/")
            return


if __name__ == "__main__":
    main()
