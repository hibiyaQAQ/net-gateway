"""
AI Gateway 本地代理 — 含 WebUI 管理界面。

启动:
  python gateway.py
  python gateway.py --port 8080

配置文件:
  gateway/.env        — 初始配置（可选，会被 config.json 覆盖）
  gateway/config.json — WebUI 保存的配置（优先于 .env）
  http://localhost:8080/admin  — 管理界面
"""

import argparse
import itertools
import json
import os
import random
import threading
import time
from functools import wraps
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from flask import Flask, Response, abort, jsonify, render_template, request

# ---- 加载 .env ----
ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

# ---- 默认值 ----
CONFIG_FILE = ROOT / "config.json"

app = Flask(__name__, template_folder=str(ROOT / "templates"))
start_time = time.time()
_total_requests = 0


def _env_list(key: str):
    return [u.strip() for u in os.environ.get(key, "").split(",") if u.strip()]


# ---- 运行时配置（模块级可变） ----
_runtime: dict = {
    "config_urls": _env_list("NETLIFY_CONFIG_URLS") or [os.environ.get("NETLIFY_CONFIG_URL", "http://localhost:8888/api/config")],
    "strategy": os.environ.get("NETLIFY_CONFIG_STRATEGY", "round_robin"),
    "default_max_tokens": int(os.environ.get("DEFAULT_MAX_TOKENS", "32000")),
    "admin_token": os.environ.get("ADMIN_TOKEN") or None,
    "client_token": os.environ.get("CLIENT_TOKEN") or None,
}

# 从 config.json 覆盖（优先级最高）
if CONFIG_FILE.exists():
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        for k in ("config_urls", "strategy", "default_max_tokens", "admin_token", "client_token"):
            if k in saved:
                _runtime[k] = saved[k]
    except Exception:
        pass

# ---- 轮询状态 ----
_lock = threading.Lock()
_rr_cycle = itertools.cycle(range(len(_runtime["config_urls"])))
_failover_index = 0

FATAL_STATUSES = {402, 403, 429}


def _rebuild_cycle():
    global _rr_cycle
    with _lock:
        _rr_cycle = itertools.cycle(range(len(_runtime["config_urls"])))


# ---- Auth ----
def _check_auth(token_type: str) -> Optional[str]:
    token = _runtime.get(f"{token_type}_token")
    if not token:
        return None  # 未设 token 则放行
    auth = request.headers.get("Authorization", "")
    return auth == f"Bearer {token}"


def admin_auth(f):
    @wraps(f)
    def wrap(*a, **kw):
        if not _check_auth("admin"):
            abort(401)
        return f(*a, **kw)
    return wrap


def client_auth(f):
    @wraps(f)
    def wrap(*a, **kw):
        if not _check_auth("client"):
            return jsonify(error="Unauthorized"), 401
        return f(*a, **kw)
    return wrap


# ---- 配置获取 ----
def _pick_config() -> int:
    global _failover_index
    urls = _runtime["config_urls"]
    st = _runtime["strategy"]
    if st == "random":
        return random.randrange(len(urls))
    if st == "failover":
        return _failover_index
    # round_robin
    with _lock:
        return next(_rr_cycle)


def _config_at(index: int):
    url = _runtime["config_urls"][index]
    resp = requests.get(url, timeout=10)
    if not resp.ok:
        raise RuntimeError(f"Config fetch failed [{url}]: {resp.status_code}")
    data = resp.json()
    if data.get("error"):
        raise RuntimeError(f"Config error [{url}]: {data['error']}")
    return data["gatewayUrl"], data["gatewayKey"]


def _next_failover() -> int:
    global _failover_index
    with _lock:
        _failover_index = (_failover_index + 1) % len(_runtime["config_urls"])
        print(f"[failover] → config #{_failover_index}: {_runtime['config_urls'][_failover_index]}")
        return _failover_index


# ---- 代理核心 ----
def proxy(path):
    global _total_requests
    _total_requests += 1

    index = _pick_config()

    try:
        gateway_url, gateway_key = _config_at(index)
    except RuntimeError:
        if _runtime["strategy"] == "failover" and len(_runtime["config_urls"]) > 1:
            index = _next_failover()
            gateway_url, gateway_key = _config_at(index)
        else:
            raise

    body = request.get_data(as_text=True)
    if body:
        try:
            parsed = json.loads(body)
            if "/v1/chat/completions" in path:
                if parsed.get("max_tokens") is None and parsed.get("max_completion_tokens") is None:
                    parsed["max_tokens"] = _runtime["default_max_tokens"]
            elif "/v1/messages" in path:
                if parsed.get("max_tokens") is None:
                    parsed["max_tokens"] = _runtime["default_max_tokens"]
            body = json.dumps(parsed)
        except json.JSONDecodeError:
            pass

    headers = {}
    if "/v1/messages" in path:
        headers["x-api-key"] = gateway_key
        headers["anthropic-version"] = request.headers.get("anthropic-version", "2023-06-01")
    else:
        headers["Authorization"] = f"Bearer {gateway_key}"
    if request.content_type:
        headers["Content-Type"] = request.content_type

    is_streaming = "stream" in (body or "") and '"stream":true' in (body or "").replace(" ", "")

    upstream = requests.request(
        method=request.method,
        url=f"{gateway_url}{path}",
        headers=headers,
        data=body or None,
        stream=is_streaming,
        timeout=600,
    )

    if _runtime["strategy"] == "failover" and upstream.status_code in FATAL_STATUSES and len(_runtime["config_urls"]) > 1:
        index = _next_failover()
        gateway_url, gateway_key = _config_at(index)
        headers["x-api-key" if "/v1/messages" in path else "Authorization"] = (
            gateway_key if "/v1/messages" in path else f"Bearer {gateway_key}"
        )
        upstream = requests.request(
            method=request.method,
            url=f"{gateway_url}{path}",
            headers=headers,
            data=body or None,
            stream=is_streaming,
            timeout=600,
        )

    if is_streaming:
        def generate():
            for chunk in upstream.iter_content(chunk_size=None):
                yield chunk
        return Response(
            generate(),
            status=upstream.status_code,
            content_type=upstream.headers.get("Content-Type", "text/event-stream"),
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    # 如果上游返回额度耗尽，透传原始错误给客户端
    upstream_headers = {}
    if upstream.status_code in FATAL_STATUSES:
        for h in ("x-ratelimit-", "anthropic-ratelimit-", "retry-after"):
            val = upstream.headers.get(h)
            if val:
                upstream_headers[h] = val

    return Response(
        upstream.content,
        status=upstream.status_code,
        content_type=upstream.headers.get("Content-Type", "application/json"),
        headers=upstream_headers,
    )


# ---- 代理路由 ----
@app.route("/v1/chat/completions", methods=["POST"])
@client_auth
def openai_endpoint():
    try:
        return proxy("/v1/chat/completions")
    except RuntimeError as e:
        return jsonify(error=str(e)), 502


@app.route("/v1/messages", methods=["POST"])
@client_auth
def anthropic_endpoint():
    try:
        return proxy("/v1/messages")
    except RuntimeError as e:
        return jsonify(error=str(e)), 502


# ---- Admin 界面 ----
@app.route("/admin")
def admin_page():
    return render_template("admin.html")


# ---- Admin API ----
@app.route("/admin/api/config", methods=["GET"])
@admin_auth
def admin_get_config():
    return jsonify(_runtime)


@app.route("/admin/api/config", methods=["POST"])
@admin_auth
def admin_save_config():
    data = request.get_json(force=True)

    if "config_urls" in data:
        _runtime["config_urls"] = [u.strip() for u in data["config_urls"] if u.strip()] or _runtime["config_urls"]
        _rebuild_cycle()
    if "strategy" in data:
        _runtime["strategy"] = data["strategy"]
    if "default_max_tokens" in data:
        _runtime["default_max_tokens"] = int(data["default_max_tokens"])
    for key in ("admin_token", "client_token"):
        if key in data:
            _runtime[key] = data[key] if data[key] else None

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(_runtime, f, ensure_ascii=False, indent=2)

    print(f"[config] saved: strategy={_runtime['strategy']}, urls={len(_runtime['config_urls'])}")
    return jsonify(ok=True)


@app.route("/admin/api/status", methods=["GET"])
@admin_auth
def admin_get_status():
    uptime_sec = int(time.time() - start_time)
    m, s = divmod(uptime_sec, 60)
    h, m = divmod(m, 60)
    return jsonify(
        total_requests=_total_requests,
        failover_index=_failover_index if _runtime["strategy"] == "failover" else None,
        uptime=f"{h}h {m}m {s}s",
    )


# ---- 启动 ----
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Gateway Proxy")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    args = parser.parse_args()

    print(f"Gateway proxy → http://localhost:{args.port}")
    print(f"Admin UI    → http://localhost:{args.port}/admin")
    print(f"Strategy:     {_runtime['strategy']}")
    print(f"Config URLs:  {len(_runtime['config_urls'])}")
    for i, u in enumerate(_runtime["config_urls"]):
        print(f"  [{i}] {u}")
    print(f"Admin auth:   {'enabled' if _runtime['admin_token'] else 'disabled'}")
    print(f"Client auth:  {'enabled' if _runtime['client_token'] else 'disabled'}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
