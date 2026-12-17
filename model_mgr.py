"""管理 π0.5 策略模型（端口 8100）与 Whisper 语音识别模型（端口 8200）的 Docker 容器生命周期。"""
import json
import os
import socket
import subprocess
import threading
import time
import urllib.request

POLICY_PORT = 8100
POLICY_CONTAINER = "eco65_put_stack"
POLICY_LEGACY_CONTAINERS = ("eco65_put_stack", "eco65_policy")
POLICY_MODELS = [
    {
        "id": "put_stack_v1/4999",
        "label": "put_stack_v1/4999（放盘子 + 叠方块 · 5000 步）",
        "cfg": "pi05_eco65_put_stack_lora",
        "ckpt": "pi05_eco65_put_stack_lora/put_stack_v1/4999",
    },
]

WHISPER_PORT = 8200
WHISPER_CONTAINER = "eco65_whisper"
WHISPER_MODEL_PATH = os.path.expanduser(
    "~/.cache/whisper/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt"
)
WHISPER_PROMPT = (
    "Robot arm task instructions: put the blue cube on the red cube, "
    "put the red cube on the plate, stack the cubes."
)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _no_proxy_get(url, timeout=1.5):
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None, None


def _run(cmd, timeout=10):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _container_state(name):
    try:
        r = _run(["docker", "inspect", "--format", "{{.State.Status}} {{.State.ExitCode}}", name], timeout=5)
        if r.returncode != 0:
            return None, None
        parts = r.stdout.strip().split()
        if len(parts) >= 2:
            return parts[0], int(parts[1])
        if parts:
            return parts[0], None
    except Exception:
        pass
    return None, None


def _gpu_info():
    try:
        r = _run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        line = r.stdout.strip().splitlines()[0]
        used, free, total = [int(x.strip()) for x in line.split(",")[:3]]
        return {"used_mb": used, "free_mb": free, "total_mb": total}
    except Exception:
        return None


def _container_error_hint(name, gpu=None):
    try:
        r = _run(["docker", "logs", "--tail", "40", name], timeout=5)
        txt = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    except Exception:
        txt = ""
    if "RESOURCE_EXHAUSTED" in txt or "Out of memory" in txt:
        if gpu and gpu.get("free_mb") is not None:
            return f"显存不足（当前空闲 {gpu['free_mb'] / 1024:.1f} GB），请释放其他占显存程序后重试"
        return "显存不足，请释放其他占显存程序后重试"
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(k in ln for k in ("Error", "Exception", "Traceback", "Failed", "killed")):
            return ln[:140]
    return (lines[-1][:140] if lines else "容器异常退出")


def _port_busy(port):
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=0.5):
            return True
    except OSError:
        return False


def _remove_containers(names, timeout=10):
    existing = []
    for name in names:
        st, _ = _container_state(name)
        if st is not None:
            existing.append(name)
    if existing:
        _run(["docker", "rm", "-f", *existing], timeout=timeout)
    return existing


class ModelManager:
    """管理网页内 π0.5 策略模型与 Whisper 语音识别容器，状态变化时通过回调推送。"""

    def __init__(self, on_change=None):
        self._lock = threading.Lock()
        self._on_change = on_change
        self._running = True
        self._wake = threading.Event()
        self._pol_starting_since = None
        self._pol_model_id = POLICY_MODELS[0]["id"]
        self._pol_err = None
        self._wh_starting_since = None
        self._wh_err = None
        self._snapshot = None
        self._last_pushed_sig = None
        self.refresh()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _compute_snapshot(self):
        gpu = _gpu_info()

        # 策略模型状态
        pol_code, _ = _no_proxy_get(f"http://127.0.0.1:{POLICY_PORT}/healthz", timeout=1.2)
        pol_cstatus, _ = _container_state(POLICY_CONTAINER)
        if pol_code == 200:
            with self._lock:
                self._pol_starting_since = None
                self._pol_err = None
                model_id = self._pol_model_id
            pol_info = {"state": "ready", "model_id": model_id, "port": POLICY_PORT,
                        "elapsed_s": 0, "msg": f"已就绪（{model_id}）"}
        elif pol_cstatus == "running":
            with self._lock:
                if self._pol_starting_since is None:
                    self._pol_starting_since = time.time()
                elapsed = max(0, int(time.time() - self._pol_starting_since))
                model_id = self._pol_model_id
            pol_info = {"state": "starting", "model_id": model_id, "port": POLICY_PORT,
                        "elapsed_s": elapsed, "msg": f"正在加载权重（{elapsed}s，约需 30~60 秒）…"}
        else:
            with self._lock:
                had_start = self._pol_starting_since is not None
                if pol_cstatus in ("exited", "dead") and had_start:
                    self._pol_err = _container_error_hint(POLICY_CONTAINER, gpu)
                    self._pol_starting_since = None
                err = self._pol_err
                model_id = self._pol_model_id
            if err:
                pol_info = {"state": "error", "model_id": model_id, "port": POLICY_PORT,
                            "elapsed_s": 0, "msg": f"启动失败：{err}"}
            else:
                pol_info = {"state": "stopped", "model_id": model_id, "port": POLICY_PORT,
                            "elapsed_s": 0, "msg": "已停止"}

        # Whisper 语音识别状态
        wh_code, wh_body = _no_proxy_get(f"http://127.0.0.1:{WHISPER_PORT}/health", timeout=1.2)
        wh_ok = False
        if wh_code == 200 and wh_body:
            try:
                wh_ok = bool(json.loads(wh_body).get("ok"))
            except Exception:
                wh_ok = False
        wh_cstatus, _ = _container_state(WHISPER_CONTAINER)
        if wh_ok:
            with self._lock:
                self._wh_starting_since = None
                self._wh_err = None
            wh_info = {"state": "ready", "port": WHISPER_PORT, "elapsed_s": 0, "msg": "已就绪"}
        elif wh_cstatus == "running":
            with self._lock:
                if self._wh_starting_since is None:
                    self._wh_starting_since = time.time()
                elapsed = max(0, int(time.time() - self._wh_starting_since))
            wh_info = {"state": "starting", "port": WHISPER_PORT,
                       "elapsed_s": elapsed, "msg": f"正在加载（{elapsed}s）…"}
        else:
            with self._lock:
                had_start = self._wh_starting_since is not None
                if wh_cstatus in ("exited", "dead") and had_start:
                    self._wh_err = _container_error_hint(WHISPER_CONTAINER, gpu)
                    self._wh_starting_since = None
                err = self._wh_err
            if err:
                wh_info = {"state": "error", "port": WHISPER_PORT,
                           "elapsed_s": 0, "msg": f"启动失败：{err}"}
            else:
                wh_info = {"state": "stopped", "port": WHISPER_PORT,
                           "elapsed_s": 0, "msg": "已停止"}

        return {
            "type": "model_status",
            "models": [{"id": m["id"], "label": m["label"]} for m in POLICY_MODELS],
            "policy": pol_info,
            "whisper": wh_info,
            "gpu": gpu,
        }

    def _signature(self, snap):
        # 启动中每秒数变化都会推送；空闲/就绪时仅当状态变化或显存变化 > 200 MB 才推送
        gpu = snap.get("gpu")
        gpu_bucket = int(gpu["free_mb"] // 200) if gpu else None
        pol = dict(snap["policy"])
        wh = dict(snap["whisper"])
        if pol["state"] != "starting":
            pol["elapsed_s"] = 0
        if wh["state"] != "starting":
            wh["elapsed_s"] = 0
        return json.dumps({"pol": pol, "wh": wh, "gpu": gpu_bucket}, sort_keys=True, ensure_ascii=False)

    def refresh(self, push=False):
        snap = self._compute_snapshot()
        with self._lock:
            self._snapshot = snap
            sig = self._signature(snap)
            changed = sig != self._last_pushed_sig
            if changed:
                self._last_pushed_sig = sig
        if push and changed and self._on_change is not None:
            try:
                self._on_change(snap)
            except Exception:
                pass
        return snap

    def status(self):
        with self._lock:
            snap = self._snapshot
        return snap if snap is not None else self.refresh(push=False)

    def _poll_loop(self):
        while self._running:
            self._wake.wait(2.0)
            self._wake.clear()
            if not self._running:
                break
            try:
                self.refresh(push=True)
            except Exception:
                pass

    def start_policy(self, model_id=None):
        model = next((m for m in POLICY_MODELS if m["id"] == model_id), None) if model_id else POLICY_MODELS[0]
        if model is None:
            return False, f"未知策略模型：{model_id}"
        home = os.path.expanduser("~")
        ckpt_params = os.path.join(home, "libw", "ckpt", model["ckpt"], "params")
        if not os.path.exists(ckpt_params):
            msg = f"找不到模型权重目录：{ckpt_params}"
            with self._lock:
                self._pol_err = msg
            self.refresh(push=True)
            return False, msg

        try:
            _remove_containers(POLICY_LEGACY_CONTAINERS, timeout=12)
        except Exception as e:
            msg = f"清理旧模型容器失败：{e}"
            with self._lock:
                self._pol_err = msg
            self.refresh(push=True)
            return False, msg

        if _port_busy(POLICY_PORT):
            msg = f"端口 {POLICY_PORT} 被其他程序占用，请先关闭占用该端口的程序"
            with self._lock:
                self._pol_err = msg
            self.refresh(push=True)
            return False, msg

        cmd = [
            "docker", "run", "-d", "--name", POLICY_CONTAINER,
            "--gpus", "all", "--network", "host", "--init",
            "-v", f"{home}/openpi:/app",
            "-v", f"{home}/.cache/openpi:/openpi_assets",
            "-v", f"{home}/libw/ckpt:/ckpt:ro",
            "-v", f"{home}/.cache/openpi:{home}/.cache/openpi:ro",
            "-v", f"{home}/libw/eco65:/eco65:ro",
            "-e", "OPENPI_DATA_HOME=/openpi_assets",
            "-e", "IS_DOCKER=true",
            "-e", "XLA_PYTHON_CLIENT_PREALLOCATE=false",
            "-e", "PYTHONPATH=/app/src:/app/packages/openpi-client/src",
            "-e", "PYTHONUNBUFFERED=1",
            "-e", "HTTP_PROXY=", "-e", "HTTPS_PROXY=",
            "-e", "http_proxy=", "-e", "https_proxy=",
            "-e", "ALL_PROXY=", "-e", "all_proxy=",
            "-e", "NO_PROXY=localhost,127.0.0.1",
            "-e", "no_proxy=localhost,127.0.0.1",
            "openpi_server", "bash", "-c",
            f"cd /app && /.venv/bin/python scripts/serve_policy.py --port {POLICY_PORT} "
            f"policy:checkpoint --policy.config={model['cfg']} --policy.dir=/ckpt/{model['ckpt']}",
        ]
        try:
            r = _run(cmd, timeout=20)
            if r.returncode != 0:
                err = (r.stderr or r.stdout or "docker run 失败").strip()[:160]
                with self._lock:
                    self._pol_err = err
                    self._pol_starting_since = None
                self.refresh(push=True)
                return False, f"启动失败：{err}"
        except Exception as e:
            with self._lock:
                self._pol_err = str(e)[:160]
                self._pol_starting_since = None
            self.refresh(push=True)
            return False, f"启动失败：{e}"

        with self._lock:
            self._pol_model_id = model["id"]
            self._pol_starting_since = time.time()
            self._pol_err = None
        self.refresh(push=True)
        self._wake.set()
        return True, f"正在启动 {model['id']}，预计 30~60 秒就绪…"

    def stop_policy(self):
        with self._lock:
            self._pol_starting_since = None
            self._pol_err = None
        try:
            _remove_containers(POLICY_LEGACY_CONTAINERS, timeout=12)
        except Exception as e:
            return False, f"关闭策略模型失败：{e}"
        self.refresh(push=True)
        self._wake.set()
        return True, "策略模型已关闭，显存已释放"

    def start_whisper(self):
        if not os.path.isfile(WHISPER_MODEL_PATH):
            msg = f"找不到 Whisper 模型文件：{WHISPER_MODEL_PATH}"
            with self._lock:
                self._wh_err = msg
            self.refresh(push=True)
            return False, msg

        try:
            _remove_containers((WHISPER_CONTAINER,), timeout=10)
        except Exception as e:
            msg = f"清理旧语音容器失败：{e}"
            with self._lock:
                self._wh_err = msg
            self.refresh(push=True)
            return False, msg

        if _port_busy(WHISPER_PORT):
            msg = f"端口 {WHISPER_PORT} 被其他程序占用"
            with self._lock:
                self._wh_err = msg
            self.refresh(push=True)
            return False, msg

        home = os.path.expanduser("~")
        cmd = [
            "docker", "run", "-d", "--name", WHISPER_CONTAINER,
            "--gpus", "all", "--network", "host", "--init",
            "-v", f"{home}/libw/voice:/voice:ro",
            "-v", f"{home}/.cache/whisper:/models",
            "-e", "TIKTOKEN_CACHE_DIR=/models/tiktoken",
            "-e", "PYTHONUNBUFFERED=1",
            "-e", "HTTP_PROXY=", "-e", "HTTPS_PROXY=",
            "-e", "http_proxy=", "-e", "https_proxy=",
            "whisper_server", "/.venv/bin/python", "/voice/whisper_server.py",
            "--model", "small", "--models-dir", "/models",
            "--port", str(WHISPER_PORT), "--prompt", WHISPER_PROMPT,
        ]
        try:
            r = _run(cmd, timeout=20)
            if r.returncode != 0:
                err = (r.stderr or r.stdout or "docker run 失败").strip()[:160]
                with self._lock:
                    self._wh_err = err
                    self._wh_starting_since = None
                self.refresh(push=True)
                return False, f"启动语音失败：{err}"
        except Exception as e:
            with self._lock:
                self._wh_err = str(e)[:160]
                self._wh_starting_since = None
            self.refresh(push=True)
            return False, f"启动语音失败：{e}"

        with self._lock:
            self._wh_starting_since = time.time()
            self._wh_err = None
        self.refresh(push=True)
        self._wake.set()
        return True, "正在启动 Whisper 语音识别（约 6~10 秒）…"

    def stop_whisper(self):
        with self._lock:
            self._wh_starting_since = None
            self._wh_err = None
        try:
            _remove_containers((WHISPER_CONTAINER,), timeout=10)
        except Exception as e:
            return False, f"关闭语音识别失败：{e}"
        self.refresh(push=True)
        self._wake.set()
        return True, "语音识别已关闭，显存已释放"

    def shutdown(self):
        self._running = False
        self._wake.set()
        try:
            targets = (*POLICY_LEGACY_CONTAINERS, WHISPER_CONTAINER)
            r = _run(["docker", "ps", "--format", "{{.Names}}"], timeout=4)
            running = [n for n in r.stdout.splitlines() if n.strip() in targets] if r.returncode == 0 else list(targets)
            if running:
                _run(["docker", "rm", "-f", *running], timeout=12)
                print(f"[模型] 已关闭模型容器并释放显存：{', '.join(running)}", flush=True)
        except Exception as e:
            print(f"[模型] 关闭模型容器出错：{e}", flush=True)
