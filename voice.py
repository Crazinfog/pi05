"""按住说话：在 .65 服务端用 USB 麦克风（EMEET OfficeCore M1A）录音，发给 whisper 容器识别中文并翻译成英文。
不依赖浏览器录音；网页只是发 voice_start / voice_stop。"""
import json
import os
import signal
import subprocess
import tempfile
import time
import urllib.request

WHISPER_URL = os.environ.get("WHISPER_URL", "http://127.0.0.1:8200/transcribe")
MIC = "plughw:CARD=M1A,DEV=0"      # 按名字找，拔插后卡号变了也不受影响
MAX_S = 20                          # 一直按着不放最多录这么久


class Voice:
    def __init__(self):
        self.proc, self.path, self.t0 = None, None, 0.0

    @staticmethod
    def unmute():
        # 这个麦克风插上默认可能是静音的，每次录之前都设一遍
        for s in ("Mic", "Capture", "Mic Capture"):
            subprocess.run(["amixer", "-q", "-c", "M1A", "sset", s, "90%", "cap", "unmute"],
                           capture_output=True, timeout=5)

    def start(self):
        self.discard()
        self.unmute()
        fd, self.path = tempfile.mkstemp(suffix=".wav", prefix="voice_")
        os.close(fd)
        try:
            self.proc = subprocess.Popen(
                ["arecord", "-q", "-D", MIC, "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "wav",
                 "-d", str(MAX_S), self.path],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except FileNotFoundError:
            os.remove(self.path)
            self.path = None
            return False, "没装 arecord（alsa-utils）"
        time.sleep(0.2)
        if self.proc.poll() is not None:              # 设备名不对 / 被占用：arecord 会立刻退出
            err = self.proc.stderr.read().decode(errors="replace").strip()
            self.discard()
            return False, "麦克风打不开：" + (err.splitlines()[-1] if err else "未知原因")
        self.t0 = time.time()
        return True, ""

    def discard(self):
        if self.proc is not None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            if self.path and os.path.exists(self.path):
                os.remove(self.path)
        self.proc = self.path = None

    def stop(self):
        """松开：停录并返回 WAV 字节。太短 / 出错返回 (None, 原因)"""
        proc, path, t0 = self.proc, self.path, self.t0
        self.proc = self.path = None
        if proc is None:
            return None, "没有在录"
        dur = time.time() - t0
        proc.send_signal(signal.SIGINT)        # 和 Ctrl+C 一样：arecord 把 WAV 头补完整再退出
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            if os.path.exists(path):
                os.remove(path)
            return None, "录音没正常结束"
        try:
            with open(path, "rb") as f:
                data = f.read()
        finally:
            os.remove(path)
        if dur < 0.4:
            return None, "太短了，按住说完再松开"
        return data, None

    @staticmethod
    def transcribe(data, timeout=90):
        # 不走环境里的 http_proxy：识别服务就在本机
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(WHISPER_URL, data=data, headers={"Content-Type": "audio/wav"}, method="POST")
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
