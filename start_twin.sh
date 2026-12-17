#!/bin/bash
# 启动三维示教：启动前强制接管两台 Orbbec 相机（停掉占用相机的 ROS 2 / Docker / 散落进程），
# 启动后台服务并打开浏览器；关闭浏览器窗口、关闭终端（SIGHUP）或按 Ctrl+C（SIGINT/SIGTERM）
# 都会干净停止服务并释放相机，退出时不会自动拉起刚才停掉的其他服务。
# 用法：
#   ~/teleop/start_twin.sh             连控制器，控制器仿真模式（真机不动；网页左上角能切到真实模式）
#   ~/teleop/start_twin.sh --offline   不连控制器，离线模拟（没开机械臂时调网页用）
cd "$(dirname "$0")"
PY=${TELEOP_PY:-$HOME/miniforge3/envs/teleop/bin/python}

ARGS=("$@")
WEB_PORT=8000
i=0
while [ $i -lt ${#ARGS[@]} ]; do
  a="${ARGS[$i]}"
  if [ "$a" = "--web-port" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    WEB_PORT="${ARGS[$((i + 1))]}"
    i=$((i + 2))
    continue
  elif [[ "$a" == --web-port=* ]]; then
    WEB_PORT="${a#--web-port=}"
  fi
  i=$((i + 1))
done
URL="http://localhost:${WEB_PORT}"

# 优先用 Chrome（2026-11-11 用户：换 Chrome），单独的配置目录，不影响平时用的浏览器；没有 Chrome 才用 Firefox
if command -v google-chrome >/dev/null 2>&1; then
  BROWSER=chrome
  PROFILE=$HOME/.eco65_twin_chrome
else
  BROWSER=firefox
  PROFILE=$HOME/.eco65_twin_firefox
fi

has_arg() {
  local needle="$1"
  local item
  for item in "${ARGS[@]}"; do
    [ "$item" = "$needle" ] && return 0
  done
  return 1
}

up() {
  "$PY" -c "import urllib.request; urllib.request.urlopen('$URL', timeout=1)" >/dev/null 2>&1
}

browser_alive() {
  if [ "$BROWSER" = "chrome" ]; then
    ps -eo pid=,args= | awk -v prof="$PROFILE" '
      index($0, prof) && $0 !~ /--type=/ && $0 !~ /crashpad/ && $0 !~ /awk/ { found=1; exit }
      END { exit !found }
    '
  else
    pgrep -f -- "$PROFILE" >/dev/null 2>&1
  fi
}

ensure_profile() {
  mkdir -p "$PROFILE"
  cat > "$PROFILE/user.js" <<'EOF'
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.aboutwelcome.enabled", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("datareporting.policy.dataSubmissionPolicyBypassNotification", true);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
user_pref("browser.sessionstore.resume_from_crash", false);
user_pref("webgl.force-enabled", true);
EOF
  [ -f "$PROFILE/xulstore.json" ] || echo '{"chrome://browser/content/browser.xhtml":{"main-window":{"sizemode":"maximized"}}}' \
    > "$PROFILE/xulstore.json"
}

launch_browser() {
  ensure_profile
  if browser_alive; then
    echo "网页窗口已打开，将自动重连服务"
    return 0
  fi
  if [ "$BROWSER" = "chrome" ]; then
    google-chrome --user-data-dir="$PROFILE" --new-window --start-maximized --no-first-run --no-default-browser-check --disable-background-mode "$URL" >/dev/null 2>&1 &
  else
    MOZ_NO_REMOTE=1 firefox --no-remote --profile "$PROFILE" --new-window "$URL" >/dev/null 2>&1 &
  fi
  "$PY" winctl.py start >/dev/null 2>&1 &
}

claim_cameras() {
  local stopped_any=0
  local svc
  for svc in eco65-dsh-ros2.service eco65-viser-twin.service eco65-ros2-stack.service; do
    if systemctl is-active --quiet "$svc" 2>/dev/null; then
      echo "[相机] 检测到 $svc 正在运行，正在停止以释放相机……"
      if sudo -n systemctl stop "$svc"; then
        stopped_any=1
      else
        echo "[相机] 警告：停止 $svc 失败，继续尝试清理 USB 占用"
      fi
    fi
  done

  if command -v docker >/dev/null 2>&1; then
    if [ -n "$(docker ps -q --filter 'name=^/eco65-ros2-stack$' 2>/dev/null)" ]; then
      echo "[相机] 正在停止容器 eco65-ros2-stack……"
      docker stop -t 10 eco65-ros2-stack >/dev/null 2>&1 || true
      stopped_any=1
    fi
  fi

  sudo -n python3 - "$$" "$PPID" <<'PY'
import glob, os, re, signal, subprocess, sys, time

excluded = {os.getpid()}
for arg in sys.argv[1:]:
    try:
        excluded.add(int(arg))
    except ValueError:
        pass

def find_orbbec_nodes():
    nodes = set()
    for dev in glob.glob("/sys/bus/usb/devices/*"):
        vid_f = os.path.join(dev, "idVendor")
        if os.path.isfile(vid_f):
            try:
                if open(vid_f).read().strip().lower() == "2bc5":
                    bus = int(open(os.path.join(dev, "busnum")).read().strip())
                    dnum = int(open(os.path.join(dev, "devnum")).read().strip())
                    nodes.add(f"/dev/bus/usb/{bus:03d}/{dnum:03d}")
            except Exception:
                pass
    for vdir in glob.glob("/sys/class/video4linux/video*"):
        vname = os.path.basename(vdir)
        dev_link = os.path.join(vdir, "device")
        if not os.path.exists(dev_link):
            continue
        cur = os.path.realpath(dev_link)
        for _ in range(6):
            vid_f = os.path.join(cur, "idVendor")
            if os.path.isfile(vid_f):
                try:
                    if open(vid_f).read().strip().lower() == "2bc5":
                        nodes.add(f"/dev/{vname}")
                except Exception:
                    pass
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    return nodes

def find_holders(nodes):
    holders = {}
    if not nodes:
        return holders
    for pdir in glob.glob("/proc/[0-9]*"):
        try:
            pid = int(os.path.basename(pdir))
        except ValueError:
            continue
        if pid in excluded:
            continue
        hits = set()
        for fdp in glob.glob(f"{pdir}/fd/*"):
            try:
                target = os.readlink(fdp)
            except OSError:
                continue
            if target in nodes:
                hits.add(target)
        if hits:
            holders[pid] = sorted(hits)
    return holders

def container_id_of(pid):
    try:
        cg = open(f"/proc/{pid}/cgroup", "r", encoding="utf-8", errors="ignore").read()
    except OSError:
        return None
    m = re.search(r"docker[-/]([0-9a-f]{64})", cg)
    return m.group(1) if m else None

def cmd_of(pid):
    try:
        raw = open(f"/proc/{pid}/cmdline", "rb").read()
        return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()[:100]
    except OSError:
        return "?"

nodes = find_orbbec_nodes()
holders = find_holders(nodes)
if not holders:
    sys.exit(0)

stopped_cids = set()
for pid, devs in sorted(holders.items()):
    cid = container_id_of(pid)
    if cid:
        if cid not in stopped_cids:
            print(f"[相机] 停止占用相机 {devs} 的容器 {cid[:12]}（PID {pid}）", flush=True)
            subprocess.run(["docker", "stop", "-t", "5", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            stopped_cids.add(cid)
    else:
        print(f"[相机] 正在结束占用相机 {devs} 的进程 PID {pid}: {cmd_of(pid)}", flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

deadline = time.time() + 3.0
while time.time() < deadline:
    holders = find_holders(find_orbbec_nodes())
    if not holders:
        sys.exit(10)
    time.sleep(0.2)

for pid, devs in sorted(holders.items()):
    print(f"[相机] 强制结束未退出的占用进程 PID {pid} ({devs}): {cmd_of(pid)}", flush=True)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

deadline = time.time() + 2.0
while time.time() < deadline:
    holders = find_holders(find_orbbec_nodes())
    if not holders:
        sys.exit(10)
    time.sleep(0.2)

print(f"[相机] 警告：仍有进程占用相机：{holders}", file=sys.stderr, flush=True)
sys.exit(1)
PY
  local py_rc=$?
  if [ "$py_rc" -eq 10 ]; then
    stopped_any=1
  elif [ "$py_rc" -ne 0 ]; then
    echo "[相机] 警告：部分 USB 相机占用未能完全释放，仍尝试启动"
  fi

  if [ "$stopped_any" -eq 1 ]; then
    echo "[相机] 等待 USB 相机释放就绪……"
    sleep 1.5
  fi
}

STARTED_SERVER=0
SERVER_PID=""
CLEANED=0

stop_server() {
  [ -z "$SERVER_PID" ] && return 0
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    local i
    for i in $(seq 1 150); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[退出] 后台服务未在 15 秒内退出，强制结束……"
      kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
  fi
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}

cleanup() {
  local rc=$?
  [ "$CLEANED" -eq 1 ] && return 0
  CLEANED=1
  trap - INT TERM HUP EXIT
  if [ "$STARTED_SERVER" -eq 1 ]; then
    stop_server
    if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
      pkill -TERM -f -- "$PROFILE" 2>/dev/null || true
    fi
    echo "[退出] 服务已关闭，相机与机械臂连接已释放"
  fi
  exit "$rc"
}

if up; then
  echo "服务已经在跑了，只打开网页"
  if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
    launch_browser
  fi
  exit 0
fi

if ! has_arg "--no-camera"; then
  claim_cameras
fi

if ! has_arg "--offline" && ! ping -c1 -W1 192.168.1.18 >/dev/null 2>&1; then
  echo "连不上机械臂（192.168.1.18）：检查机械臂电源和网线。这次先用离线模拟启动"
  ARGS+=("--offline")
fi

trap 'cleanup' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

"$PY" -u twin_server.py "${ARGS[@]}" <&0 &
SERVER_PID=$!
STARTED_SERVER=1

if has_arg "--real"; then
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    up && break
    sleep 0.5
  done
else
  for _ in $(seq 1 60); do
    kill -0 "$SERVER_PID" 2>/dev/null || break
    up && break
    sleep 0.5
  done
fi

if ! kill -0 "$SERVER_PID" 2>/dev/null; then
  wait "$SERVER_PID"
  exit $?
fi

if ! up; then
  echo "[启动] 后台服务启动超时（30 秒内未监听端口 ${WEB_PORT}），正在退出……"
  exit 1
fi

if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
  echo "[启动] 未检测到图形界面，仅运行后台服务；按 Ctrl+C 退出并释放相机"
  wait "$SERVER_PID"
  exit $?
fi

launch_browser

browser_seen=0
for _ in $(seq 1 50); do
  kill -0 "$SERVER_PID" 2>/dev/null || break
  if browser_alive; then
    browser_seen=1
    break
  fi
  sleep 0.2
done

if [ "$browser_seen" -eq 0 ]; then
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[启动] 未检测到浏览器窗口，后台服务继续运行；按 Ctrl+C 退出并释放相机"
    wait "$SERVER_PID"
    exit $?
  fi
  wait "$SERVER_PID"
  exit $?
fi

while kill -0 "$SERVER_PID" 2>/dev/null; do
  if ! browser_alive; then
    echo "[退出] 网页窗口已关闭，正在停止服务并释放相机……"
    exit 0
  fi
  sleep 0.5
done

wait "$SERVER_PID"
exit $?
