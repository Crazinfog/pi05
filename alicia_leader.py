#!/usr/bin/env python3
"""Pure-stdlib serial reader and torque controller for Synria Alicia-DL Leader Arm."""

from __future__ import annotations

import glob
import os
import select
import termios
import threading
import time
import zlib
from typing import Dict, List, Optional, Set, Tuple

CMD_VERSION = bytes([0xAA, 0x01, 0x00, 0x01, 0xFE, 0x23, 0xFF])
CMD_JOINT_GRIPPER = bytes([0xAA, 0x06, 0x00, 0x01, 0xFE, 0x9A, 0xFF])
CMD_TEMPERATURE = bytes([0xAA, 0x06, 0x01, 0x01, 0xFE, 0xAD, 0xFF])
CMD_TORQUE_ON = bytes([0xAA, 0x05, 0x00, 0x01, 0x01, 0xF9, 0xFF])
CMD_TORQUE_OFF = bytes([0xAA, 0x05, 0x00, 0x01, 0x00, 0x6F, 0xFF])

STATUS_MAP = {
    0x00: "idle",
    0x01: "locked",
    0x10: "sync",
    0x11: "sync_locked",
    0xE1: "overheat",
    0xE2: "overheat_protect",
}


def _sysfs_vid(dev_name: str) -> str:
    """Return lowercased USB idVendor for a Linux tty device, or '' if unavailable."""
    for rel in ("device/../idVendor", "device/../../idVendor"):
        p = os.path.join("/sys/class/tty", dev_name, rel)
        try:
            with open(p, "r", encoding="ascii") as f:
                vid = f.read().strip().lower()
            if vid:
                return vid
        except OSError:
            pass
    return ""


def list_candidate_ports(preferred: str = "auto") -> List[str]:
    """Enumerate candidate Alicia-DL serial ports across any USB socket/hub."""
    if preferred and preferred != "auto":
        return [preferred] if os.path.exists(preferred) else []

    seen_real: Set[str] = set()
    result: List[str] = []

    def add(path: str) -> None:
        if not path or not os.path.exists(path):
            return
        real = os.path.realpath(path)
        if real in seen_real:
            return
        seen_real.add(real)
        result.append(path)

    # 1. udev symlink (works on any port when udev rule matches VID=1a86 PID=55d3)
    add("/dev/alicia_leader")

    # 2. Any ttyACM*/ttyUSB* whose sysfs USB vendor is 1a86 (QinHeng CH34x/CH343)
    all_ttys = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    for path in all_ttys:
        if _sysfs_vid(os.path.basename(path)) == "1a86":
            add(path)

    # 3. Persistent by-id links matching QinHeng / Synria / Alicia
    by_id_keys = ("1a86", "qinheng", "synria", "alicia", "usb_single_serial")
    for path in sorted(glob.glob("/dev/serial/by-id/*")):
        low = os.path.basename(path).lower()
        if any(k in low for k in by_id_keys):
            add(path)

    # 4. Fallback: any remaining ttyACM*/ttyUSB* nodes
    for path in all_ttys:
        add(path)

    return result


def find_leader_port(preferred: str = "auto") -> Optional[str]:
    """Locate primary Alicia-DL USB serial device node."""
    ports = list_candidate_ports(preferred)
    return ports[0] if ports else None


def _open_serial_raw(path: str) -> int:
    """Open serial port and configure 1,000,000 baud 8N1 raw mode."""
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        attrs[4] = termios.B1000000
        attrs[5] = termios.B1000000
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        termios.tcflush(fd, termios.TCIOFLUSH)
        return fd
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _query_fd(fd: int, cmd_bytes: bytes, wait_s: float = 0.03) -> List[Tuple[int, int, bytes]]:
    """Send command frame and read CRC32-verified response frames, raising on EOF/HUP."""
    termios.tcflush(fd, termios.TCIFLUSH)
    os.write(fd, cmd_bytes)
    deadline = time.monotonic() + wait_s
    buf = bytearray()
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        rlist, _, xlist = select.select([fd], [], [fd], rem)
        if xlist:
            raise OSError("USB 串口异常挂断 (HUP)")
        if not rlist:
            break
        try:
            chunk = os.read(fd, 512)
        except (BlockingIOError, InterruptedError):
            continue
        if not chunk:
            raise OSError("USB 串口已断开 (EOF)")
        buf.extend(chunk)
        frames = parse_frames(bytes(buf))
        if frames:
            return frames
    return parse_frames(bytes(buf))


def _probe_fd(fd: int) -> bool:
    """Check whether an open serial fd responds with valid Alicia-DL frames."""
    try:
        frames = _query_fd(fd, CMD_JOINT_GRIPPER, wait_s=0.09)
        return any((cmd == 0x06 and func == 0x00) or cmd == 0x01 for cmd, func, _ in frames)
    except (OSError, termios.error):
        return False


def parse_frames(buf: bytes) -> List[Tuple[int, int, bytes]]:
    """Parse and CRC32-verify Alicia-D protocol frames."""
    frames: List[Tuple[int, int, bytes]] = []
    n = len(buf)
    i = 0
    while i < n:
        if buf[i] == 0xAA and i + 5 < n:
            dlen = buf[i + 3]
            end = i + 4 + dlen + 2
            if end <= n and buf[end - 1] == 0xFF:
                chk = zlib.crc32(buf[i + 1 : end - 2]) & 0xFF
                if chk == buf[end - 2]:
                    frames.append((buf[i + 1], buf[i + 2], buf[i + 4 : i + 4 + dlen]))
                    i = end
                    continue
        i += 1
    return frames


class AliciaLeaderReader:
    """Thread-safe hot-plug serial reader for Alicia-DL (1,000,000 baud)."""

    def __init__(self, port: str = "auto", poll_hz: float = 100.0) -> None:
        self.preferred_port = port
        self.poll_hz = float(poll_hz)

        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._fd: Optional[int] = None
        self._port_used: str = ""
        self._real_port: str = ""
        self._opened_ts: float = 0.0
        self._stop = threading.Event()

        self._connected = False
        self._last_rx_ts = 0.0
        self._last_temp_ts = 0.0
        self._sn = ""
        self._hw_ver = ""
        self._fw_ver = ""
        self._raw_deg: Optional[List[float]] = None
        self._unwrapped_deg: Optional[List[float]] = None
        self._gripper_val: float = 1000.0
        self._run_status: int = 0
        self._run_status_text: str = "unknown"
        self._sync_pressed: bool = False
        self._locked: bool = False
        self._temps: List[int] = []
        self._fps: float = 0.0
        self._last_err: str = ""

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_port(self, port: str) -> None:
        with self._io_lock:
            if port != self.preferred_port:
                self.preferred_port = port
                self._close_fd_locked()

    def _close_fd_locked(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        self._real_port = ""
        self._opened_ts = 0.0
        with self._state_lock:
            self._unwrapped_deg = None

    def _open_fd_locked(self) -> bool:
        candidates = list_candidate_ports(self.preferred_port)
        if not candidates:
            self._set_disconnected("未检测到示教臂串口（检查 USB-Type-C 连接）")
            return False

        openable_hint: Optional[str] = None
        last_open_err: Optional[str] = None
        for path in candidates:
            fd: Optional[int] = None
            try:
                fd = _open_serial_raw(path)
                if openable_hint is None and (
                    "alicia_leader" in path
                    or _sysfs_vid(os.path.basename(os.path.realpath(path))) == "1a86"
                ):
                    openable_hint = path
                if _probe_fd(fd):
                    self._fd = fd
                    self._port_used = path
                    self._real_port = os.path.realpath(path)
                    self._opened_ts = time.monotonic()
                    self._last_temp_ts = 0.0
                    return True
                os.close(fd)
                fd = None
            except (OSError, termios.error) as exc:
                last_open_err = f"{path}: {exc}"
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        if openable_hint is not None:
            self._port_used = openable_hint
            self._set_disconnected(
                f"已检测到串口 {openable_hint}，等待示教臂上电响应（请确认底座电源开关已打开）"
            )
        elif last_open_err is not None:
            self._set_disconnected(f"打开串口失败: {last_open_err}")
        else:
            self._set_disconnected("未发现响应 Alicia 协议的串口（请检查 USB 线和电源开关）")
        return False

    def _set_disconnected(self, err: str = "") -> None:
        with self._state_lock:
            self._connected = False
            self._sync_pressed = False
            self._last_err = err

    def _query_locked(self, cmd_bytes: bytes, wait_s: float = 0.03) -> List[Tuple[int, int, bytes]]:
        if self._fd is None:
            return []
        return _query_fd(self._fd, cmd_bytes, wait_s=wait_s)

    def _query_version_locked(self) -> None:
        for _ in range(3):
            for cmd, _func, data in self._query_locked(CMD_VERSION, wait_s=0.12):
                if cmd == 0x01 and len(data) >= 24:
                    sn = data[:16].decode("ascii", errors="replace").strip("\x00")
                    hw = int.from_bytes(data[16:20], "little") / 100.0
                    fw = int.from_bytes(data[20:24], "little") / 100.0
                    with self._state_lock:
                        self._sn = sn
                        self._hw_ver = f"v{hw:.2f}"
                        self._fw_ver = f"v{fw:.2f}"
                    return

    def set_torque(self, on: bool) -> bool:
        """Enable (lock posture) or disable (free drag) leader servo torque."""
        pkt = CMD_TORQUE_ON if on else CMD_TORQUE_OFF
        with self._io_lock:
            if self._fd is None:
                return False
            try:
                os.write(self._fd, pkt)
                return True
            except (OSError, termios.error) as exc:
                self._close_fd_locked()
                self._set_disconnected(f"串口写入失败: {exc}")
                return False

    def _process_joint_frame(self, data: bytes, now: float) -> None:
        if len(data) < 15:
            return
        raws = [data[2 * k] | (data[2 * k + 1] << 8) for k in range(6)]
        raw_deg = [((v & 0x0FFF) / 4096.0 * 2.0 - 1.0) * 180.0 for v in raws]
        grip = float(min(1000, max(0, data[12] | (data[13] << 8))))
        st = data[14]
        st_text = STATUS_MAP.get(st, f"0x{st:02X}")

        with self._state_lock:
            if self._unwrapped_deg is None:
                unwrapped = list(raw_deg)
            else:
                unwrapped = []
                for prev, cur in zip(self._unwrapped_deg, raw_deg):
                    delta = cur - ((prev + 180.0) % 360.0 - 180.0)
                    if delta > 180.0:
                        delta -= 360.0
                    elif delta < -180.0:
                        delta += 360.0
                    unwrapped.append(prev + delta)

            dt = now - self._last_rx_ts if self._last_rx_ts > 0 else 0.0
            if dt > 0.0005:
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps <= 0 else (0.85 * self._fps + 0.15 * inst_fps)

            self._raw_deg = raw_deg
            self._unwrapped_deg = unwrapped
            self._gripper_val = grip
            self._run_status = st
            self._run_status_text = st_text
            self._sync_pressed = bool(st & 0x10)
            self._locked = bool(st & 0x01)
            self._last_rx_ts = now
            self._connected = True
            self._last_err = ""

    def _loop(self) -> None:
        interval = 1.0 / max(10.0, self.poll_hz)
        while not self._stop.is_set():
            t0 = time.monotonic()
            reopen_wait = False
            try:
                with self._io_lock:
                    if self._fd is None:
                        if self._open_fd_locked():
                            self._query_version_locked()
                        else:
                            reopen_wait = True
                    if self._fd is not None:
                        if self._real_port and not os.path.exists(self._real_port):
                            raise OSError(f"USB 串口 {self._real_port} 已拔出")
                        frames = self._query_locked(CMD_JOINT_GRIPPER, wait_s=0.025)
                        now = time.monotonic()
                        got_joint = False
                        for cmd, func, data in frames:
                            if cmd == 0x06 and func == 0x00:
                                self._process_joint_frame(data, now)
                                got_joint = True
                        ref_ts = max(self._last_rx_ts, self._opened_ts)
                        if not got_joint and ref_ts > 0 and (now - ref_ts) > 1.2:
                            self._close_fd_locked()
                            self._set_disconnected("示教臂未响应（正在自动重新扫描 USB 串口）")
                            reopen_wait = True
                        elif (now - self._last_temp_ts) >= 1.0:
                            self._last_temp_ts = now
                            t_frames = self._query_locked(CMD_TEMPERATURE, wait_s=0.025)
                            for cmd, func, data in t_frames:
                                if cmd == 0x06 and func == 0x01 and len(data) >= 6:
                                    with self._state_lock:
                                        self._temps = list(data[:6])
            except (OSError, termios.error) as exc:
                with self._io_lock:
                    self._close_fd_locked()
                self._set_disconnected(f"串口断开（正自动重连）: {exc}")
                reopen_wait = True
            except Exception as exc:
                with self._io_lock:
                    self._close_fd_locked()
                self._set_disconnected(f"串口读取异常（正自动重连）: {exc}")
                reopen_wait = True

            if reopen_wait:
                self._stop.wait(1.0)
                continue

            elapsed = time.monotonic() - t0
            if elapsed < interval:
                self._stop.wait(interval - elapsed)

    def snapshot(self) -> Dict[str, object]:
        with self._state_lock:
            now = time.monotonic()
            fresh = self._connected and self._last_rx_ts > 0 and (now - self._last_rx_ts) < 0.5
            return {
                "connected": fresh,
                "port": self._port_used,
                "sn": self._sn,
                "hw_ver": self._hw_ver,
                "fw_ver": self._fw_ver,
                "q_deg": list(self._unwrapped_deg) if self._unwrapped_deg is not None else None,
                "raw_q_deg": list(self._raw_deg) if self._raw_deg is not None else None,
                "gripper_val": self._gripper_val,
                "run_status": self._run_status,
                "run_status_text": self._run_status_text,
                "sync_pressed": self._sync_pressed if fresh else False,
                "locked": self._locked if fresh else False,
                "temps": list(self._temps),
                "fps": round(self._fps, 1) if fresh else 0.0,
                "last_rx_ts": self._last_rx_ts,
                "error": self._last_err,
            }

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._io_lock:
            self._close_fd_locked()


if __name__ == "__main__":
    reader = AliciaLeaderReader()
    try:
        while True:
            print(reader.snapshot(), flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        reader.close()
