#!/usr/bin/env python3
"""Alicia-DL (UR) -> RealMan ECO65 teleoperation controller & dual-arm alignment monitor."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from alicia_leader import AliciaLeaderReader

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alicia_config.json")

DEFAULT_CONFIG: Dict[str, Any] = {
    "port": "auto",
    "mode": "absolute",  # "absolute" | "relative"
    "joint_dir": [1, 1, 1, 1, -1, -1],
    "joint_offset_deg": [0.0, -8.3, -126.7, 0.0, 180.0, 0.0],
    "base_yaw_deg": 180.0,
    "calibrated": True,
    "align_threshold_deg": 15.0,
    "max_speed_deg_s": 90.0,
    "max_acc_deg_s2": 180.0,
    "ema_alpha": 0.65,
    "high_follow": False,
    "high_follow_radio": 500,
    "sync_gripper": True,
    "gripper_mode": "analog",  # "threshold" | "toggle" | "analog"
    "gripper_close_thresh": 0.40,
    "gripper_open_thresh": 0.60,
    "trigger_open": 1000.0,
    "trigger_close": 0.0,
    "require_handle_sync_btn": True,
    "show_leader_3d": True,
    "show_leader_real_3d": True,
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _step_smooth_tracker(
    q_cmd: np.ndarray,
    v_cmd: np.ndarray,
    q_goal: np.ndarray,
    v_max: np.ndarray,
    a_max: np.ndarray,
    dt: float,
    tau: float = 0.055,
) -> Tuple[np.ndarray, np.ndarray]:
    """Second-order C1-continuous acceleration- and velocity-limited joint tracker."""
    q_next = np.empty(6, dtype=float)
    v_next = np.empty(6, dtype=float)
    tau_eff = max(tau, 2.2 * dt)
    for i in range(6):
        e = float(q_goal[i] - q_cmd[i])
        ae = abs(e)
        am = max(1.0, float(a_max[i]))
        vm = max(1.0, float(v_max[i]))
        v_lin = ae / tau_eff
        disc = (1.6 * am * dt) ** 2 + 2.0 * am * ae
        v_brk = max(0.0, math.sqrt(disc) - 1.6 * am * dt)
        mag = min(vm, v_lin, v_brk)
        v_des = mag if e >= 0.0 else -mag
        dv = _clamp(v_des - float(v_cmd[i]), -am * dt, am * dt)
        vn = float(v_cmd[i]) + dv
        if ae < 1e-4 and abs(vn) < am * dt:
            vn = 0.0
            qn = float(q_goal[i])
        else:
            qn = float(q_cmd[i]) + 0.5 * (float(v_cmd[i]) + vn) * dt
        q_next[i] = qn
        v_next[i] = vn
    return q_next, v_next


class AliciaTeleopController:
    """Bridges Alicia-DL UR leader state into Twin UI comparison & responsive ECO65 teleop control."""

    def __init__(self, twin: Any, config_path: str = CONFIG_PATH) -> None:
        self.twin = twin
        self.config_path = config_path
        self._cfg_lock = threading.RLock()
        self.cfg = self._load_config()

        self.reader = AliciaLeaderReader(port=str(self.cfg["port"]), poll_hz=150.0)

        self._ctrl_lock = threading.Lock()
        self._enabled = False
        self._controlling = False
        self._in_sync = False
        self._leader_ref: Optional[np.ndarray] = None
        self._eco_ref: Optional[np.ndarray] = None
        self._branch_shift: Optional[np.ndarray] = None
        self._q_ema: Optional[np.ndarray] = None
        self._q_cmd: Optional[np.ndarray] = None
        self._v_cmd: Optional[np.ndarray] = None
        self._sync_start_ts: float = 0.0
        self._wait_sync_release: bool = False
        self._control_msg = "遥操开关关闭（仅对比监控）"
        self._hf_err_count = 0

        # Cached safety check for UI readiness display (~10 Hz)
        self._safety_lock = threading.Lock()
        self._last_safety_ts = 0.0
        self._last_safety_q: Optional[np.ndarray] = None
        self._last_safety_issue: Optional[str] = None

        # Gripper throttling & trigger state
        self._last_grip_ts = 0.0
        self._last_grip_frac: Optional[float] = None
        self._grip_filtered_frac: Optional[float] = None
        self._grip_motion_active = False
        self._grip_motion_watch = 1.0
        self._grip_motion_ts = 0.0
        self._grip_closed_state: Optional[bool] = None
        self._last_grip_closed: Optional[bool] = None
        self._grip_toggle_armed: bool = True

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._control_loop, daemon=True)
        self._thread.start()

    def _load_config(self) -> Dict[str, Any]:
        cfg = dict(DEFAULT_CONFIG)
        cfg["joint_dir"] = list(DEFAULT_CONFIG["joint_dir"])
        cfg["joint_offset_deg"] = list(DEFAULT_CONFIG["joint_offset_deg"])
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if k in DEFAULT_CONFIG:
                            cfg[k] = v
            except Exception as exc:
                print(f"[示教臂] 读取 {self.config_path} 失败，使用默认配置: {exc}")
        cfg["joint_dir"] = [1 if int(x) >= 0 else -1 for x in cfg["joint_dir"][:6]]
        cfg["joint_offset_deg"] = [float(x) for x in cfg["joint_offset_deg"][:6]]
        cfg["base_yaw_deg"] = float(cfg.get("base_yaw_deg", DEFAULT_CONFIG["base_yaw_deg"]))
        cfg["max_speed_deg_s"] = float(_clamp(float(cfg.get("max_speed_deg_s", 90.0)), 10.0, 140.0))
        cfg["max_acc_deg_s2"] = float(_clamp(float(cfg.get("max_acc_deg_s2", 180.0)), 40.0, 500.0))
        cfg["ema_alpha"] = float(_clamp(float(cfg.get("ema_alpha", 0.65)), 0.1, 1.0))
        cfg["high_follow"] = bool(cfg.get("high_follow", False))
        cfg["high_follow_radio"] = int(_clamp(float(cfg.get("high_follow_radio", 500)), 0.0, 999.0))
        g_mode = str(cfg.get("gripper_mode", "analog"))
        cfg["gripper_mode"] = g_mode if g_mode in ("threshold", "toggle", "analog") else "analog"
        cfg["gripper_close_thresh"] = float(_clamp(float(cfg.get("gripper_close_thresh", 0.40)), 0.1, 0.49))
        cfg["gripper_open_thresh"] = float(_clamp(float(cfg.get("gripper_open_thresh", 0.60)), 0.51, 0.9))
        return cfg

    def _save_config_locked(self) -> None:
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
                f.write("\n")
        except OSError as exc:
            print(f"[示教臂] 保存配置失败: {exc}")

    def _get_cfg_copy(self) -> Dict[str, Any]:
        with self._cfg_lock:
            out = dict(self.cfg)
            out["joint_dir"] = list(self.cfg["joint_dir"])
            out["joint_offset_deg"] = list(self.cfg["joint_offset_deg"])
            return out

    def _clip_eco_joints(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.twin.robot.q_min, self.twin.robot.q_max)

    def _effective_offsets(self, cfg: Dict[str, Any]) -> np.ndarray:
        offs = np.asarray(cfg["joint_offset_deg"], dtype=float).copy()
        offs[0] += float(cfg.get("base_yaw_deg", 0.0))
        return offs

    def _wrap_to_branch(
        self, raw: np.ndarray, ref_q: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Shift each joint by 360*k to stay on the branch closest to ref_q within ECO65 limits."""
        wrapped = np.asarray(raw, dtype=float).copy()
        shift = np.zeros(6, dtype=float)
        has_ref = ref_q is not None and len(ref_q) >= 6
        for i in range(6):
            anchor = float(ref_q[i]) if has_ref else 0.0
            k = round((anchor - float(raw[i])) / 360.0)
            cand = float(raw[i]) + 360.0 * k
            if self.twin.robot.q_min[i] <= cand <= self.twin.robot.q_max[i]:
                shift[i] = 360.0 * k
            else:
                k0 = round(-float(raw[i]) / 360.0)
                cand0 = float(raw[i]) + 360.0 * k0
                if self.twin.robot.q_min[i] <= cand0 <= self.twin.robot.q_max[i]:
                    shift[i] = 360.0 * k0
                else:
                    shift[i] = 0.0
            wrapped[i] = float(raw[i]) + shift[i]
        return wrapped, shift

    def _compute_mapped_q(
        self,
        leader_q: List[float],
        cfg: Dict[str, Any],
        in_sync: bool,
        leader_ref: Optional[np.ndarray],
        eco_ref: Optional[np.ndarray],
        eco_q: Optional[List[float]] = None,
        branch_shift: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        dirs = np.asarray(cfg["joint_dir"], dtype=float)
        offs = self._effective_offsets(cfg)
        lq = np.asarray(leader_q, dtype=float)
        if cfg["mode"] == "relative" and in_sync and leader_ref is not None and eco_ref is not None:
            raw = eco_ref + dirs * (lq - leader_ref)
        elif in_sync and branch_shift is not None:
            raw = offs + dirs * lq + branch_shift
        else:
            raw0 = offs + dirs * lq
            ref_arr = np.asarray(eco_q[:6], dtype=float) if (eco_q is not None and len(eco_q) >= 6) else None
            raw, _ = self._wrap_to_branch(raw0, ref_arr)
        return self._clip_eco_joints(raw)

    def _cached_safety_check(self, mapped_q: np.ndarray) -> Optional[str]:
        now = time.monotonic()
        with self._safety_lock:
            if (
                self._last_safety_q is not None
                and (now - self._last_safety_ts) < 0.1
                and float(np.max(np.abs(mapped_q - self._last_safety_q))) < 0.3
            ):
                return self._last_safety_issue
        issue = self.twin.check_joints(mapped_q)
        with self._safety_lock:
            self._last_safety_ts = now
            self._last_safety_q = mapped_q.copy()
            self._last_safety_issue = issue
        return issue

    def _trigger_to_open_frac(self, gripper_val: float, cfg: Dict[str, Any]) -> float:
        g_open = float(cfg["trigger_open"])
        g_close = float(cfg["trigger_close"])
        denom = g_open - g_close
        if abs(denom) < 1e-6:
            return 1.0
        return _clamp((float(gripper_val) - g_close) / denom, 0.0, 1.0)

    def _eval_trigger_closed(self, open_frac: float, cfg: Dict[str, Any], update_state: bool = True) -> bool:
        """Evaluate binary gripper command from analog trigger with hysteresis or toggle."""
        mode = cfg.get("gripper_mode", "threshold")
        c_th = float(cfg.get("gripper_close_thresh", 0.40))
        o_th = float(cfg.get("gripper_open_thresh", 0.60))
        cur = (
            bool(self._grip_closed_state)
            if self._grip_closed_state is not None
            else bool(self.twin.robot.gripper_closed)
        )
        if mode == "toggle":
            if update_state:
                if open_frac >= o_th:
                    self._grip_toggle_armed = True
                elif self._grip_toggle_armed and open_frac <= c_th:
                    cur = not cur
                    self._grip_toggle_armed = False
                self._grip_closed_state = cur
            return cur
        if mode == "threshold":
            if open_frac <= c_th:
                nxt = True
            elif open_frac >= o_th:
                nxt = False
            else:
                nxt = cur
            if update_state:
                self._grip_closed_state = nxt
            return nxt
        return open_frac < 0.5

    def _busy_reason(self) -> Optional[str]:
        if self.twin.estopped:
            return "ECO65 急停中，先点击“解除急停”"
        if self.twin.executing:
            return "ECO65 正在执行轨迹"
        if self.twin.homing:
            return "ECO65 正在回初始位姿"
        if self.twin.drag_on:
            return "ECO65 正在拖动示教，请先关闭拖动示教"
        if self.twin.follow_on:
            return "网页跟随模式开着，请先关闭跟随模式"
        pr = getattr(self.twin, "policy_runner", None)
        if pr is not None and getattr(pr, "running", False):
            return "策略模型正在控制中"
        return None

    def _reset_sync_locked(self) -> None:
        was_ctrl = self._controlling
        self._controlling = False
        self._in_sync = False
        self._leader_ref = None
        self._eco_ref = None
        self._branch_shift = None
        self._q_ema = None
        self._q_cmd = None
        self._v_cmd = None
        self._sync_start_ts = 0.0
        self._last_grip_closed = None
        self._last_grip_frac = None
        self._grip_filtered_frac = None
        self._grip_motion_active = False
        self._grip_motion_ts = 0.0
        self._grip_toggle_armed = True
        if was_ctrl:
            self.twin.rec_cmd = None

    def set_enabled(self, on: bool) -> str:
        """Enable or disable Alicia-DL driving ECO65."""
        on = bool(on)
        if not on:
            cfg = self._get_cfg_copy()
            dt = 0.008 if cfg.get("high_follow", False) else 0.02
            with self._ctrl_lock:
                was_ctrl = self._controlling
                q_prev = self._q_cmd.copy() if self._q_cmd is not None else None
                v_prev = self._v_cmd.copy() if self._v_cmd is not None else None
                self._enabled = False
                self._wait_sync_release = False
                self._reset_sync_locked()
                self._control_msg = "遥操开关关闭（仅对比监控）"
            if was_ctrl:
                self._ramp_down_and_stop(cfg, q_prev, v_prev, dt)
            return "已关闭示教臂遥操（保留实时对比监控）"

        busy = self._busy_reason()
        if busy:
            return f"暂时无法开启示教臂遥操：{busy}"
        snap = self.reader.snapshot()
        if not snap["connected"] or snap["q_deg"] is None:
            return "示教臂未连接或未通电，无法开启遥操"

        cfg = self._get_cfg_copy()
        if cfg["mode"] == "absolute" and not cfg["calibrated"]:
            return "绝对映射尚未标定零位偏置：请先在网页点“标定当前姿态对齐”，或切换到相对离合模式"

        already_synced = bool(cfg["require_handle_sync_btn"] and snap["sync_pressed"])
        with self._ctrl_lock:
            self._enabled = True
            self._reset_sync_locked()
            self._wait_sync_release = already_synced
            if already_synced:
                self._control_msg = "⚠ 握把左键当前开着：请先按一下左键关闭，再重新按一下左键安全接管"
            else:
                self._control_msg = (
                    "遥操已允许：点按示教臂左键切换同步"
                    if cfg["require_handle_sync_btn"]
                    else "遥操已开启，正在等待姿态安全检查"
                )
        return self._control_msg

    def update_config(self, patch: Dict[str, Any]) -> str:
        """Update and persist teleop settings."""
        if not isinstance(patch, dict):
            return "配置格式错误"
        with self._cfg_lock:
            if patch.get("reset_urdf_defaults"):
                self.cfg["joint_dir"] = list(DEFAULT_CONFIG["joint_dir"])
                self.cfg["joint_offset_deg"] = list(DEFAULT_CONFIG["joint_offset_deg"])
                self.cfg["calibrated"] = True
                with self._ctrl_lock:
                    self._reset_sync_locked()
                self._save_config_locked()
                return "已恢复 URDF 默认映射参数"
            if "mode" in patch and patch["mode"] in ("absolute", "relative"):
                if patch["mode"] != self.cfg["mode"]:
                    with self._ctrl_lock:
                        self._reset_sync_locked()
                self.cfg["mode"] = patch["mode"]
            if "joint_dir" in patch and isinstance(patch["joint_dir"], list) and len(patch["joint_dir"]) == 6:
                old_dirs = list(self.cfg["joint_dir"])
                new_dirs = [1 if int(x) >= 0 else -1 for x in patch["joint_dir"]]
                if self.cfg["calibrated"] and "joint_offset_deg" not in patch:
                    snap = self.reader.snapshot()
                    if snap["connected"] and snap["q_deg"] is not None:
                        for i in range(6):
                            if new_dirs[i] != old_dirs[i]:
                                self.cfg["joint_offset_deg"][i] = round(
                                    self.cfg["joint_offset_deg"][i]
                                    + (old_dirs[i] - new_dirs[i]) * float(snap["q_deg"][i]),
                                    3,
                                )
                self.cfg["joint_dir"] = new_dirs
            if (
                "joint_offset_deg" in patch
                and isinstance(patch["joint_offset_deg"], list)
                and len(patch["joint_offset_deg"]) == 6
            ):
                self.cfg["joint_offset_deg"] = [float(x) for x in patch["joint_offset_deg"]]
            if "calibrated" in patch:
                self.cfg["calibrated"] = bool(patch["calibrated"])
            if "align_threshold_deg" in patch:
                self.cfg["align_threshold_deg"] = float(_clamp(float(patch["align_threshold_deg"]), 2.0, 60.0))
            if "max_speed_deg_s" in patch:
                self.cfg["max_speed_deg_s"] = float(_clamp(float(patch["max_speed_deg_s"]), 10.0, 140.0))
            if "max_acc_deg_s2" in patch:
                self.cfg["max_acc_deg_s2"] = float(_clamp(float(patch["max_acc_deg_s2"]), 40.0, 500.0))
            if "ema_alpha" in patch:
                self.cfg["ema_alpha"] = float(_clamp(float(patch["ema_alpha"]), 0.1, 1.0))
            if "high_follow" in patch:
                hf = bool(patch["high_follow"])
                if hf != bool(self.cfg.get("high_follow", False)):
                    with self._ctrl_lock:
                        self._reset_sync_locked()
                self.cfg["high_follow"] = hf
            if "high_follow_radio" in patch:
                self.cfg["high_follow_radio"] = int(_clamp(float(patch["high_follow_radio"]), 0.0, 999.0))
            if "sync_gripper" in patch:
                self.cfg["sync_gripper"] = bool(patch["sync_gripper"])
            if "gripper_mode" in patch and patch["gripper_mode"] in ("threshold", "toggle", "analog"):
                if patch["gripper_mode"] != self.cfg.get("gripper_mode"):
                    self._last_grip_closed = None
                    self._grip_closed_state = None
                    self._grip_toggle_armed = True
                self.cfg["gripper_mode"] = patch["gripper_mode"]
            if "gripper_close_thresh" in patch:
                self.cfg["gripper_close_thresh"] = float(_clamp(float(patch["gripper_close_thresh"]), 0.1, 0.49))
            if "gripper_open_thresh" in patch:
                self.cfg["gripper_open_thresh"] = float(_clamp(float(patch["gripper_open_thresh"]), 0.51, 0.9))
            if "require_handle_sync_btn" in patch:
                self.cfg["require_handle_sync_btn"] = bool(patch["require_handle_sync_btn"])
            if "show_leader_3d" in patch:
                self.cfg["show_leader_3d"] = bool(patch["show_leader_3d"])
            if "show_leader_real_3d" in patch:
                self.cfg["show_leader_real_3d"] = bool(patch["show_leader_real_3d"])
            if "base_yaw_deg" in patch:
                val = float(patch["base_yaw_deg"])
                if val != float(self.cfg.get("base_yaw_deg", 0.0)):
                    with self._ctrl_lock:
                        self._reset_sync_locked()
                self.cfg["base_yaw_deg"] = val
            if "port" in patch:
                self.cfg["port"] = str(patch["port"] or "auto")
                self.reader.set_port(self.cfg["port"])
            self._save_config_locked()
        return "示教臂配置已保存"

    def calibrate_here(self) -> Tuple[bool, str]:
        """Calibrate joint_offset_deg so current leader pose maps identically to current ECO65 pose."""
        snap = self.reader.snapshot()
        if not snap["connected"] or snap["q_deg"] is None:
            return False, "示教臂未连接，无法标定"
        st = self.twin.robot.read_state()
        if st is None:
            return False, "还没读到 ECO65 实际关节角，无法标定"

        eco_q = [float(x) for x in st[1][:6]]
        leader_q = [float(x) for x in snap["q_deg"]]
        with self._cfg_lock:
            dirs = self.cfg["joint_dir"]
            base_yaw = float(self.cfg.get("base_yaw_deg", 0.0))
            offsets = [
                round(eco_q[i] - (base_yaw if i == 0 else 0.0) - dirs[i] * leader_q[i], 3)
                for i in range(6)
            ]
            self.cfg["joint_offset_deg"] = offsets
            self.cfg["calibrated"] = True
            self._save_config_locked()
        return True, f"已完成当前姿态零位标定（偏置 {[round(x, 1) for x in offsets]}°）"

    def set_leader_torque(self, on: bool) -> Tuple[bool, str]:
        """Lock (torque on) or unlock (torque off) the Alicia-DL leader servos."""
        ok = self.reader.set_torque(on)
        if not ok:
            return False, "示教臂未连接，无法切换锁止状态"
        return True, "示教臂已上电锁定当前姿势" if on else "示教臂已卸力解锁（请先扶住握把）"

    def align_eco_to_leader(self, on_done: Optional[Callable[[str, str], None]] = None) -> Tuple[bool, str]:
        """Slowly move ECO65 via PTP trajectory to match current mapped leader pose."""
        busy = self._busy_reason()
        if busy:
            return False, f"无法对齐：{busy}"
        snap = self.reader.snapshot()
        if not snap["connected"] or snap["q_deg"] is None:
            return False, "示教臂未连接"
        cfg = self._get_cfg_copy()
        if cfg["mode"] == "absolute" and not cfg["calibrated"]:
            return False, "请先将两臂摆至大致一致并点击“标定当前姿态对齐”"
        st = self.twin.robot.read_state()
        if st is None:
            return False, "还没读到 ECO65 实际关节角"

        q0 = np.asarray(st[1][:6], dtype=float)
        q1 = self._compute_mapped_q(snap["q_deg"], cfg, False, None, None, eco_q=st[1][:6])
        if float(np.max(np.abs(q1 - q0))) < 0.8:
            return True, "两臂姿态已很接近（偏差 < 0.8°），无需移动"

        path, Q, bad = self.twin.ptp_path(q0, q1, self.twin.robot.finger_ext())
        if bad:
            return False, f"对齐路径安全检查未通过：{bad}"
        steps = self.twin.timing(path, Q, 0.12, 0.45)
        if not steps:
            return True, "两臂姿态已一致"

        self.set_enabled(False)
        plan = {
            "approach": [],
            "samples": steps,
            "events": [],
            "dt": 0.02,
            "n": len(steps),
            "duration": len(steps) * 0.02,
            "approach_s": 0.0,
        }
        cb = on_done if on_done is not None else (lambda _s, _p: None)
        threading.Thread(target=self.twin.execute, args=(plan, cb), daemon=True).start()
        dur = plan["duration"]
        return True, f"正在慢速将 ECO65 关节对齐到示教臂目标（约 {dur:.1f} 秒）"

    def _send_eco_joints(self, q_next: np.ndarray, cfg: Dict[str, Any]) -> None:
        """Stream joint target via 125 Hz high-follow CANFD (trajectory_mode=2) or low-follow fallback."""
        with self.twin.lock:
            arm = getattr(self.twin.robot, "arm", None)
            if cfg.get("high_follow", False) and arm is not None and hasattr(arm, "rm_movej_canfd"):
                q_list = [float(v) for v in q_next]
                radio = int(_clamp(float(cfg.get("high_follow_radio", 500)), 0.0, 999.0))
                ret = arm.rm_movej_canfd(q_list, True, 0, 2, radio)
                self.twin.robot.q_cmd = np.array(q_list, dtype=float)
                if ret != 0:
                    self._hf_err_count += 1
                    if self._hf_err_count % 50 == 1:
                        print(f"[警告] 高跟随关节透传失败，错误码 {ret}（累计 {self._hf_err_count} 次）")
            else:
                self.twin.robot.send_joints(q_next)

    def _ramp_down_and_stop(
        self,
        cfg: Dict[str, Any],
        q_cmd: Optional[np.ndarray],
        v_cmd: Optional[np.ndarray],
        dt: float,
    ) -> None:
        """Smoothly decelerate commanded velocity to zero before settling."""
        if q_cmd is not None and v_cmd is not None and float(np.max(np.abs(v_cmd))) > 2.0:
            arm_acc = float(cfg.get("max_acc_deg_s2", 180.0))
            wrist_acc = min(360.0, arm_acc * 1.7)
            a_stop = np.array([arm_acc] * 3 + [wrist_acc] * 3, dtype=float) * 1.5
            q_cur = q_cmd.copy()
            v_cur = v_cmd.copy()
            steps = max(1, int(round(0.25 / dt)))
            for _ in range(steps):
                if float(np.max(np.abs(v_cur))) <= 1.0 or self._stop.is_set():
                    break
                t_s = time.monotonic()
                dv = np.clip(-v_cur, -a_stop * dt, a_stop * dt)
                v_next = v_cur + dv
                q_next = self._clip_eco_joints(q_cur + 0.5 * (v_cur + v_next) * dt)
                bad = self.twin.check_joints(q_next, self.twin.flange_r(q_cur))
                if bad:
                    break
                self._send_eco_joints(q_next, cfg)
                q_cur = q_next
                v_cur = v_next
                rem = t_s + dt - time.monotonic()
                if rem > 0:
                    self._stop.wait(rem)
        if not cfg.get("high_follow", False):
            with self.twin.lock:
                self.twin.robot.stop()

    def _control_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            cfg = self._get_cfg_copy()
            dt = 0.008 if cfg.get("high_follow", False) else 0.02
            snap = self.reader.snapshot()
            st = self.twin.robot.read_state()

            with self._ctrl_lock:
                enabled = self._enabled
                wait_rel = self._wait_sync_release

            if not enabled:
                time.sleep(0.05)
                continue

            busy = self._busy_reason()
            if busy:
                with self._ctrl_lock:
                    self._enabled = False
                    self._wait_sync_release = False
                    self._reset_sync_locked()
                    self._control_msg = f"已自动退出遥操：{busy}"
                if not cfg.get("high_follow", False):
                    with self.twin.lock:
                        self.twin.robot.stop()
                continue

            if not snap["connected"] or snap["q_deg"] is None or st is None or (time.time() - st[0] > 0.3):
                with self._ctrl_lock:
                    was_ctrl = self._controlling
                    q_prev = self._q_cmd.copy() if self._q_cmd is not None else None
                    v_prev = self._v_cmd.copy() if self._v_cmd is not None else None
                    self._reset_sync_locked()
                    self._control_msg = "通信状态异常或超时，已暂停输出"
                if was_ctrl:
                    self._ramp_down_and_stop(cfg, q_prev, v_prev, dt)
                time.sleep(0.02)
                continue

            if wait_rel:
                if snap["sync_pressed"]:
                    with self._ctrl_lock:
                        self._control_msg = "⚠ 握把左键当前开着：请先按一下左键关闭，再重新按一下左键安全接管"
                    self._stop.wait(dt)
                    continue
                with self._ctrl_lock:
                    self._wait_sync_release = False

            want_sync = (not cfg["require_handle_sync_btn"]) or bool(snap["sync_pressed"])
            if not want_sync:
                with self._ctrl_lock:
                    was_ctrl = self._controlling
                    q_prev = self._q_cmd.copy() if self._q_cmd is not None else None
                    v_prev = self._v_cmd.copy() if self._v_cmd is not None else None
                    self._reset_sync_locked()
                    self._control_msg = "待命中：点按示教臂左键开启同步操控"
                if was_ctrl:
                    self._ramp_down_and_stop(cfg, q_prev, v_prev, dt)
                self._stop.wait(dt)
                continue

            eco_q = np.asarray(st[1][:6], dtype=float)
            leader_q = np.asarray(snap["q_deg"], dtype=float)

            with self._ctrl_lock:
                in_sync = self._in_sync
                leader_ref = self._leader_ref
                eco_ref = self._eco_ref
                branch_shift = self._branch_shift
                q_ema = self._q_ema
                q_cmd = self._q_cmd
                v_cmd = self._v_cmd
                sync_start_ts = self._sync_start_ts

            if not in_sync:
                shift0 = np.zeros(6, dtype=float)
                if cfg["mode"] == "absolute":
                    if not cfg["calibrated"]:
                        with self._ctrl_lock:
                            self._control_msg = "未标定零位偏置，拒绝控制"
                        self._stop.wait(dt)
                        continue
                    raw0 = self._effective_offsets(cfg) + (
                        np.asarray(cfg["joint_dir"], dtype=float) * leader_q
                    )
                    wrapped0, shift0 = self._wrap_to_branch(raw0, eco_q)
                    target0 = self._clip_eco_joints(wrapped0)
                    diffs = np.abs(target0 - eco_q)
                    max_d = float(np.max(diffs))
                    if max_d > float(cfg["align_threshold_deg"]):
                        worst = int(np.argmax(diffs)) + 1
                        with self._ctrl_lock:
                            th = cfg["align_threshold_deg"]
                            self._control_msg = f"偏差过大禁止接管：J{worst} 差 {max_d:.1f}° > {th:.0f}°"
                        self._stop.wait(dt)
                        continue

                issue0 = self.twin.check_joints(eco_q)
                if issue0:
                    with self._ctrl_lock:
                        self._control_msg = f"当前位置不满足安全条件：{issue0}"
                    self._stop.wait(dt)
                    continue

                with self._ctrl_lock:
                    self._in_sync = True
                    self._leader_ref = leader_q.copy()
                    self._eco_ref = eco_q.copy()
                    self._branch_shift = shift0.copy()
                    self._q_ema = eco_q.copy()
                    self._q_cmd = eco_q.copy()
                    self._v_cmd = np.zeros(6, dtype=float)
                    self._sync_start_ts = time.monotonic()
                    self._grip_closed_state = bool(self.twin.robot.gripper_closed)
                    self._last_grip_closed = bool(self.twin.robot.gripper_closed)
                    grip = getattr(self.twin.robot, "gripper", None)
                    grip_width = grip.width() if grip is not None else None
                    grip_start = grip_width if grip_width is not None else self._trigger_to_open_frac(snap["gripper_val"], cfg)
                    self._grip_filtered_frac = grip_start
                    self._grip_motion_active = False
                    self._grip_motion_watch = grip_start
                    self._grip_motion_ts = time.monotonic()
                    self._last_grip_frac = grip_start
                    self._last_grip_ts = self._grip_motion_ts
                    self._grip_toggle_armed = (
                        self._trigger_to_open_frac(snap["gripper_val"], cfg)
                        >= float(cfg.get("gripper_open_thresh", 0.60))
                    )
                    leader_ref = self._leader_ref
                    eco_ref = self._eco_ref
                    branch_shift = self._branch_shift
                    q_ema = self._q_ema
                    q_cmd = self._q_cmd
                    v_cmd = self._v_cmd
                    sync_start_ts = self._sync_start_ts

            target_q = self._compute_mapped_q(
                snap["q_deg"],
                cfg,
                True,
                leader_ref,
                eco_ref,
                eco_q=list(map(float, eco_q)),
                branch_shift=branch_shift,
            )
            alpha_base = float(cfg["ema_alpha"])
            alpha = 1.0 if alpha_base >= 0.999 else (1.0 - (1.0 - alpha_base) ** (dt / 0.02))
            assert q_ema is not None and q_cmd is not None and v_cmd is not None
            q_ema_next = alpha * target_q + (1.0 - alpha) * q_ema

            soft_frac = _clamp((time.monotonic() - sync_start_ts) / 0.6, 0.0, 1.0)
            v_scale = 0.30 + 0.70 * soft_frac
            a_scale = 0.25 + 0.75 * soft_frac
            arm_spd = float(cfg["max_speed_deg_s"])
            wrist_spd = min(180.0, arm_spd * 1.6)
            arm_acc = float(cfg.get("max_acc_deg_s2", 180.0))
            wrist_acc = min(360.0, arm_acc * 1.7)
            v_max_vec = np.array([arm_spd] * 3 + [wrist_spd] * 3, dtype=float) * v_scale
            a_max_vec = np.array([arm_acc] * 3 + [wrist_acc] * 3, dtype=float) * a_scale
            q_next_raw, v_next = _step_smooth_tracker(
                q_cmd, v_cmd, q_ema_next, v_max_vec, a_max_vec, dt
            )
            q_next = self._clip_eco_joints(q_next_raw)

            r_prev = self.twin.flange_r(q_cmd)
            bad = self.twin.check_joints(q_next, r_prev)
            if bad:
                with self._ctrl_lock:
                    self._v_cmd = np.zeros(6, dtype=float)
                    self._controlling = False
                    self._control_msg = f"安全拦截（停在当前位置）：{bad}"
                self._stop.wait(dt)
                continue

            self._send_eco_joints(q_next, cfg)

            open_frac = self._trigger_to_open_frac(snap["gripper_val"], cfg)
            if cfg["sync_gripper"]:
                g = getattr(self.twin.robot, "gripper", None)
                g_mode = cfg.get("gripper_mode", "threshold")
                if g_mode in ("threshold", "toggle"):
                    desired_closed = self._eval_trigger_closed(open_frac, cfg, update_state=True)
                    if self._last_grip_closed is None or desired_closed != self._last_grip_closed:
                        self._last_grip_closed = desired_closed
                        self.twin.robot.gripper_closed = desired_closed
                        if g is not None:
                            g.set_closed(desired_closed)
                else:
                    idle_deadband = 0.02
                    active_deadband = 0.001
                    update_period = 1.0 / 50.0
                    now_g = time.monotonic()
                    filter_alpha = 0.65 if self._grip_motion_active else 0.20
                    if self._grip_filtered_frac is None:
                        self._grip_filtered_frac = open_frac
                    else:
                        self._grip_filtered_frac += filter_alpha * (open_frac - self._grip_filtered_frac)
                    filtered_open = self._grip_filtered_frac
                    if not self._grip_motion_active:
                        if abs(filtered_open - self._grip_motion_watch) >= idle_deadband:
                            self._grip_motion_active = True
                            self._grip_motion_watch = filtered_open
                            self._grip_motion_ts = now_g
                    else:
                        if abs(filtered_open - self._grip_motion_watch) >= 0.005:
                            self._grip_motion_watch = filtered_open
                            self._grip_motion_ts = now_g
                        elif now_g - self._grip_motion_ts >= 0.8:
                            self._grip_motion_active = False
                            self._grip_motion_watch = filtered_open
                    if open_frac >= 0.998:
                        filtered_open = self._grip_filtered_frac = 1.0
                    elif open_frac <= 0.002:
                        filtered_open = self._grip_filtered_frac = 0.0
                    deadband = active_deadband if self._grip_motion_active else idle_deadband
                    if (
                        self._last_grip_frac is None
                        or abs(filtered_open - self._last_grip_frac) >= deadband
                        or (open_frac >= 0.998 or open_frac <= 0.002) and filtered_open != self._last_grip_frac
                    ) and (now_g - self._last_grip_ts) >= update_period:
                        self._last_grip_ts = now_g
                        self._last_grip_frac = filtered_open
                        self.twin.robot.gripper_closed = filtered_open < 0.5
                        if g is not None:
                            g.set_width(filtered_open)
            self.twin.rec_cmd = (
                list(map(float, q_next)),
                bool(self.twin.robot.gripper_closed),
                self._last_grip_frac if cfg["sync_gripper"] and cfg.get("gripper_mode") == "analog" else None,
            )
            with self._ctrl_lock:
                self._q_ema = q_ema_next
                self._q_cmd = q_next
                self._v_cmd = v_next
                self._controlling = True
                self._control_msg = "实时遥操控制中"

            rem = t0 + dt - time.monotonic()
            if rem > 0:
                self._stop.wait(rem)

    def status_dict(self, eco_q: Optional[List[float]]) -> Dict[str, Any]:
        """Build complete comparison & readiness telemetry payload for web UI."""
        cfg = self._get_cfg_copy()
        snap = self.reader.snapshot()
        with self._ctrl_lock:
            enabled = self._enabled
            controlling = self._controlling
            in_sync = self._in_sync
            wait_rel = self._wait_sync_release
            leader_ref = self._leader_ref
            eco_ref = self._eco_ref
            branch_shift = self._branch_shift
            control_msg = self._control_msg

        open_frac = self._trigger_to_open_frac(snap["gripper_val"], cfg)
        grip_closed = self._eval_trigger_closed(
            open_frac,
            cfg,
            update_state=(not controlling and cfg.get("gripper_mode", "threshold") == "threshold"),
        )
        base: Dict[str, Any] = {
            "connected": bool(snap["connected"]),
            "port": snap["port"],
            "sn": snap["sn"],
            "hw_ver": snap["hw_ver"],
            "fw_ver": snap["fw_ver"],
            "fps": snap["fps"],
            "temps": snap["temps"],
            "run_status_text": snap["run_status_text"],
            "sync_pressed": snap["sync_pressed"],
            "locked": snap["locked"],
            "gripper_val": round(float(snap["gripper_val"]), 1),
            "trigger_open_frac": round(open_frac, 3),
            "gripper_cmd_closed": bool(grip_closed),
            "enabled": enabled,
            "controlling": controlling,
            "control_msg": control_msg,
            "config": cfg,
            "error": snap["error"],
        }

        if not snap["connected"] or snap["q_deg"] is None:
            base.update(
                {
                    "leader_q": None,
                    "leader_raw_q": None,
                    "mapped_q": None,
                    "diff_deg": None,
                    "max_diff_deg": None,
                    "worst_joint": None,
                    "per_joint_ok": None,
                    "safety_issue": None,
                    "show_overlay_ghost": False,
                    "ready": False,
                    "state_code": "disconnected",
                    "banner": "示教臂未连接（请检查 USB-Type-C 数据线和电源开关）",
                    "hint": snap["error"] or "等待接入 /dev/ttyACM* ...",
                }
            )
            return base

        leader_q = [round(float(x), 2) for x in snap["q_deg"]]
        raw_q = [round(float(x), 2) for x in (snap["raw_q_deg"] or snap["q_deg"])]
        is_uncalibrated_abs = cfg["mode"] == "absolute" and not cfg["calibrated"]
        is_rel_idle = cfg["mode"] == "relative" and not in_sync
        show_overlay_ghost = bool(cfg["show_leader_3d"] and (cfg["mode"] == "absolute" or in_sync))

        if is_rel_idle and eco_q is not None and len(eco_q) >= 6:
            mapped_np = self._clip_eco_joints(np.asarray(eco_q[:6], dtype=float))
        else:
            mapped_np = self._compute_mapped_q(
                leader_q,
                cfg,
                in_sync,
                leader_ref,
                eco_ref,
                eco_q=eco_q,
                branch_shift=branch_shift,
            )
        mapped_q = [round(float(x), 2) for x in mapped_np]
        safety_issue = None if is_uncalibrated_abs else self._cached_safety_check(mapped_np)

        diff_deg: Optional[List[float]] = None
        max_diff: Optional[float] = None
        worst_joint: Optional[int] = None
        per_joint_ok: Optional[List[bool]] = None
        th = float(cfg["align_threshold_deg"])
        if eco_q is not None and len(eco_q) >= 6:
            diff_deg = [round(mapped_q[i] - float(eco_q[i]), 2) for i in range(6)]
            abs_d = [abs(d) for d in diff_deg]
            max_diff = round(max(abs_d), 2)
            worst_joint = abs_d.index(max(abs_d)) + 1
            per_joint_ok = [a <= th for a in abs_d]

        # Determine readiness & UI guidance banner
        busy = self._busy_reason()
        if controlling:
            ready = True
            state_code = "controlling"
            banner = "● 正在同步操控 ECO65（再按一下示教臂左键或点关闭开关即停止）"
            mode_txt = "相对离合" if cfg["mode"] == "relative" else "绝对 1:1"
            follow_txt = "高跟随 125Hz" if cfg.get("high_follow", False) else "低跟随 50Hz"
            if cfg.get("gripper_mode", "threshold") == "analog":
                grip_txt = f"开合 {(open_frac * 100):.0f}%"
            else:
                grip_txt = "闭合" if grip_closed else "张开"
            hint = f"模式: {mode_txt} · {follow_txt} · 夹爪: {grip_txt}"
        elif is_uncalibrated_abs:
            ready = False
            state_code = "uncalibrated"
            banner = "⚠ 尚未零位标定：请对照旁边【黑色示教臂模型】与【蓝色 ECO65】，将两台实体臂摆成相同姿势后点「标定当前姿态对齐」"
            hint = "标定后将开启 ECO65 映射虚影与六轴对齐判定；也可切到“相对离合”模式免对齐直接控"
        elif safety_issue:
            ready = False
            state_code = "unsafe"
            banner = f"✕ 映射姿态不安全：{safety_issue}"
            hint = "请对照 ECO65 上的红色映射虚影，向蓝色 ECO65 方向调整示教臂（若某轴反了可勾“反向”）"
        elif busy:
            ready = False
            state_code = "blocked"
            banner = f"⏸ {busy}"
            hint = "当前状态已被其他控制任务占用"
        elif enabled and wait_rel:
            ready = False
            state_code = "blocked"
            banner = "⚠ 握把左键当前处于开启状态：请先按一下左键关闭，再重新点按左键安全接管"
            hint = "安全防误触保护：防止点击“开启遥操”瞬间直接起跳"
        elif cfg["mode"] == "relative":
            ready = True
            state_code = "ready"
            banner = "✓ 相对离合模式就绪（点按握把左键开始增量同步）"
            hint = "离合模式从 ECO65 当前姿态零跳变出发；点按左键后将实时显示映射虚影"
        elif diff_deg is None or max_diff is None or worst_joint is None:
            ready = False
            state_code = "disconnected"
            banner = "等待读取 ECO65 当前关节角..."
            hint = ""
        elif max_diff > th:
            ready = False
            state_code = "misaligned"
            banner = f"⚠ 姿态偏差偏大：J{worst_joint} 差 {diff_deg[worst_joint - 1]:+.1f}°（需 ≤ ±{th:.0f}°）"
            hint = "请对照 ECO65 上的橙色虚影，调整示教臂使其与蓝色 ECO65 重合（或点“慢速对齐 ECO65”）"
        else:
            ready = True
            state_code = "ready"
            banner = f"✓ 姿态已对齐（最大差 {max_diff:.1f}° ≤ {th:.0f}°），符合遥操条件"
            hint = (
                "点击“开启遥操”后点按握把左键即可实时控制"
                if not enabled
                else "已允许遥操：点按握把左键切换同步（右圆键可锁止/解锁示教臂）"
            )

        base.update(
            {
                "leader_q": leader_q,
                "leader_raw_q": raw_q,
                "mapped_q": mapped_q,
                "diff_deg": diff_deg,
                "max_diff_deg": max_diff,
                "worst_joint": worst_joint,
                "per_joint_ok": per_joint_ok,
                "safety_issue": safety_issue,
                "show_overlay_ghost": show_overlay_ghost,
                "ready": ready,
                "state_code": state_code,
                "banner": banner,
                "hint": hint,
            }
        )
        return base

    def close(self) -> None:
        self._stop.set()
        with self._ctrl_lock:
            self._enabled = False
            self._reset_sync_locked()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.reader.close()
