"""ECO65 + CTAG2F90-D 空载半行程对照。默认离线；--live 在总控机终端运行。"""
import argparse
import csv
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


IP = '192.168.1.18'
PORT = 8080
POS, TRIGGER, ACTUAL = 0x0102, 0x0108, 0x0419
MAX_POS = 500  # 0 全开，500 半开，空载半行程
MAX_AGE = 0.4  # 从读取开始计时，反馈过期就中断


def ramp(t):
    fraction = min(1.0, t / 3.0, max(0.0, (7.0 - t) / 3.0))
    return round(fraction * MAX_POS)


def run_pass(bus, burst, target_at=ramp, duration=7.0, emit=lambda *args: None):
    """使用同一时钟驱动所有目标。命令完成时仅选取当前目标。"""
    if burst not in (1, 2):
        raise ValueError('每组目标数必须为 1 或 2')
    start = bus.now()
    last_read = None
    last_target = 0
    sent = 0
    last_position = None
    moves, reads = [], []
    while True:
        now = bus.now()
        age = 0 if last_read is None else now - last_read
        if age >= MAX_AGE:
            raise RuntimeError('实际开度反馈已过期')
        target = target_at(now - start)
        if not 0 <= target <= MAX_POS:
            raise ValueError('目标超出半行程')
        if (last_read is None or sent >= burst or age >= 0.22
                or target == last_target):
            pos = bus.read()
            if bus.now() - (now if last_read is None else last_read) >= MAX_AGE:
                raise RuntimeError('读取实际开度超时')
            if not 0 <= pos <= MAX_POS + 50:
                raise RuntimeError(f'实测位置超出实验范围，读数 {pos}')
            if last_read is None and pos > 25:
                raise RuntimeError(f'实验起点需要全开，位置读数 {pos}（全开为 0）')
            if last_position is not None and abs(pos - last_position) > 140:
                raise RuntimeError('实际位置跳变，实验中止')
            if abs(pos - last_target) > 120:
                raise RuntimeError('开度反馈与已发目标偏差过大')
            reads.append(now - start)
            emit('feedback', now - start, bus.now() - start, pos)
            last_position, last_read, sent = pos, now, 0
            if now - start >= duration and last_target == 0 and pos <= 25:
                break
            if bus.now() - start > duration + 1.5:
                raise RuntimeError('结束位置未按时到达')
        else:
            bus.position(target)
            if bus.now() - last_read >= MAX_AGE:
                raise RuntimeError('写入后反馈已过期，停止触发')
            bus.trigger()
            moves.append(now - start)
            emit('target', now - start, bus.now() - start, target)
            if bus.now() - last_read >= MAX_AGE:
                raise RuntimeError('运动触发后反馈已过期')
            last_target, sent = target, sent + 1
    gaps = [b-a for a,b in zip(moves, moves[1:]) if b-a < 0.4]
    if gaps:
        max_read_gap = max(b-a for a,b in zip(reads, reads[1:]))
        print(f'目标 {len(moves)} 次，运动中目标间隔中位数 {statistics.median(gaps)*1000:.0f} ms，'
              f'最大反馈读取间隔 {max_read_gap*1000:.0f} ms')
    return moves, reads


class ReplayBus:
    """按操作分别循环使用记录的耗时。位置采用理想响应，只评估通信节奏。"""
    def __init__(self, delays):
        from itertools import cycle
        self.times = [cycle(values) for values in delays]
        self.t = 0.0
        self.pending = self.actual = 0

    def now(self):
        return self.t

    def read(self):
        self.t += next(self.times[2])
        return self.actual

    def position(self, pos):
        self.t += next(self.times[0])
        self.pending = pos

    def trigger(self):
        self.t += next(self.times[1])
        self.actual = self.pending


def trace_delays(path):
    import json
    with open(path, encoding='utf-8-sig', newline='') as f:
        packets = [r for r in csv.DictReader(f) if r['source'] in ('tx', 'rx')]
    delays = [[], [], []]
    for i, row in enumerate(packets):
        if (row['source'], row['value']) != ('tx', str(POS)):
            continue
        block = packets[i:i+6]
        if len(block) != 6:
            continue
        for k, (addr, event) in enumerate(zip((POS, TRIGGER, ACTUAL),
                ('write_registers', 'write_single_register', 'read_holding_registers'))):
            tx, rx = block[2*k:2*k+2]
            if (tx['source'], tx['value'], tx['event'], rx['source'], rx['event']) != (
                    'tx', str(addr), event, 'rx', event):
                raise ValueError('活动指令时序不完整')
            reply = json.loads(rx['aux'])
            if (k < 2 and reply.get('write_state') is not True) or (k == 2 and 'data' not in reply):
                raise ValueError('活动指令返回错误')
            dt = float(rx['unix_time']) - float(tx['unix_time'])
            if not 0 < dt < MAX_AGE:
                raise ValueError('活动指令耗时异常')
            delays[k].append(dt)
    if not delays[0]:
        raise ValueError('记录中缺少完整活动周期')
    return delays


def check(code, action):
    if code != 0:
        raise RuntimeError(f'{action}失败，SDK 返回 {code}')


class GripperBus:
    now = staticmethod(time.monotonic)

    def __init__(self, arm, make_params):
        self.arm = arm
        self.actual_params = make_params(1, ACTUAL, 1)
        self.target_params = make_params(1, POS, 1, 2)
        self.trigger_params = make_params(1, TRIGGER, 1)

    def read(self):
        code, value = self.arm.rm_read_holding_registers(self.actual_params)
        check(code, '读开度')
        return value

    def position(self, pos):
        check(self.arm.rm_write_registers(self.target_params, [0, 0, pos >> 8, pos & 255]), '写目标')

    def trigger(self):
        check(self.arm.rm_write_single_register(self.trigger_params, 1), '触发运动')


def check_exclusive(expected):
    def sockets(*args):
        return subprocess.check_output(['ss', '-H', *args], text=True).splitlines()
    if sockets('-ltn', 'sport = :8000') or len(sockets('-tn', 'state', 'established', 'dst', f'{IP}:{PORT}')) != expected:
        raise RuntimeError('请先正常退出示教服务及其他连接 ECO65 的程序，再独占测试')


@contextmanager
def connect():
    from Robotic_Arm import rm_robot_interface as rm
    check_exclusive(0)
    arm = rm.RoboticArm(rm.rm_thread_mode_e.RM_TRIPLE_MODE_E)
    if arm.rm_create_robot_arm(IP, PORT).id == -1:
        raise RuntimeError('连接 ECO65 失败')
    configured = False
    try:
        check_exclusive(1)
        code, state = arm.rm_get_current_arm_state()
        check(code, '查询机械臂状态')
        if any(int(e) for e in state['err']['err']):
            raise RuntimeError(f'控制器上报故障 {state["err"]}')
        code, voltage = arm.rm_get_tool_voltage()
        check(code, '查询末端供电')
        if voltage != 3:
            raise RuntimeError('末端供电读数与现场 24 V 配置不符')
        mode = arm.rm_get_tool_rs485_mode()
        check(mode['return_code'], '查询末端串口模式')
        if mode['mode'] == 0:
            check(arm.rm_set_modbus_mode(1, 115200, 2), '打开末端 Modbus 口')
            configured = True
            time.sleep(0.2)
        elif mode['mode'] != 1 or mode['baudrate'] != 115200:
            raise RuntimeError(f'末端已有其他串口配置 {mode}')
        params = rm.rm_peripheral_read_write_params_t
        for addr, value in [(0x0100, 1), (0x0104, 25), (0x0105, 40), (0x0106, 50), (0x0107, 50)]:
            code, actual = arm.rm_read_holding_registers(params(1, addr, 1))
            check(code, f'读取参数 {addr:#06x}')
            if actual != value:
                raise RuntimeError(f'现场参数 {addr:#06x} 期望 {value}，读到 {actual}')
        yield GripperBus(arm, params)
    finally:
        try:
            if configured:
                check(arm.rm_close_modbus_mode(1), '恢复原串口模式')
        finally:
            arm.rm_delete_robot_arm()


def live():
    if not sys.stdin.isatty():
        raise RuntimeError('请在现场交互终端运行')
    print('这是独立的夹爪自动对照测试。输入 A 或 B 会让实体夹爪运动。请放稳示教臂并松开扳机。')
    check_exclusive(0)
    print('请清空夹爪及周围空间，保持底盘和机械臂静止。每轮从全开用 3 秒到半开、停 1 秒、再用 3 秒全开。')
    path = Path.home() / ('grip_ab_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv')
    with path.open('x', newline='', encoding='utf-8', buffering=1) as f:
        log = csv.writer(f)
        log.writerow(['pass','event','start_s','end_s','raw_position'])
        print(f'记录位置 {path}')
        for label, burst in [('A', 1), ('B', 2)]:
            while True:
                answer = input(f'夹爪空载且周围已清空时，输入 {label} 并回车，夹爪将自动开合一轮。直接回车退出 > ').strip().upper()
                if not answer:
                    print(f'已退出，{label} 轮尚未开始。')
                    return
                if answer == label:
                    break
                print(f'当前等待 {label} 轮。')
            with connect() as bus:
                run_pass(bus, burst, emit=lambda *row: log.writerow((label, *row)))
            print(f'{label} 轮结束')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--live', action='store_true', help='现场交互式空夹测试')
    ap.add_argument('--trace', type=Path, default=Path(__file__).with_name('grip_timing_20261216_160910.csv'))
    args = ap.parse_args()
    try:
        if args.live:
            live()
        else:
            delays = trace_delays(args.trace)
            for burst in (1, 2):
                print(f'离线模拟，最多 {burst} 个目标后读取反馈')
                run_pass(ReplayBus(delays), burst)
    except (ValueError, RuntimeError, OSError, KeyboardInterrupt, EOFError) as exc:
        sys.exit(f'实验结束 {exc}')
