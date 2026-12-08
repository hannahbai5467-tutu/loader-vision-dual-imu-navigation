"""Read-only two-motion check of the IMU406 mounting axes on the loader."""
import argparse
import math
import statistics
import time

from localization.heading_reference import SIDES, read_batch
from localization.imu_adapter import decode_radio


def collect(seconds, *, diagnostics_only=False):
    first = read_batch(2**63 - 1)
    cursor = first['latest_cursor']
    start = time.monotonic()
    rows = {side: [] for side in SIDES}
    end = start + seconds
    while time.monotonic() < end:
        time.sleep(min(.08, max(0., end-time.monotonic())))
        batch = read_batch(cursor)
        if batch['session'] != first['session'] or batch['overflow']:
            raise ValueError('接收服务发生切换或丢失缓存，请重新测试')
        for entry in batch['packets']:
            cursor = entry['cursor']
            sample = decode_radio(bytes.fromhex(entry['payload_hex']), entry['received_monotonic_s'])
            if start <= sample.host_received_monotonic_s <= end:
                rows[sample.sensor].append(sample)
    short = []
    for side, group in rows.items():
        stamps = [s.host_received_monotonic_s for s in group]
        span = stamps[-1] - stamps[0] if stamps else 0.
        last = f'{end-stamps[-1]:.2f}s' if stamps else '窗口内无包'
        gaps = [b-a for a,b in zip(stamps,stamps[1:])]
        gap = f'{max(gaps):.2f}s' if gaps else '—'
        label = 'A10 前' if side == 'front' else 'A3 后'
        print(f'{label}：{len(stamps)} 包，{len(stamps)/seconds:.1f} Hz，覆盖 {span:.2f}s，'
              f'距窗口末尾 {last}，最大包间隔 {gap}', flush=True)
        if len(stamps) < 2 or span < seconds * .8:
            short.append(label)
    print(f"该窗口接收服务新增坏包：{batch['bad_packets']-first['bad_packets']}", flush=True)
    if diagnostics_only:
        return rows
    if short:
        raise ValueError('、'.join(short) + f' 有效数据覆盖不足 {seconds*.8:.1f}s，未计算安装轴向')
    if len({s.boot_id for group in rows.values() for s in group}) != 1:
        raise ValueError('两路数据不属于同一次 STM32 启动')
    return rows


def integrated_degrees(group, bias):
    total = [0., 0., 0.]
    for prev, cur in zip(group, group[1:]):
        dt = ((cur.mcu_uart_rx_time_us - prev.mcu_uart_rx_time_us) % 2**32) / 1e6
        step = (cur.sequence - prev.sequence) % 65536
        if not 0 < dt < .16 or not 0 < step < 5:
            raise ValueError(f'序号 {prev.sequence} → {cur.sequence}（步长 {step}），'
                             f'STM32 采样间隔 {dt*1000:.2f} ms；要求步长 1～4、间隔大于 0 且小于 160 ms')
        for j in range(3):
            rate = (prev.gyro_sensor_rad_s[j] + cur.gyro_sensor_rad_s[j]) * .5 - bias[j]
            total[j] += math.degrees(rate * dt)
    return total


def unit(vector):
    magnitude = math.hypot(*vector)
    return [v/magnitude for v in vector]


def cross(a, b):
    return [a[(i+1)%3]*b[(i+2)%3] - a[(i+2)%3]*b[(i+1)%3] for i in range(3)]


def frame_axes(pitch_up, yaw_left):
    # In a forward-left-up body frame, nose-up is about -Y and left turn is +Z.
    for label, motion in [('抬头', pitch_up), ('左转', yaw_left)]:
        if math.hypot(*motion) < 5:
            raise ValueError(f'{label}动作不足 5°')
    left = unit([-v for v in pitch_up])
    up = unit(yaw_left)
    cosine = sum(a*b for a,b in zip(left,up))
    angle = math.degrees(math.acos(max(-1., min(1., cosine))))
    print(f'车左轴与车上轴的实测夹角 {angle:.1f}°（理想为 90°）')
    if abs(angle-90) > 15:
        raise ValueError('两次动作轴偏离直角超过 15°，请保持整车摆直，分别绕单一车体轴转动')
    forward = unit(cross(left,up))
    return [forward, cross(up,forward), up]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnose', action='store_true', help='只测 10 秒到包情况，无需移动车辆')
    if parser.parse_args().diagnose:
        collect(10, diagnostics_only=True)
        return
    input('保持车辆静止、前后架摆直，按回车采静止数据 3 秒：')
    still = collect(3)
    biases = {side: [statistics.mean(s.gyro_sensor_rad_s[j] for s in still[side])
                     for j in range(3)] for side in SIDES}
    moves = []
    for action, prompt in [('抬头', '缓慢抬起整车车头约 10°，保持到结束'),
                           ('左转', '从上向下看，将前后摆直的整车水平向左转约 20°，保持到结束')]:
        while True:
            input('先将车辆放平并静止。按回车后，' + prompt + '（5 秒窗口）：')
            samples = collect(5)
            print('采集结束，可以放回。', flush=True)
            angles = {}
            for side in SIDES:
                if samples[side][0].boot_id != still[side][0].boot_id:
                    raise ValueError('动作之间 STM32 已重启，请重新测试')
                try:
                    angles[side] = integrated_degrees(samples[side], biases[side])
                except ValueError as error:
                    sensor = '前 A10' if side == 'front' else '后 A3'
                    print(f'{action} / {sensor}：{error}', flush=True)
            if len(angles) == len(SIDES):
                moves.append(angles)
                break
            print(f'请只重做【{action}】，之前通过的步骤已保留。按 Ctrl+C 可退出。', flush=True)
    failures = []
    for side in SIDES:
        try:
            pitch, yaw = [m[side] for m in moves]
            print(side,'抬头/左转的原始三轴积分 (°)',[round(v,1) for v in pitch],[round(v,1) for v in yaw])
            axes = frame_axes(pitch,yaw)
            print(side, '候选安装矩阵（行依次为车头、车左、车上，仅显示）：')
            for row in axes:
                print([round(v,8) for v in row])
        except ValueError as error:
            failures.append(f'{side}：{error}')
    if failures:
        raise ValueError('；'.join(failures))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
