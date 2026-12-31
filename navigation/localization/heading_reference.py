"""Operator-confirmed WORLD +Y reference and live SPI heading display."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean
import threading
import time
from urllib.request import urlopen

from .contracts import wrap
from .imu_adapter import WIRE_ID, decode_radio
from .raw_stream import RawBatchClient


RAW_URL = 'http://127.0.0.1:8766/api/raw'
SIDES = ('front', 'rear')
PATTERN = 'imu_reference_spi_????????T??????Z.json'


def read_reference(path):
    reference = json.loads(path.read_text(encoding='utf-8'))
    boot = reference['boot_id']
    if type(boot) is not int or not 0 < boot <= 0xffffffff:
        raise ValueError('无效的 IMU 启动编号')
    # Old +Y capture tools named UART1 'front' and UART2 'rear'. Keep
    # each zero with the UART that measured it. Never rewrite saved files.
    ids = reference.get('imu_wire_ids', {'front': 1, 'rear': 2})
    if (not isinstance(ids, dict) or set(ids) != set(SIDES)
            or not all(type(i) is int for i in ids.values()) or set(ids.values()) != {1, 2}):
        raise ValueError('无效的 IMU 通道映射')
    by_id = {ids[side]: reference['sensor_reference'][side] for side in SIDES}
    reference['sensor_reference'] = {side: by_id[WIRE_ID[side]] for side in SIDES}
    reference['imu_wire_ids'] = dict(WIRE_ID)
    baselines = [reference['sensor_reference'][side]['raw_yaw_deg'] for side in SIDES]
    if not all(type(value) in (float, int) and math.isfinite(value) and abs(value) <= 180
               for value in baselines):
        raise ValueError('无效的原始航向基准')
    if (reference['front_world_heading_deg'], reference['rear_world_heading_deg'],
            reference['articulation_reference_deg']) != (90, 90, 0):
        raise ValueError('基准文件不是 WORLD +Y 直行基准')
    return reference


def calibrated_yaw(reference, sample):
    if sample.boot_id != reference['boot_id']:
        raise ValueError('IMU 启动编号已变化，请重新标定')
    side = sample.sensor
    raw = sample.euler_sensor_rad[2]
    if not math.isfinite(raw):
        raise ValueError('IMU 航向数据无效')
    # Installed sensor yaw increases clockwise, WORLD heading counterclockwise.
    zero = math.radians(reference['sensor_reference'][side]['raw_yaw_deg'])
    return wrap(math.radians(reference[f'{side}_world_heading_deg']) - (raw - zero))


class HeadingReferenceView:
    """Calibrated WORLD headings shared by the display and navigation start pose."""

    def __init__(self, max_age_s, directory=None):
        self.directory = Path.home() if directory is None else directory
        self.max_age_s = max_age_s
        self.lock = threading.Lock()
        self.latest = {}
        self.signature = None
        self.reference = None
        self.client = RawBatchClient(RAW_URL, self.receive, self.discontinuity, 0.)

    def receive(self, sample):
        with self.lock:
            old = self.latest.get(sample.sensor)
            if old is None or old.host_received_monotonic_s < sample.host_received_monotonic_s:
                self.latest[sample.sensor] = sample

    def discontinuity(self, _reason):
        with self.lock:
            self.latest.clear()

    def start(self):
        self.client.start()

    def close(self):
        self.client.close()

    def saved(self):
        with self.lock:
            path = max(self.directory.glob(PATTERN), default=None)
            if path is None:
                raise FileNotFoundError('等待 WORLD +Y 航向标定')
            stat = path.stat()
            signature = (path, stat.st_mtime_ns, stat.st_size)
            if self.signature != signature:
                self.reference = read_reference(path)
                self.signature = signature
            return self.reference

    def snapshot(self, now=None):
        try:
            reference = self.saved()
        except FileNotFoundError:
            return {'state': 'waiting_reference', 'reason': '等待 WORLD +Y 航向标定'}
        except (OSError, ValueError, KeyError, TypeError):
            return {'state': 'invalid_reference', 'reason': '航向基准文件无效，请重新标定'}
        with self.lock:
            result = {'saved_reference_deg': [90, 90, 0], 'captured_utc': reference.get('captured_utc')}
            now = time.monotonic() if now is None else now
            pair = [self.latest.get(side) for side in SIDES]
            if any(sample is None or not 0 <= now - sample.host_received_monotonic_s <= self.max_age_s
                   for sample in pair):
                return dict(result, state='waiting_imu', reason='等待新鲜的前后 IMU 数据')
            if any(sample.boot_id != reference['boot_id'] for sample in pair):
                return dict(result, state='recalibrate', reason='IMU 启动编号已变化，请重新标定')

            try:
                front, rear = [calibrated_yaw(reference, sample) for sample in pair]
            except ValueError as error:
                return dict(result, state='waiting_imu', reason=str(error))
            return dict(result, state='ready', front_deg=math.degrees(front),
                        rear_deg=math.degrees(rear), articulation_deg=math.degrees(wrap(front - rear)))


def read_batch(cursor):
    with urlopen(f'{RAW_URL}?after={cursor}', timeout=2.) as response:
        data = json.load(response)
    if data.get('origin') != 'live_spi_telemetry' or data.get('clock') != 'receiver_monotonic':
        raise ValueError('原始 IMU 数据来源或时钟不匹配')
    return data


def capture_reference():
    first = read_batch(2**31 - 1)
    cursor, session = first['latest_cursor'], first['session']
    samples = {side: {} for side in SIDES}
    start = time.monotonic()
    print('正在采集双 IMU 航向，请保持车辆沿 WORLD +Y 静止 12 秒。', flush=True)
    while time.monotonic() - start < 12.:
        data = read_batch(cursor)
        if data['session'] != session or data['overflow']:
            raise ValueError('接收会话变化或样本溢出，请重新标定')
        for row in data['packets']:
            cursor = row['cursor']
            stamp = row['received_monotonic_s']
            if stamp >= start:
                sample = decode_radio(bytes.fromhex(row['payload_hex']), stamp)
                samples[sample.sensor][(sample.boot_id, sample.sequence)] = sample
        time.sleep(.15)

    boots = {sample.boot_id for group in samples.values() for sample in group.values()}
    if len(boots) != 1:
        raise ValueError('未收到同一 STM32 启动会话的双 IMU 数据')
    baseline = {}
    for side, rows in samples.items():
        group = list(rows.values())
        if len(group) < 8 or group[-1].host_received_monotonic_s - group[0].host_received_monotonic_s < 8:
            raise ValueError(f'{side} IMU 的新样本不足')
        angles = [sample.euler_sensor_rad[2] for sample in group]
        average = math.atan2(mean(map(math.sin, angles)), mean(map(math.cos, angles)))
        if max(abs(wrap(angle - average)) for angle in angles) > math.radians(1):
            raise ValueError(f'{side} IMU 航向波动超过 1°，请静止后重试')
        baseline[side] = {'samples': len(group), 'raw_yaw_deg': math.degrees(average)}
    now = datetime.now(timezone.utc)
    value = dict(captured_utc=now.isoformat(), boot_id=boots.pop(),
                 front_world_heading_deg=90., rear_world_heading_deg=90.,
                 articulation_reference_deg=0., sensor_reference=baseline, imu_wire_ids=dict(WIRE_ID))
    path = Path.home() / now.strftime('imu_reference_spi_%Y%m%dT%H%M%SZ.json')
    temp = path.with_suffix('.tmp')
    with temp.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    temp.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-y-plus', action='store_true',
                        help='确认车辆沿 WORLD +Y、前后对齐并保持静止')
    if not parser.parse_args().confirm_y_plus:
        parser.error('摆正并静止后加 --confirm-y-plus 执行')
    try:
        path = capture_reference()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'航向基准未保存：{error}\n')
    print(f'已保存并可由导航页面自动加载：{path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

