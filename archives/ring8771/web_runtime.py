"""Web status sampling, command receipts and click-triggered scene acquisition."""
import json
import threading
import time
import uuid


class StatusCache:
    def __init__(self, collect):
        self.collect = collect
        self.entry = (0., 0., None)
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name='web status')
        self.thread.start()

    def run(self):
        while not self.closed.is_set():
            began = time.monotonic()
            try:
                sample = self.collect()
                body = json.dumps(sample, ensure_ascii=False, allow_nan=False).encode()
                self.entry = (began, time.monotonic()-began, body)
            except Exception as exc:
                self.entry = (began, time.monotonic()-began, None)
                print('状态采集失败', str(exc), flush=True)
            self.closed.wait(.4)

    def close(self):
        self.closed.set()
        self.thread.join(timeout=2)


class Receipts:
    def __init__(self):
        self.lock = threading.Lock()
        self.records = {}

    def lookup(self, key):
        with self.lock:
            return self.records.get(key, (None, {'state':'unknown'}))[1]

    def execute(self, key, action, body, callback):
        if not isinstance(key,str) or str(uuid.UUID(key)) != key:
            raise ValueError('操作编号无效')
        signature = (action,json.dumps(body,sort_keys=True))
        with self.lock:
            if key in self.records:
                previous, receipt = self.records[key]
                if previous != signature:
                    raise ValueError('操作编号已用于另一请求')
                return receipt
            self.records[key] = signature, {'state':'pending','action':action}
        try:
            callback()
            receipt = {'state':'accepted','action':action}
        except Exception as exc:
            receipt = {'state':'failed','action':action,'error':str(exc)}
        with self.lock:
            self.records[key] = signature, receipt
        return receipt


def collect_for_plan(engine, mission, action, body):
    with engine.lock:
        if engine.mode != 'real':
            if action != 'goal':
                raise ValueError('请选择实车模式')
            mission.cancel('manual goal')
            engine.set_goal(body['goal'])
            return
        if engine.phase not in ('idle','arrived','stopped','planned','failed','fault','collecting','planning'):
            raise ValueError('请先停车，再重新采集规划坐标')
        if engine.driver.state.get('state') == 'armed':
            raise ValueError('请先停车并取消使能')
        goal = body['goal'] if action == 'goal' else None
        mission.cancel('准备本轮规划')
        mission.manual_stone = mission.manual_target = None
        engine.goal_region = None
        engine.stop('等待本轮车辆起点和石堆坐标',phase='collecting')
        engine.path = engine.goal = engine.controller = engine.stone_job = None
        since = time.monotonic()
        epoch = engine.epoch
        try:
            engine.localization.begin_plan(since)
            engine.vision.collection_start.value = since
        except Exception as exc:
            engine.phase,engine.reason = 'failed',str(exc)
            raise

    def wait_for_scene():
        while not engine.stop_event.wait(.12):
            with engine.lock:
                if engine.epoch != epoch or engine.phase != 'collecting':
                    return
                try:
                    scene = engine.vision.snapshot()
                    if scene.get('collection_start') != since:
                        engine.reason = '等待点击后拍摄的车辆和石堆画面'
                        continue
                    imu = engine.imu.snapshot()
                    if not imu.get('state_valid'):
                        engine.reason = imu.get('reason') or '正在采集车辆起点'
                        continue
                    if action != 'goal' and not scene.get('stones'):
                        engine.reason = '车辆起点已锁定，继续寻找有效石堆'
                        continue
                    if action == 'mission':
                        mission.prepare()
                    elif action == 'stone-goal':
                        engine.prepare_stone_task()
                    else:
                        engine.set_goal(goal)
                except Exception as exc:
                    engine.phase,engine.reason = 'failed',str(exc)
                return
    threading.Thread(target=wait_for_scene,daemon=True,name='plan scene acquisition').start()
