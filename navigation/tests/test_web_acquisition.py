import json
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

from web_runtime import Receipts, StatusCache, collect_for_plan


class WebAcquisitionTests(unittest.TestCase):
    def test_cached_reads_do_not_repeat_collection(self):
        ready = threading.Event()
        def collect():
            ready.set()
            return {'sample':42}
        source = Mock(side_effect=collect)
        cache = StatusCache(source)
        try:
            self.assertTrue(ready.wait(1))
            for _ in range(50):
                if cache.entry[2]:
                    break
                time.sleep(.002)
            for _ in range(12):
                self.assertEqual(json.loads(cache.entry[2]),{'sample':42})
            source.assert_called_once()
        finally:
            cache.close()

    def test_duplicate_commands_have_one_effect_and_recoverable_receipt(self):
        key = str(uuid.uuid4())
        receipts = Receipts()
        entered, release = threading.Event(), threading.Event()
        def dispatch():
            entered.set()
            release.wait(2)
        once = Mock(side_effect=dispatch)
        with ThreadPoolExecutor(1) as executor:
            first = executor.submit(receipts.execute,key,'start',{},once)
            self.assertTrue(entered.wait(1))
            self.assertEqual(receipts.execute(key,'start',{},once)['state'],'pending')
            release.set()
            self.assertEqual(first.result()['state'],'accepted')
        self.assertEqual(receipts.execute(key,'start',{},once),receipts.lookup(key))
        with self.assertRaises(ValueError):
            receipts.execute(key,'mission',{},once)
        once.assert_called_once()

    def test_plan_waits_for_current_round_and_stop_invalidates_pending_plan(self):
        e = Mock(mode='real',phase='idle',epoch=0)
        e.lock=threading.RLock()
        e.driver.state={'state':'ready'}
        e.stop_event=threading.Event()
        e.vision.collection_start=SimpleNamespace(value=0.)
        def stop(reason,phase):
            e.phase,e.epoch=phase,e.epoch+1
        e.stop.side_effect=stop
        e.vision.snapshot.return_value={'collection_start':-1,'stones':[1]}
        e.imu.snapshot.return_value={'state_valid':True}
        done=threading.Event()
        e.prepare_stone_task.side_effect=done.set
        try:
            collect_for_plan(e,Mock(),'stone-goal',{})
            self.assertFalse(done.wait(.17))
            first=e.vision.collection_start.value
            e.vision.snapshot.return_value={'collection_start':first,'stones':[]}
            self.assertFalse(done.wait(.17))
            e.vision.snapshot.return_value={'collection_start':first,'stones':[1]}
            self.assertTrue(done.wait(1))
            e.prepare_stone_task.assert_called_once()
            done.clear()
            collect_for_plan(e,Mock(),'stone-goal',{})
            self.assertGreater(e.vision.collection_start.value,first)
            stop('取消','stopped')
            e.vision.snapshot.return_value={'collection_start':e.vision.collection_start.value,'stones':[1]}
            self.assertFalse(done.wait(.2))
        finally:
            e.stop_event.set()
