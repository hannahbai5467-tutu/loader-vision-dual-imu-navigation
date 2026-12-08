import time
import unittest
from core import Driver
from transport import DemoPort


class ReplyPort(DemoPort):
    reply_mode = 'normal'

    def write(self, data):
        result = super().write(data)
        if self.reply_mode == 'no_stop_ack' and data == b'STOP\n':
            self.rx.clear()
        if data == b'STATUS\n' and self.reply_mode == 'bad_status':
            self.rx[:] = b'DISARMED OUTPUT=WRITTEN CODE=1986,1986,1986,1986 I2C_ERR=1\r\n'
        return result


class ResetTests(unittest.TestCase):
    def setUp(self):
        self.port = ReplyPort()
        self.driver = Driver()
        self.driver.connect('fixture', factory=lambda: self.port)
        self.addCleanup(self.driver.close)
        self.wait(lambda: self.driver.state.get('state') == 'ready')
        self.driver.worker.messages.put(('reset', Driver.OUTPUT_TIMEOUT))
        self.driver.poll()
        self.port.history.clear()

    def wait(self, predicate):
        end = time.monotonic() + 2
        while time.monotonic() < end:
            self.driver.poll()
            if predicate():
                return
            time.sleep(.01)
        self.fail('did not reach expected driver state')

    def test_fresh_confirmation_only_and_no_arm(self):
        self.driver.request_neutral_reset('fixture')
        self.driver.request_neutral_reset('fixture')
        self.assertEqual(self.driver.first_fault, Driver.OUTPUT_TIMEOUT)
        self.wait(lambda: not self.driver.reset_pending)
        self.assertIsNone(self.driver.first_fault)
        self.assertEqual(self.port.history.count(b'STOP\n'), 1)
        self.assertIn(b'STATUS\n', self.port.history)
        self.assertTrue(all(v in (b'STOP\n', b'STATUS\n') for v in self.port.history))

    def test_previous_ready_cannot_satisfy_new_stop(self):
        self.port.reply_mode = 'no_stop_ack'
        self.driver.request_neutral_reset('fixture')
        self.wait(lambda: not self.driver.reset_pending)
        self.assertIsNotNone(self.driver.first_fault)

    def test_dac_error_during_confirmation(self):
        self.port.reply_mode = 'bad_status'
        self.driver.request_neutral_reset('fixture')
        self.wait(lambda: not self.driver.reset_pending)
        self.assertIsNotNone(self.driver.first_fault)
        self.assertFalse(self.driver.can_reset_timeout())

    def test_unrelated_fault_is_preserved(self):
        self.driver.worker.messages.put(('reset', 'MCU / DAC故障，请检查接线'))
        with self.assertRaises(ValueError):
            self.driver.request_neutral_reset('fixture')
        self.assertFalse(self.driver.reset_pending)
        self.assertNotIn(b'STOP\n', self.port.history)
