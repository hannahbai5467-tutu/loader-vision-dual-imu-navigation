import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('radio_under_test', Path(__file__).resolve().parents[1]/'localization/spi_radio.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class Spi:
    def __init__(self):
        self.regs={0x17:[0x11]};self.payload_reads=0
    def xfer2(self, data):
        command=data[0]
        if command==0x61:
            self.payload_reads+=1
            return [14]+list(range(len(data)-1))
        if command & 0xe0 == 0x20:
            self.regs[command & 31]=list(data[1:])
        if command<32:
            return [14]+self.regs.get(command,[0]*(len(data)-1))[:len(data)-1]
        return [14]+[0]*(len(data)-1)

class RadioHealthTests(unittest.TestCase):
    def setUp(self):
        self.spi=Spi();self.radio=module.Radio(self.spi,lambda value:None)
        with patch.object(module.time,'sleep'):
            self.radio.configure(60,bytes.fromhex('3443101001'),'250k')

    def test_disconnected_spi_cannot_generate_fake_packets(self):
        for fifo in [0,255,0x13,0x91]:
            self.spi.regs[23]=[fifo]
            with self.assertRaisesRegex(RuntimeError,'FIFO_STATUS'):
                self.radio.read_payload()
        self.assertEqual(self.spi.payload_reads,0)

    def test_power_on_defaults_are_detected_even_with_empty_fifo(self):
        self.assertIsNone(self.radio.read_payload())
        self.spi.regs[0]=[8]
        self.radio._next_health_check=0
        with self.assertRaisesRegex(RuntimeError,'configuration lost'):
            self.radio.read_payload()
        self.assertEqual(self.spi.payload_reads,0)

    def test_changed_address_is_detected(self):
        self.spi.regs[10]=[0xe7]*5
        with self.assertRaisesRegex(RuntimeError,'address changed'):
            self.radio.read_payload()

    def test_valid_empty_pending_and_full_fifo(self):
        self.assertIsNone(self.radio.read_payload())
        for fifo in [0x10,0x12]:
            self.spi.regs[23]=[fifo]
            self.assertEqual(self.radio.read_payload(),bytes(range(32)))
        self.assertEqual(self.spi.payload_reads,2)

if __name__=='__main__':unittest.main()
