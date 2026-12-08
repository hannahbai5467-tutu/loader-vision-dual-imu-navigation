"""Reverse voltage contract checked through actual wire/DAC mapping, no hardware."""
import copy
import json
import unittest
import numpy as np
from core import ROOT,axes_from_command
from protocol import target_voltage,physical_codes,set_frame

SETTINGS=json.loads((ROOT/'config/live.json').read_text(encoding='utf-8'))


class ReverseVoltageTests(unittest.TestCase):
    def test_all_nonzero_reverse_demands_stay_in_band(self):
        strengths=[1e-12]+list(np.linspace(.001,1,1001))
        previous=0
        for strength in strengths:
            axes=axes_from_command([-strength,0],SETTINGS)
            voltage=target_voltage(0,axes[0])
            self.assertTrue(1.8<=voltage<=2.0,(strength,axes,voltage))
            self.assertGreaterEqual(voltage,previous)
            self.assertEqual(axes[1:],(0,0,0))
            self.assertEqual(physical_codes(axes)[0]*3.3/4096,voltage)
            self.assertEqual(int(set_frame(axes).split()[1]),axes[0])
            previous=voltage

    def test_zero_is_neutral_and_forward_is_one_volt(self):
        self.assertEqual(axes_from_command([0,0],SETTINGS),(0,0,0,0))
        self.assertAlmostEqual(target_voltage(0,0),1.6,delta=3.3/4096)
        for strength in (1e-12,.01,.5,1):
            axes=axes_from_command([strength,0],SETTINGS)
            self.assertEqual(axes,(375,0,0,0))
            self.assertAlmostEqual(target_voltage(0,axes[0]),1.0,delta=3.3/4096)

    def test_recorded_reverse_demands_and_endpoints(self):
        for axis in (-97,-93,-72,-55):
            voltage=target_voltage(0,axes_from_command([axis/97.,0],SETTINGS)[0])
            self.assertTrue(1.8<=voltage<=2.0)
        lo=target_voltage(0,axes_from_command([-1e-12,0],SETTINGS)[0])
        hi=target_voltage(0,axes_from_command([-1,0],SETTINGS)[0])
        self.assertAlmostEqual(lo,1.8,delta=.002)
        self.assertAlmostEqual(hi,2.0,delta=.002)

    def test_invalid_range_rejected(self):
        for bounds in ([2,1.8],[1.5,2],[1.8,4],[float('nan'),2]):
            config=copy.deepcopy(SETTINGS);config['drive_voltage']['reverse_v']=bounds
            with self.assertRaises(ValueError):axes_from_command([-.5,0],config)
