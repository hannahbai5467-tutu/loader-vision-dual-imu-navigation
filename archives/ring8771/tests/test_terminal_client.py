import unittest
from unittest.mock import patch
from terminal_test import Session,shell,summary

class Fake:
    def __init__(self):self.calls=[]
    def request(self,action,body=None):self.calls.append((action,body));return {'navigation':{},'mission':{}}

class TerminalTests(unittest.TestCase):
    def test_readonly_shell_exit_never_stops_other_task(self):
        c=Fake()
        with patch('builtins.input',side_effect=['status','quit']),patch('builtins.print'):shell(c)
        self.assertEqual(c.calls,[('status',None)])
    def test_started_session_stops_on_exit(self):
        c=Fake()
        with patch('builtins.input',side_effect=['start','quit']),patch('builtins.print'):shell(c)
        self.assertEqual(c.calls[0],('start',{}));self.assertEqual(c.calls[-1],('stop',{}))
    def test_failed_start_does_not_own_control(self):
        c=Fake();s=Session(c)
        with patch.object(c,'request',side_effect=RuntimeError('not ready')):
            with self.assertRaises(RuntimeError):s.start()
        self.assertFalse(s.owns);s.stop();self.assertEqual(c.calls,[])
    def test_status_shows_home(self):
        self.assertEqual(summary({'mission':{'state':'RETURN_HOME','return_goal':[1,2,.3]}})['return_goal'],[1,2,.3])

if __name__=='__main__':unittest.main()
