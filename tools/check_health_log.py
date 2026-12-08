"""Validate recorded telemetry without opening hardware."""
import argparse
import json
from pathlib import Path

REQUIRED = {'timestamp_utc', 'monotonic_s', 'sample_interval_s', 'sample_window_s',
            'system_cpu_pct', 'navigation_cpu_pct', 'vision_cpu_pct', 'navigation_pid',
            'vision_pid', 'cpu_temp_c', 'arm_clock_hz', 'cpu_policy_freq_khz',
            'throttled_flags', 'cpu_throttled', 'undervoltage'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.path.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows = [row for row in rows if row.get('event') == 'system_health']
    if not rows:
        raise SystemExit('No system_health events found')
    for index, row in enumerate(rows):
        missing = REQUIRED - row.keys()
        if missing:
            raise SystemExit(f'Event {index} missing fields: {sorted(missing)}')
    gaps = [b['monotonic_s'] - a['monotonic_s'] for a, b in zip(rows, rows[1:])]
    print(json.dumps({'events': len(rows), 'intervals_s': gaps, 'fields_present': True}, indent=2))

if __name__ == '__main__':
    main()
