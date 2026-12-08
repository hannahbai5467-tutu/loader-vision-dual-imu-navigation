"""Offline contract inspection, without opening a camera, serial port or GPIO."""
import argparse,json
from dataclasses import asdict
from pathlib import Path
from .imu_adapter import decode_radio


def pending(value,path=''):
    if value is None:return [path]
    if isinstance(value,dict):
        return [p for k,v in value.items() for p in pending(v,f'{path}.{k}' if path else k)]
    return []


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config/localization_framework.json')
    parser.add_argument('--decode-jsonl',type=Path,help='Rows: wire_hex, host_received_monotonic_s')
    parser.add_argument('--output',type=Path,help='New output file; existing files are not overwritten')
    args=parser.parse_args(argv)
    if args.decode_jsonl is None:
        config=json.loads(args.config.read_text(encoding='utf-8'))
        print(json.dumps({'stage':config['stage'],'target_position_source':config['target_position_source'],
                          'unconfigured':pending(config),'eskf_implemented':True,
                          'existing_stop_policy_changed':False},ensure_ascii=False,indent=2))
        return 0
    if args.output is None:parser.error('--decode-jsonl requires --output')
    accepted=rejected=0
    with args.decode_jsonl.open(encoding='utf-8') as src,args.output.open('x',encoding='utf-8') as dst:
        for line_number,line in enumerate(src,1):
            if not line.strip():continue
            try:
                row=json.loads(line)
                value=asdict(decode_radio(bytes.fromhex(row['wire_hex']),row['host_received_monotonic_s']))
                value={'line':line_number,'decoded':value,'is_position_estimate':False}
                accepted+=1
            except (ValueError,KeyError,TypeError) as error:
                value={'line':line_number,'error':str(error)};rejected+=1
            dst.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'accepted':accepted,'rejected':rejected,'output':str(args.output)}))
    return 0 if not rejected else 1


if __name__=='__main__':raise SystemExit(main())
