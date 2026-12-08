import os, json, hashlib, shutil, time, subprocess, tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
root=Path.home()/'projects/loader-vision-xy-single-frame'
stage=Path(tempfile.mkdtemp(prefix='scoop-arrival-'))
os.chdir(stage)
unit='loader-navigation-8771.service'; base='http://127.0.0.1:8771'
def status():
    key=json.loads((root/'runtime.json').read_text())['key']
    with urlopen(Request(base+'/api/status',headers={'X-Control-Key':key}),timeout=4) as resp:
        return json.load(resp)
def ctl(action):
    subprocess.run(['systemctl','--user',action,unit],check=True,timeout=45)
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def replace(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f: tmp=Path(f.name)
    try:
        shutil.copy2(src,tmp)
        tmp.replace(dst)
    finally: tmp.unlink(missing_ok=True)

import sys, zipfile, base64
from io import BytesIO
bundle=base64.b64decode(PAYLOAD)
assert hashlib.sha256(bundle).hexdigest()=='a81688af52173c768a37dc07efcf204e7b553bdfe29f0d082deb70e124da41c8'
archive=zipfile.ZipFile(BytesIO(bundle))
manifest=json.loads(archive.read('manifest.json'))
original=root/'backups/before_stage1_scoop147_20261202T141703Z'
def verify_live():
    for name,entry in manifest.items():
        src=root/name
        assert (digest(src) if src.exists() else None)==entry['current'],name
verify_live()
shutil.copy2(root/'scoop_model.json',stage/'scoop_model.json')
for src in root.glob('*.py'): shutil.copy2(src,stage/src.name)
for dirname in ['artic_nav','config','localization','tests','g431']:
    shutil.copytree(root/dirname,stage/dirname,ignore=shutil.ignore_patterns('__pycache__'))
for name,entry in manifest.items():
    if entry['base']: assert digest(original/name)==entry['base'],name
    data=archive.read(name) if 'new' in entry else (original/name).read_bytes()
    (stage/name).write_bytes(data)
    assert digest(stage/name)==entry.get('new',entry['base']),name
(stage/'manifest.json').write_bytes(archive.read('manifest.json'))
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join(map(str,[stage,stage/'tests',stage/'g431','/usr/lib/python3/dist-packages'])))
print('STAGED',stage,flush=True)
with (stage/'tests-final.log').open('w') as output:
    t=subprocess.run([sys.executable,'-m','unittest','test_serial_resume','test_control_scheduling','test_scoop_ring','test_controller_reset','test_scoop_correction','test_scoop_arrival','test_goal_region','test_p3_mission','test_manual_stages','test_stone_task'],stdout=output,stderr=subprocess.STDOUT,env=env)
print((stage/'tests-final.log').read_text()[-4000:],flush=True)
t.check_returncode()
verify_live()
s=status(); n=s['navigation']
assert n['controller']['state'] in ('ready','disconnected','fault') and not any(n['axes']) and not any(n['command']) and n['phase'] in ('planned','idle','stopped','arrived','fault','failed','done','completed'),(n['phase'],n['controller']['state'])
assert s['mission']['state'] in ('IDLE','CANCELLED','DONE','PAUSED') or (n['phase']=='planned' and s['mission'].get('authorized') is False),s['mission']['state']
assert 'OK' in (stage/'tests-final.log').read_text().splitlines(),'test run not complete'
backup=root/'backups'/('before_automatic_serial_resume_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
backup.mkdir()
for name in manifest:
    (backup/name).parent.mkdir(exist_ok=True,parents=True)
    if (root/name).exists(): shutil.copy2(root/name,backup/name)
shutil.copy2(stage/'manifest.json',backup/'manifest.json')
ctl('stop')
try:
    for name in manifest: replace(stage/name,root/name)
    ctl('start')
    deadline=time.monotonic()+55
    while time.monotonic()<deadline:
        try:
            s=status(); nav=s['navigation']
            assert 'can_reset_timeout' in nav and nav['output']!=n['output']
            assert not any(nav['axes']) and not any(nav['command'])
            with urlopen(base+'/',timeout=3) as resp: page=resp.read()
            assert hashlib.sha256(page).hexdigest()==digest(root/'page.html')
            break
        except Exception as err:
            last=repr(err); time.sleep(.5)
    else: raise RuntimeError(last)
    for name,entry in manifest.items(): assert digest(root/name)==entry.get('new',entry['base'])
except BaseException:
    ctl('stop')
    for name in manifest:
        if (backup/name).exists(): replace(backup/name,root/name)
        else: (root/name).unlink(missing_ok=True)
    ctl('start')
    print('ROLLED_BACK',backup); raise
print('DEPLOYED',backup.name,nav['output'],nav['mode'],nav['phase'],nav['controller']['state'],nav['axes'],flush=True)
shutil.copy2(stage/'tests-final.log',backup/'tests-final.log')
log=Path(nav['output'])/'timing.jsonl'
if not log.is_absolute(): log=root/log
if not log.exists(): log=root/'runs'/Path(nav['output']).name/'navigation/timing.jsonl'
for attempt in range(18):
    samples=[json.loads(l) for l in log.read_text().splitlines() if 'system_health' in l] if log.exists() else []
    if len(samples)>=2: break
    time.sleep(1)
print('HEALTH',log,len(samples),flush=True)
