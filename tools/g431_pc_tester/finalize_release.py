"""Validate the built EXE and copy the requested delivery to E:\\rob\\烧录."""
from pathlib import Path
import hashlib
import json
import shutil
import struct
import zipfile

root=Path(__file__).resolve().parent
exe=root/'dist/G431_MCP4728_Tester.exe'
result=json.loads((root/'tests/ui_exe_result.json').read_text(encoding='utf-8'))
assert result['passed'] and not result['real_port_opened'], 'Packaged GUI test must pass offline'
data=exe.read_bytes()
assert data[:2]==b'MZ'
pe=struct.unpack_from('<I',data,0x3C)[0]
assert data[pe:pe+4]==b'PE\0\0'
assert struct.unpack_from('<H',data,pe+4)[0]==0x8664, 'Expected x64 executable'
assert struct.unpack_from('<H',data,pe+24+68)[0]==2, 'Expected windowed GUI subsystem'
sha=hashlib.sha256(data).hexdigest()
report=f'''# G431四路测试程序验证记录

日期：2026-11-10，北京时间。

- 应用版本：1.0；适配G431_MCP4728_Test固件的四轴文本协议。
- 构建：Python 3.13.9（Anaconda），PyInstaller 6.20.0，pyserial 3.5，Tk 8.6。
- 发布文件：G431_MCP4728_Tester.exe，Windows x64 GUI单文件，{len(data):,}字节。
- EXE SHA256：`{sha}`。
- 17项离线协议/串口线程测试通过，未访问真实串口。
- 实际打包EXE的应用自检通过：窗口启动、模拟连接中位确认、ARM、四轴SET及应答、回中、STOP取消使能、退出。
- 自检窗口：{result['geometry']}；4个轴控件、4个电压条；关键控件边界检查通过。
- 应答测试采用显式离线模拟端口，`real_port_opened=false`。
- 电压预测采用固件相同的整数映射，名义0/1600/3300mV；界面不把预测值当成实测。
- 连接时不自动使能；使能前回中；ACK超时、MCU故障、UI心跳中断和关闭连接时请求STOP；重连不续发旧动作。
- Windows截图检查服务返回native pipe unavailable，未完成截图视觉核对。控件尺寸和操作流程由应用自身的Tk集成自检验证。
- 本次未连接目标板，未实车测试；没有改变之前已经烧录的固件。

原始自检记录：源码包的`tests/ui_exe_result.json`。
'''
(root/'验证记录.md').write_text(report,encoding='utf-8')
manifest={'executable':exe.name,'bytes':len(data),'sha256':sha,'unit_tests':17,
          'packaged_gui_smoke_test':result,'hardware_tested':False}
(root/'verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
archive=root/'dist/G431测试程序_源码.zip'
include=[root/n for n in ['app.py','protocol.py','transport.py','build_exe.ps1',
    'G431_MCP4728_Tester.spec','requirements.txt','使用说明.md','验证记录.md','verification.json']]
include += [p for p in (root/'tests').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in include: z.write(p,Path('g431_pc_tester')/p.relative_to(root))
with zipfile.ZipFile(archive) as z: assert z.testzip() is None

destination=Path('E:/rob/烧录')
assert destination.resolve()==Path('E:/rob/烧录').resolve()
destination.mkdir(parents=True,exist_ok=True)
copies={exe:'G431_MCP4728_Tester.exe',root/'使用说明.md':'G431测试程序_使用说明.md',
        root/'验证记录.md':'G431测试程序_验证记录.md',archive:'G431测试程序_源码.zip'}
for src,name in copies.items():
    dst=destination/name
    if dst.exists() and dst.read_bytes()!=src.read_bytes():
        raise FileExistsError(f'Preserving a different existing file: {dst}')
    shutil.copy2(src,dst)
    assert hashlib.sha256(dst.read_bytes()).digest()==hashlib.sha256(src.read_bytes()).digest()
    print(dst, dst.stat().st_size)
print('Release copied and hashes verified.')
