from pathlib import Path
import hashlib,json,struct,xml.etree.ElementTree as E,zipfile,shutil
r=Path(__file__).resolve().parent
f=r/'firmware';hexf=f/'G431_USB_CDC_Integrated.hex'
memory={};upper=0;eof=False
for line in hexf.read_text().splitlines():
    rec=bytes.fromhex(line[1:]);assert line.startswith(':') and sum(rec)%256==0 and len(rec)==rec[0]+5
    length,addr,kind=rec[0],int.from_bytes(rec[1:3],'big'),rec[3];data=rec[4:4+length]
    if kind==0:
        for i,b in enumerate(data):
            a=upper+addr+i;assert 0x08000000<=a<0x08020000;memory[a]=b
    elif kind==4:upper=int.from_bytes(data,'big')<<16
    elif kind==1:eof=True
    else:assert kind==5
assert eof and min(memory)==0x08000000
image=bytes(memory.get(a,255) for a in range(0x08000000,max(memory)+1))
sp,reset=struct.unpack_from('<II',image)
assert 0x20000000<sp<=0x20005800 and sp%8==0
assert reset&1 and 0x08000000<=(reset&~1)<0x08000000+len(image)
for vector in [15,16+20]: # SysTick and USB_LP
    v=struct.unpack_from('<I',image,vector*4)[0]
    assert v&1 and 0x08000000<=(v&~1)<0x08000000+len(image)
(f/'G431_USB_CDC_Integrated.bin').write_bytes(image)
p=r/'MDK-ARM/G431_USB_CDC_Integrated.uvprojx'
tree=E.parse(p);deps=[]
for node in tree.findall('.//Groups/Group/Files/File/FilePath'):
    d=(p.parent/node.text.replace('\\','/')).resolve();assert d.is_file(),d
    assert r in d.parents;deps.append(str(d.relative_to(r)))
log=(r/'keil_build.log').read_text(errors='replace');assert '0 Error(s), 0 Warning(s)' in log
test=json.loads((r/'Tests/results.json').read_text());assert test['completed'] and test['failures']==0
# Prevent accidental opening of the unintegrated copied target.
for name in ['G431_USB_CDC.uvprojx','G431_USB_CDC.uvoptx']:
    old=r/'MDK-ARM'/name
    if old.exists():
        backup=old.with_name(old.name+'.generated.bak')
        assert r in old.resolve().parents and r in backup.resolve().parents
        old.rename(backup)
result={'date':'2026-11-11','keil_errors':0,'keil_warnings':0,'binary_bytes':len(image),
 'initial_sp':hex(sp),'reset_vector':hex(reset),'hex_sha256':hashlib.sha256(hexf.read_bytes()).hexdigest(),
 'arm_usb_assertions':test['checks'],'hardware_flashed':False,'usb_enumeration_on_board_verified':False,
 'project_sources':deps}
(r/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(r/'验证记录.md').write_text(f'''# 整合固件验证记录

2026-11-11，北京时间。Keil uVision5 / ARM Compiler5.06 update7全量编译通过，0错误、0警告。

- Code=18632，RO-data=524，RW-data=428，ZI-data=9964字节；最终BIN为{len(image)}字节。
- 实际App/app.c、app_usb.c、control.c、protocol.c编译成ARM镜像，在Unicorn2.1.4执行，{test['checks']}项断言通过，失败0。USB和DAC以离线桩模拟。
- 覆盖USB分包及多条指令、ARM/SET/STOP/STATUS兼容性、四轴端点、500ms超时、残帧、接收溢出、USB断开/复位、TX忙时持久缓冲、空类句柄、TX队列满回中、DAC故障及恢复后重新ARM。
- 核对HSI16 CPU、HSI48 USB、CRS USB SOF、PA11/PA12、PB8/PB9、USB_LP IRQ；未改变启动Option Bytes。
- HEX记录校验和、128KB Flash边界、启动SP、Reset/SysTick/USB_LP向量和项目所有源码路径检查通过。
- 未访问真实串口，未对目标板烧录，未做板上USB枚举或电压实测。
- 完整日志见keil_build.log，离线测试原始结果见Tests/results.json。
''',encoding='utf-8')
archive=r.parent/'output/G431_USB_CDC_Integrated_Keil.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in r.rglob('*'):
        if not path.is_file():continue
        rel=path.relative_to(r)
        if any(x in {'__pycache__','build','RTE','DebugConfig'} for x in rel.parts):continue
        if path.suffix.lower() in {'.o','.d','.dep','.bak','.crf','.lst'}:continue
        if path.name in {'integrate.py','finalize.py'}:continue
        z.write(path,Path(r.name)/rel)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(result,ensure_ascii=False,indent=2));print('ZIP',archive,archive.stat().st_size)
