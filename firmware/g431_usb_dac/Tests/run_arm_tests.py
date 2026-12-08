from pathlib import Path
import sys,struct,json
r=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(r.parent/'stm32g431_mcp4728_test/tests/pydeps'))
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_MEM_WRITE
from unicorn.arm_const import UC_ARM_REG_SP,UC_ARM_REG_XPSR
image=(r/'Tests/build/usb_tests.bin').read_bytes()
emu=Uc(UC_ARCH_ARM,UC_MODE_THUMB|UC_MODE_MCLASS)
emu.mem_map(0x08000000,0x20000);emu.mem_map(0x20000000,0x8000);emu.mem_map(0xE0000000,0x100000)
emu.mem_write(0x08000000,image)
sp,pc=struct.unpack_from('<II',image)
emu.reg_write(UC_ARM_REG_SP,sp);emu.reg_write(UC_ARM_REG_XPSR,0x01000000)
def done(uc,access,address,size,value,user):
    if address==0x20005000 and value==0x54455354:uc.emu_stop()
emu.hook_add(UC_HOOK_MEM_WRITE,done,begin=0x20005000,end=0x20005003)
emu.emu_start(pc,0,count=3000000)
magic,checks,failures,line=struct.unpack('<IIII',emu.mem_read(0x20005000,16))
out={'emulator':'Unicorn 2.1.4','completed':magic==0x54455354,'checks':checks,'failures':failures,'last_failed_line':line,'hardware_accessed':False}
(r/'Tests/results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
assert out['completed'] and checks>=40 and failures==0
