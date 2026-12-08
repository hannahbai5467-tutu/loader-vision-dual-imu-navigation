from pathlib import Path
import subprocess,json,hashlib,sys
R=Path(__file__).resolve().parent
T=next(Path('C:/ST/STM32CubeIDE_2.2.0/STM32CubeIDE/plugins').glob('com.st.stm32cube.ide.mcu.externaltools.gnu-tools*/tools/bin'))
gap=int(sys.argv[1]) if len(sys.argv)>1 else 200000
assert 20000<=gap<=300000
B=R/('build_'+str(gap));B.mkdir(exist_ok=True)
sources=['firmware/f103_capture/main.c','firmware/common/imu406_stream.c','firmware/common/imu406_decode.c',
 'vendor/stm32f1_cmsis/device/startup_stm32f103x6.s','firmware/common/boot_journal.c',
 'firmware/common/nrf24_tx.c','firmware/common/telemetry_v1.c','firmware/f103_radio/radio_app.c']
flags=['-mcpu=cortex-m3','-mthumb','-mfloat-abi=soft','-Os','-g3','-ffunction-sections','-fdata-sections',
 '-fno-common','-Wall','-Wextra','-Werror','-std=c11','-DSTM32F103x6','-DRADIO_TELEMETRY',f'-DRADIO_FRAGMENT_GAP_US={gap}u']
flags+=['-I'+str(R/p) for p in ['vendor/stm32f1_cmsis/device','vendor/stm32f1_cmsis/core','firmware/common','firmware/f103_radio']]
objects=[]
for i,s in enumerate(sources):
    obj=B/f'{i}.o';subprocess.run([str(T/'arm-none-eabi-gcc.exe'),*flags,'-c',str(R/s),'-o',str(obj)],check=True);objects.append(str(obj))
elf=B/'f103_radio.elf';binary=B/'f103_radio.bin'
subprocess.run([str(T/'arm-none-eabi-gcc.exe'),'-mcpu=cortex-m3','-mthumb','-nostdlib',*objects,
 '-T'+str(R/'firmware/f103_radio/linker.ld'),'-Wl,--gc-sections,--build-id=none',
 '-Wl,-Map='+str(B/'f103_radio.map'),'-Wl,--print-memory-usage','-Wl,--start-group','-lc','-lgcc','-Wl,--end-group','-o',str(elf)],check=True)
subprocess.run([str(T/'arm-none-eabi-objcopy.exe'),'-O','binary',str(elf),str(binary)],check=True)
nm=subprocess.check_output([str(T/'arm-none-eabi-nm.exe'),str(elf)],text=True)
addr=next(line.split()[0] for line in nm.splitlines() if line.endswith(' radio_fragment_gap_us'))
assert binary.stat().st_size<30720
(B/'build.json').write_text(json.dumps(dict(gap_us=gap,ram_gap_address='0x'+addr,bytes=binary.stat().st_size,
 sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),source_hashes={s:hashlib.sha256((R/s).read_bytes()).hexdigest() for s in sources}),indent=2))
print((B/'build.json').read_text())
