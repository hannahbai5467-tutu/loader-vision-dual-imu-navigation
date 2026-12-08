from pathlib import Path
import shutil
import xml.etree.ElementTree as E

r=Path(__file__).resolve().parent
def patch(path,old,new):
    p=r/path; s=p.read_text(encoding='utf-8-sig')
    assert old in s,(path,old[:70])
    p.write_text(s.replace(old,new,1),encoding='utf-8')
patch('Core/Src/main.c','/* USER CODE BEGIN Includes */','/* USER CODE BEGIN Includes */\n#include "app.h"')
patch('Core/Src/main.c','/* USER CODE BEGIN SysInit */','/* USER CODE BEGIN SysInit */\n  App_Init(); /* Preload neutral before starting USB enumeration. */')
patch('Core/Src/main.c','/* USER CODE BEGIN 3 */','/* USER CODE BEGIN 3 */\n    App_Poll();')

f='USB_Device/App/usbd_cdc_if.c'
patch(f,'/* USER CODE BEGIN INCLUDE */','/* USER CODE BEGIN INCLUDE */\n#include "app_usb.h"\n#include <string.h>')
patch(f,'/* USER CODE BEGIN PRIVATE_VARIABLES */','/* USER CODE BEGIN PRIVATE_VARIABLES */\nstatic uint8_t line_coding[7] = {0x00,0xC2,0x01,0x00,0,0,8};')
patch(f,'/* USER CODE BEGIN 3 */','/* USER CODE BEGIN 3 */\n  AppUsb_SetActiveFromISR(1u);')
patch(f,'/* USER CODE BEGIN 4 */','/* USER CODE BEGIN 4 */\n  AppUsb_SetActiveFromISR(0u);')
patch(f,'case CDC_SET_LINE_CODING:\n','case CDC_SET_LINE_CODING:\n      if (length == 7u) memcpy(line_coding, pbuf, 7u);\n')
patch(f,'case CDC_GET_LINE_CODING:\n','case CDC_GET_LINE_CODING:\n      if (length == 7u) memcpy(pbuf, line_coding, 7u);\n')
patch(f,'/* USER CODE BEGIN 6 */','/* USER CODE BEGIN 6 */\n  AppUsb_ReceiveFromISR(Buf, *Len);')
patch(f,'/* USER CODE BEGIN 7 */','/* USER CODE BEGIN 7 */\n  if (hUsbDeviceFS.dev_state != USBD_STATE_CONFIGURED || hUsbDeviceFS.pClassData == NULL) return USBD_FAIL;')

f='USB_Device/Target/usbd_conf.c'
patch(f,'/* USER CODE BEGIN Includes */','/* USER CODE BEGIN Includes */\n#include "app_usb.h"')
for mark in ['HAL_PCD_ResetCallback_PreTreatment','HAL_PCD_SuspendCallback_PreTreatment','HAL_PCD_DisconnectCallback_PreTreatment']:
    p=r/f; s=p.read_text()
    if f'/* USER CODE BEGIN {mark} */' in s:
        patch(f,f'/* USER CODE BEGIN {mark} */',f'/* USER CODE BEGIN {mark} */\n  AppUsb_ResetFromISR();')
    else: print('CHECK missing callback marker',mark)

# Create the integrated target on the proven local Keil 5 project schema.
base=r.parent/'stm32g431_mcp4728_test/G431_MCP4728_Test.uvprojx'
tree=E.parse(base); t=tree.getroot().find('./Targets/Target')
def put(path,value):
    n=t.find(path); assert n is not None,path; n.text=value
put('TargetName','G431_USB_CDC_Integrated')
c='TargetOption/TargetCommonOption/'
for key,val in {'OutputName':'G431_USB_CDC_Integrated','OutputDirectory':'..\\firmware\\',
 'ListingPath':'..\\firmware\\','SFDFile':'..\\Flash\\STM32G431.svd',
 'FlashDriverDll':'UL2CM3(-S0 -C0 -P0 -FD20000000 -FC1000 -FN1 -FF0STM32G43x-4x_128 -FS08000000 -FL020000 -FP0(..\\Flash\\STM32G43x-4x_128.FLM))'}.items():put(c+key,val)
original=E.parse(r/'MDK-ARM/G431_USB_CDC.uvprojx').getroot().find('./Targets/Target')
incs=original.find('.//Cads/VariousControls/IncludePath').text+';../App'
put('TargetOption/TargetArmAds/Cads/VariousControls/IncludePath',incs)
put('TargetOption/TargetArmAds/Cads/VariousControls/Define','USE_HAL_DRIVER,STM32G431xx')
put('TargetOption/TargetArmAds/LDads/ScatterFile','G431_Integrated.sct')
groups=t.find('Groups'); groups.clear()
for group in original.find('Groups'):groups.append(group)
g=E.SubElement(groups,'Group'); E.SubElement(g,'GroupName').text='Application/Integrated control'
fs=E.SubElement(g,'Files')
for name in ['app','app_usb','app_board','control','protocol','mcp4728']:
    f=E.SubElement(fs,'File'); E.SubElement(f,'FileName').text=name+'.c'
    E.SubElement(f,'FileType').text='1'; E.SubElement(f,'FilePath').text='../App/'+name+'.c'
E.indent(tree,space='  '); tree.write(r/'MDK-ARM/G431_USB_CDC_Integrated.uvprojx',encoding='utf-8',xml_declaration=True)
shutil.copy2(r.parent/'stm32g431_mcp4728_test/G431.sct',r/'MDK-ARM/G431_Integrated.sct')
(r/'firmware').mkdir(exist_ok=True)
(r/'Flash').mkdir(exist_ok=True)
shutil.copy2(r.parent/'stm32g431_mcp4728_test/Flash/STM32G43x-4x_128.FLM',r/'Flash')
shutil.copy2(r.parent/'stm32g431_mcp4728_test/Vendor/DFP/CMSIS/SVD/STM32G431.svd',r/'Flash')
opt=E.parse(r.parent/'stm32g431_mcp4728_test/G431_MCP4728_Test.uvoptx')
opt.getroot().find('./Target/TargetName').text='G431_USB_CDC_Integrated'
for n in opt.findall('.//SetRegEntry/Name'):
    if n.text:n.text=n.text.replace('.\\Flash\\','..\\Flash\\')
E.indent(opt,space='  ');opt.write(r/'MDK-ARM/G431_USB_CDC_Integrated.uvoptx',encoding='utf-8',xml_declaration=True)
# Keep the USB descriptor's standard VID/PID; name identifies the new COM port.
patch('USB_Device/App/usbd_desc.c','"STM32 Virtual ComPort"','"G431 MCP4728 USB Control"')
print('Integrated Keil project prepared')
