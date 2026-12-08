$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$toolBin='C:\Keil_v5\ARM\ARMCC\bin'
New-Item -ItemType Directory -Path 'Tests\build' -Force | Out-Null
$objects=@()
foreach($src in @('App\app.c','App\app_usb.c','App\control.c','App\protocol.c','Tests\test_usb_control.c')) {
  $obj='Tests\build\'+[IO.Path]::GetFileNameWithoutExtension($src)+'.o'
  & (Join-Path $toolBin 'armcc.exe') --cpu Cortex-M4.fp --c99 -O1 -g --library_type=microlib -ITests\stubs -IApp -c $src -o $obj
  if($LASTEXITCODE -ne 0){throw ('compile failed '+$src)}
  $objects+=$obj
}
& (Join-Path $toolBin 'armasm.exe') --cpu Cortex-M4.fp --predefine '__MICROLIB SETA 1' MDK-ARM\startup_stm32g431xx.s -o Tests\build\startup.o
if($LASTEXITCODE -ne 0){throw 'startup build failed'}
$objects+='Tests\build\startup.o'
# Test startup needs only SystemInit; the test provides all peripherals as stubs.
Set-Content -LiteralPath 'Tests\build\system_test.c' -Value 'void SystemInit(void){}' -Encoding ASCII
& (Join-Path $toolBin 'armcc.exe') --cpu Cortex-M4.fp --c99 --library_type=microlib -c Tests\build\system_test.c -o Tests\build\system_test.o
$objects+='Tests\build\system_test.o'
& (Join-Path $toolBin 'armlink.exe') --cpu Cortex-M4.fp --library_type=microlib --scatter MDK-ARM\G431_Integrated.sct --entry Reset_Handler -o Tests\build\usb_tests.axf @objects
if($LASTEXITCODE -ne 0){throw 'test link failed'}
& (Join-Path $toolBin 'fromelf.exe') --bin --output Tests\build\usb_tests.bin Tests\build\usb_tests.axf
if($LASTEXITCODE -ne 0){throw 'test BIN failed'}
