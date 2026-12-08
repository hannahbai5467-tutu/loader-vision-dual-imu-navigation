$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$testPython = 'C:\Users\Bai\anaconda3\python.exe'
$env:PYINSTALLER_CONFIG_DIR = Join-Path $PSScriptRoot 'build_cache'
& $testPython -m PyInstaller --noconfirm --onefile --windowed --noupx --name G431_MCP4728_Tester --distpath dist --workpath build --specpath . app.py
if ($LASTEXITCODE -ne 0) { throw 'EXE build failed' }
