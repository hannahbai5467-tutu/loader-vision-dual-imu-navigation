param(
    [string]$Dataset = 'E:\rob\identify\四姿态16点_最终训练与验证照片_718张.zip',
    [string]$Weights = 'E:\rob\identify\best(2)(1).pt',
    [string]$Output = (Join-Path $PSScriptRoot 'results')
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$TaskPython = 'C:\Users\Bai\anaconda3\python.exe'
if (-not (Test-Path -LiteralPath $TaskPython)) { $TaskPython = 'python' }
& $TaskPython (Join-Path $PSScriptRoot 'loader_pose_fusion.py') extract --dataset $Dataset --weights $Weights --out $Output
if ($LASTEXITCODE -ne 0) { throw 'Feature extraction failed. Training was not started.' }
& $TaskPython (Join-Path $PSScriptRoot 'loader_pose_fusion.py') train --out $Output
if ($LASTEXITCODE -ne 0) { throw 'Classifier training failed.' }
Write-Host (Join-Path $Output '验证报告.md')
