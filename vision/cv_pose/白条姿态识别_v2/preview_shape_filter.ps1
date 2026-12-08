param([string]$Source = '1', [switch]$Replace)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$TaskPython = 'C:\Users\Bai\anaconda3\python.exe'
if (-not (Test-Path -LiteralPath $TaskPython)) { $TaskPython = 'python' }
$TaskScript = Join-Path $PSScriptRoot 'loader_pose_fusion.py'
$TaskClassifier = Join-Path $PSScriptRoot 'results_shape_narrow\selected_classifier.joblib'
$TaskOutput = Join-Path $PSScriptRoot 'prediction_shape_filter'
$TaskArguments = @($TaskScript, 'predict', '--source', $Source, '--classifier', $TaskClassifier, '--out', $TaskOutput, '--show')
if ($Replace) { $TaskArguments += @('--mode', 'replace') }
& $TaskPython @TaskArguments
if ($LASTEXITCODE -ne 0) { throw 'Shape-filter preview failed.' }
