param(
    [string]$Source = '',
    [string]$Weights = 'E:\rob\identify\best(2)(1).pt',
    [string]$PythonExe = 'C:\Users\Bai\anaconda3\python.exe',
    [switch]$Replace,
    [switch]$NoShow,
    [int]$MaxFrames = 0
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
if (-not (Test-Path -LiteralPath $PythonExe)) { throw "Python not found: $PythonExe" }
if (-not (Test-Path -LiteralPath $Weights)) { throw "YOLO weights not found: $Weights" }
if ([string]::IsNullOrWhiteSpace($Source)) {
    Write-Host '输入摄像头编号（例如0或1），或图片/视频的完整路径。'
    $Source = Read-Host '输入源'
}
$Source = $Source.Trim().Trim('"')
if ([string]::IsNullOrWhiteSpace($Source)) { throw '没有输入图像源。' }
$TaskMode = 'compare'
if ($Replace) { $TaskMode = 'replace' }
$TaskRunId = (Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '_' + [guid]::NewGuid().ToString('N').Substring(0,6)
$TaskOutput = Join-Path $PSScriptRoot (Join-Path '现场实测记录' $TaskRunId)
$TaskScript = Join-Path $PSScriptRoot 'loader_pose_fusion.py'
$TaskClassifier = Join-Path $PSScriptRoot 'results_shape_narrow\selected_classifier.joblib'
$TaskArguments = @($TaskScript, 'predict', '--source', $Source, '--weights', $Weights,
    '--classifier', $TaskClassifier, '--out', $TaskOutput, '--mode', $TaskMode)
if (-not $NoShow) { $TaskArguments += '--show' }
if ($MaxFrames -gt 0) { $TaskArguments += @('--max-frames', $MaxFrames.ToString()) }
New-Item -ItemType Directory -Path $TaskOutput -Force | Out-Null
@{ source=$Source; weights=$Weights; classifier=$TaskClassifier; mode=$TaskMode;
   started_at=(Get-Date).ToString('o'); max_frames=$MaxFrames } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $TaskOutput 'run_config.json') -Encoding UTF8
Write-Host 'YOLO=原模型；POST=OpenCV形状过滤+随机森林。按Q或Esc结束。'
Write-Host "Mode: $TaskMode"
Write-Host "Output: $TaskOutput"
& $PythonExe @TaskArguments
if ($LASTEXITCODE -ne 0) { throw "识别未完成，Python退出码：$LASTEXITCODE" }
