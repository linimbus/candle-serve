# Download models on Windows.
#   .\scripts\download.ps1
#   .\scripts\download.ps1 --models bge-m3,smollm2-360m-instruct
#   .\scripts\download.ps1 --endpoint https://hf-mirror.com
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (Test-Path "$PSScriptRoot\proxy.ps1") { . "$PSScriptRoot\proxy.ps1" }

$Bin = Join-Path $Root "target\release\candle-serve.exe"
if (-not (Test-Path $Bin)) {
    & "$PSScriptRoot\build.ps1"
}
$ModelsDir = if ($env:CANDLE_MODELS_DIR) { $env:CANDLE_MODELS_DIR } else { Join-Path $Root "models" }
& $Bin download --output $ModelsDir @args
exit $LASTEXITCODE
