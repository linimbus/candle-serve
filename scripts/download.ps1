# Download models on Windows.
#   .\scripts\download.ps1
#   .\scripts\download.ps1 --models bge-m3,smollm2-360m-instruct
#   .\scripts\download.ps1 --endpoint https://hf-mirror.com
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (Test-Path "$PSScriptRoot\proxy.ps1") { . "$PSScriptRoot\proxy.ps1" }

if (Test-Path (Join-Path $Root "bin\candle-serve.exe")) {
    $Bin = Join-Path $Root "bin\candle-serve.exe"
} elseif (Test-Path (Join-Path $Root "target\release\candle-serve.exe")) {
    $Bin = Join-Path $Root "target\release\candle-serve.exe"
} else {
    & "$PSScriptRoot\build.ps1"
    $Bin = Join-Path $Root "target\release\candle-serve.exe"
}
$ModelsDir = if ($env:CANDLE_MODELS_DIR) { $env:CANDLE_MODELS_DIR } else { Join-Path $Root "models" }
& $Bin download --output $ModelsDir @args
exit $LASTEXITCODE
