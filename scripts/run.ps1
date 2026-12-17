# Start candle-serve on Windows.
#   .\scripts\run.ps1
#   .\scripts\run.ps1 --port 9000 --device cpu
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (Test-Path "$PSScriptRoot\proxy.ps1") { . "$PSScriptRoot\proxy.ps1" }

$Bin = Join-Path $Root "target\release\candle-serve.exe"
if (-not (Test-Path $Bin)) {
    & "$PSScriptRoot\build.ps1"
}
$Config = if ($env:CANDLE_SERVE_CONFIG) { $env:CANDLE_SERVE_CONFIG } else { Join-Path $Root "config\config.toml" }
& $Bin serve --config $Config @args
exit $LASTEXITCODE
