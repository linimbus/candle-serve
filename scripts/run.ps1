# Start candle-serve on Windows.
#   .\scripts\run.ps1
#   .\scripts\run.ps1 --port 9000 --device cpu
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (Test-Path "$PSScriptRoot\proxy.ps1") { . "$PSScriptRoot\proxy.ps1" }

# Release packages ship bin\candle-serve.exe; a source checkout builds target\release.
if (Test-Path (Join-Path $Root "bin\candle-serve.exe")) {
    $Bin = Join-Path $Root "bin\candle-serve.exe"
} elseif (Test-Path (Join-Path $Root "target\release\candle-serve.exe")) {
    $Bin = Join-Path $Root "target\release\candle-serve.exe"
} else {
    & "$PSScriptRoot\build.ps1"
    $Bin = Join-Path $Root "target\release\candle-serve.exe"
}
$Config = if ($env:CANDLE_SERVE_CONFIG) { $env:CANDLE_SERVE_CONFIG } else { Join-Path $Root "config\config.toml" }
& $Bin serve --config $Config @args
exit $LASTEXITCODE
