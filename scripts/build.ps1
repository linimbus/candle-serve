# Build candle-serve on Windows in release mode.
# Set CANDLE_FEATURES (e.g. "cuda") to enable optional Cargo features.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (Test-Path "$PSScriptRoot\proxy.ps1") { . "$PSScriptRoot\proxy.ps1" }

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    & "$PSScriptRoot\install_rust.ps1"
    $env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
}

if (-not $env:RUSTFLAGS) { $env:RUSTFLAGS = "-C target-cpu=native" }

if ($env:CANDLE_FEATURES) {
    Write-Host "Building with features: $env:CANDLE_FEATURES"
    cargo build --release --features $env:CANDLE_FEATURES
} else {
    Write-Host "Building candle-serve..."
    cargo build --release
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Binary: $Root\target\release\candle-serve.exe"
