# Build a self-contained candle-serve release .zip package on Windows.
#
# Usage:
#   .\scripts\package.ps1
#   .\scripts\package.ps1 -Target x86_64-pc-windows-msvc -Version 0.1.0 -Output dist
#   .\scripts\package.ps1 -SkipBuild
#
# By default the Windows binary is linked with the static MSVC runtime
# (/MT via crt-static) so it runs without a separately installed VC++ runtime.
param(
    [string]$Target = "",
    [string]$Version = "",
    [string]$Output = "dist",
    [string]$Features = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "cargo not found. Run .\scripts\install_rust.ps1 first."
}

if (-not $Version) {
    $Version = (Select-String -Path "Cargo.toml" -Pattern '^version = "([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
}
if (-not $Version) { throw "could not determine version from Cargo.toml" }

$HostTarget = ((& rustc -vV) | Select-String '^host:').ToString().Split(" ")[1].Trim()
if (-not $Target) { $Target = $HostTarget }

$Ext = if ($Target -match "windows") { ".exe" } else { "" }
$ExeName = "candle-serve$Ext"

if (-not $SkipBuild) {
    $cargoArgs = @("build", "--release", "--locked")
    if ($Target -ne $HostTarget) { $cargoArgs += @("--target", $Target) }
    if ($Features) { $cargoArgs += @("--features", $Features) }
    if ($Target -match "windows" -and -not $env:RUSTFLAGS) {
        $env:RUSTFLAGS = "-C target-feature=+crt-static"
    }
    Write-Host ">> building candle-serve $Version for $Target..."
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
}

if ($Target -eq $HostTarget) {
    $Built = Join-Path $Root "target\release\$ExeName"
} else {
    $Built = Join-Path $Root "target\$Target\release\$ExeName"
}
if (-not (Test-Path $Built)) { throw "binary not found: $Built" }

$OutputDir = if ([IO.Path]::IsPathRooted($Output)) { $Output } else { Join-Path $Root $Output }
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$Name = "candle-serve-$Version-$Target"
$Stage = Join-Path $OutputDir $Name
$Zip = Join-Path $OutputDir "$Name.zip"
$Sha = "$Zip.sha256"
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
if (Test-Path $Zip) { Remove-Item -Force $Zip }
if (Test-Path $Sha) { Remove-Item -Force $Sha }

foreach ($Dir in @("bin", "config", "models", "scripts", "deploy")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Stage $Dir) | Out-Null
}
Copy-Item -Force $Built (Join-Path $Stage "bin\$ExeName")
Copy-Item -Force "config\config.toml" (Join-Path $Stage "config\config.toml")
Copy-Item -Force "README.md", "LICENSE" $Stage
Set-Content -Encoding ASCII -Path (Join-Path $Stage "VERSION") -Value $Version
Set-Content -Encoding ASCII -Path (Join-Path $Stage "models\README.txt") -Value @"
Models are not bundled with the candle-serve binary package.

Download them on the target machine:
  Windows:      .\scripts\download.ps1
  Linux/macOS:  ./scripts/download.sh

Or copy an existing models\ directory here. Expected sub-directories:
  bge-m3\  xlm-roberta-base\  qwen2.5-0.5b-instruct\  smollm2-360m-instruct\
"@

foreach ($File in @("run.ps1", "download.ps1", "proxy.ps1", "run.sh", "download.sh", "proxy.env")) {
    Copy-Item -Force (Join-Path "scripts" $File) (Join-Path $Stage "scripts\$File")
}
Copy-Item -Force "deploy\candle-serve.service", "deploy\com.candle-serve.plist" (Join-Path $Stage "deploy")

Write-Host ">> packaging $Zip"
Compress-Archive -Path $Stage -DestinationPath $Zip -Force
$Hash = (Get-FileHash -Algorithm SHA256 -Path $Zip).Hash.ToLowerInvariant()
Set-Content -Encoding ASCII -Path $Sha -Value "$Hash  $Name.zip"

Write-Host ">> done"
Get-Item $Zip, $Sha | Format-Table Name, Length
