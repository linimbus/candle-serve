# One-shot local deployment on Windows: install Rust, download models, build, serve.
#   .\scripts\quickstart.ps1
#   .\scripts\quickstart.ps1 --skip-download
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (Test-Path "$PSScriptRoot\proxy.ps1") { . "$PSScriptRoot\proxy.ps1" }

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    & "$PSScriptRoot\install_rust.ps1"
    $env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
}

$SkipDownload = $false
if ($args.Count -gt 0 -and $args[0] -eq "--skip-download") {
    $SkipDownload = $true
    if ($args.Count -gt 1) {
        $args = $args[1..($args.Count - 1)]
    } else {
        $args = @()
    }
}

if (-not $SkipDownload) { & "$PSScriptRoot\download.ps1" }
& "$PSScriptRoot\build.ps1"
& "$PSScriptRoot\run.ps1" @args
