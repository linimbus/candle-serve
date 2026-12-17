# Install the Rust toolchain on Windows (MSVC toolchain).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (Test-Path "$PSScriptRoot\proxy.ps1") { . "$PSScriptRoot\proxy.ps1" }

if (Get-Command cargo -ErrorAction SilentlyContinue) {
    Write-Host "cargo is already installed: $(cargo --version)"
    exit 0
}

Write-Host "Installing Rust via rustup..."
$installer = Join-Path $env:TEMP "rustup-init.exe"
$request = @{ Uri = "https://win.rustup.rs/x86_64"; OutFile = $installer }
if ($env:HTTPS_PROXY) { $request.Proxy = $env:HTTPS_PROXY }
Invoke-WebRequest @request
& $installer -y --default-toolchain stable --profile default
Remove-Item $installer -Force

$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
$env:Path = "$cargoBin;$env:Path"
Write-Host "Installed: $(& cargo --version)"
Write-Host "Open a new terminal (or run: `$env:Path = `"$cargoBin;`$env:Path`") before building."
