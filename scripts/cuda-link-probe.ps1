# CUDA link probe: LINK candle-mi with CUDA the way a new Windows user gets it.
#
# Every cargo lane builds without CUDA (`--no-default-features`), CI runs on
# Linux runners with no CUDA toolkit, and msrv-probe.ps1 only runs `cargo
# check`, which never links. So nothing else here ever links the CUDA build, and
# a link-time failure in a fresh resolve is invisible to all of them. One
# happened: `cudaforge` 0.1.8 (a build dependency of candle's CUDA kernels)
# moved to the dynamic C runtime (`/MD`) while the `esaxx_fast` feature candle-mi
# enabled on `tokenizers` compiled C++ against the static one (`/MT`), and every
# fresh resolve of candle-mi with `cuda` failed with LNK2038 on Windows. Our own
# Cargo.lock still held cudaforge 0.1.6, so every local build stayed green.
# Found 2026-12-21 by a downstream re-pin; fixed in v0.2.4.
#
# This script creates a throwaway consumer crate outside the repository that
# depends on candle-mi by path with its DEFAULT features (`cuda` included,
# exactly what `cargo add candle-mi` gives), resolves WITHOUT candle-mi's
# lockfile, and builds a binary. The binary references
# `MIModel::from_pretrained`, which reaches both the tokenizer and the CUDA
# kernels: an unreferenced archive member is never loaded by the linker, so an
# empty `main` would hide exactly this class of failure. The probe only builds;
# it never runs the binary and never touches the GPU (CPU and nvcc only).
#
# The target directory persists between runs (in the temp folder), so a warm run
# rebuilds only candle-mi and what the fresh resolve moved, then links (~1 min);
# a cold one compiles candle's kernels with nvcc first (~4 min).
#
# Skips, with exit 0, where it cannot apply: not Windows (the C-runtime clash is
# MSVC's), or no `nvcc` on PATH. Run by preflight.ps1 (unfiltered runs). Needs
# network (it resolves against crates.io).
#
#   ./scripts/cuda-link-probe.ps1                       # this repository
#   ./scripts/cuda-link-probe.ps1 -CrateDir <path>      # another candle-mi tree
#   ./scripts/cuda-link-probe.ps1 -Toolchain 1.95       # another toolchain

param(
    [string]$CrateDir = '',
    [string]$Toolchain = 'stable'
)

$ErrorActionPreference = "Stop"

if (-not $CrateDir) { $CrateDir = Split-Path -Parent $PSScriptRoot }
$CrateDir = (Resolve-Path -LiteralPath $CrateDir).Path

if (-not $IsWindows -and $env:OS -ne 'Windows_NT') {
    Write-Host "CUDA link probe: skipped (not Windows; the C-runtime clash it guards is MSVC's)." -ForegroundColor Yellow
    exit 0
}
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    Write-Host "CUDA link probe: skipped (no nvcc on PATH)." -ForegroundColor Yellow
    exit 0
}

$probe = Join-Path ([IO.Path]::GetTempPath()) ("candle-mi-cuda-link-probe-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path (Join-Path $probe 'src') | Out-Null
# Shared across runs, so only a cold machine pays for the kernels.
$targetDir = Join-Path ([IO.Path]::GetTempPath()) 'candle-mi-cuda-link-probe-target'

try {
    # TOML literal string ('...') so Windows backslashes need no escaping.
    @"
[package]
name = "candle-mi-cuda-link-probe"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
candle-mi = { path = '$CrateDir' }
"@ | Set-Content -LiteralPath (Join-Path $probe 'Cargo.toml') -Encoding utf8
    @'
// Linked, never run by the probe: the reference is what makes the linker load
// the tokenizer's and the CUDA kernels' objects.
fn main() {
    if let Some(model_id) = std::env::args().nth(1) {
        let _ = candle_mi::MIModel::from_pretrained(&model_id);
    }
}
'@ | Set-Content -LiteralPath (Join-Path $probe 'src/main.rs') -Encoding utf8

    Write-Host "CUDA link probe: candle-mi (default features) as a fresh dependency, toolchain $Toolchain" -ForegroundColor Cyan
    Write-Host "  crate: $CrateDir"
    Write-Host "  in: $probe (target: $targetDir)"

    Push-Location $probe
    $savedTarget = $env:CARGO_TARGET_DIR
    $env:CARGO_TARGET_DIR = $targetDir
    try {
        # Cargo writes its progress to stderr. Windows PowerShell 5.1 turns each
        # merged stderr line into a terminating error under "Stop", so relax the
        # preference for these calls; the exit codes are checked explicitly.
        $saved = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & cargo "+$Toolchain" generate-lockfile 2>&1 | ForEach-Object { Write-Host "  $_" }
            $resolveExit = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $saved
        }
        if ($resolveExit -ne 0) { throw "cuda-link-probe: resolution failed (exit $resolveExit)" }

        # Name the versions that decide the C runtime, so a failure (or a pass
        # after an upstream move) says what the fresh resolve actually picked.
        $lock = Get-Content -Raw -LiteralPath (Join-Path $probe 'Cargo.lock')
        foreach ($name in 'cudaforge', 'esaxx-rs', 'tokenizers', 'candle-kernels') {
            $m = [regex]::Match($lock, '(?m)^name = "' + [regex]::Escape($name) + '"\r?\nversion = "([^"]+)"')
            if ($m.Success) { Write-Host "  resolved $name $($m.Groups[1].Value)" }
        }

        $ErrorActionPreference = 'Continue'
        try {
            $build = & cargo "+$Toolchain" build 2>&1 | ForEach-Object { "$_" }
            $buildExit = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $saved
        }
        if ($buildExit -ne 0) {
            $build | Select-Object -Last 40 | ForEach-Object { Write-Host "  $_" }
            $lnk = @($build | Select-String -Pattern 'LNK\d{4}' -AllMatches | ForEach-Object { $_.Matches.Value } | Sort-Object -Unique)
            if ($lnk.Count -gt 0) {
                Write-Host "CUDA link probe FAILED at LINK time ($($lnk -join ', ')): a fresh resolve of candle-mi with cuda does not link on Windows." -ForegroundColor Red
            }
            else {
                Write-Host "CUDA link probe FAILED: a fresh resolve of candle-mi with cuda does not build." -ForegroundColor Red
            }
            exit 1
        }
    }
    finally {
        $env:CARGO_TARGET_DIR = $savedTarget
        Pop-Location
    }
}
finally {
    Remove-Item -Recurse -Force -LiteralPath $probe -ErrorAction SilentlyContinue
}

Write-Host "CUDA link probe OK: a fresh resolve of candle-mi with cuda links on $Toolchain." -ForegroundColor Green
exit 0
