$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $repoRoot
try {
    & (Join-Path $repoRoot 'scripts/cargo-cuda.ps1') -CargoArguments @(
        'install', '--path', 'crates/teamy_llm_cli', '--bin', 'teamy-llm', '--locked'
    )
    if ($LASTEXITCODE -ne 0) {
        throw "cargo install failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
