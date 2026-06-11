param(
    [string]$RemoteRoot = "/data/ljy/data/AAAI7/chronoresolve"
)

$ErrorActionPreference = "Stop"
$LocalRoot = Split-Path -Parent $PSScriptRoot

ssh lab207 "mkdir -p $RemoteRoot"
$items = @(
    ".gitignore",
    ".python-version",
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "configs",
    "docs",
    "scripts",
    "src",
    "tests",
    "data/fixtures"
)

foreach ($item in $items) {
    $source = Join-Path $LocalRoot $item
    if (Test-Path $source) {
        if ($item -eq "data/fixtures") {
            ssh lab207 "mkdir -p $RemoteRoot/data"
            scp -r $source "lab207:$RemoteRoot/data/"
        } else {
            scp -r $source "lab207:$RemoteRoot/"
        }
    }
}
