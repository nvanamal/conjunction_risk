# Run from the active PyCharm virtual environment. Change -ProjectDir if needed.
param([string]$ProjectDir = ".\Project2A_JSSE_Revision")
$ErrorActionPreference = "Stop"
$dir = (Resolve-Path $ProjectDir).Path
$files = @("train_data.csv", "test_data.csv", "test_data_private.csv")
foreach ($name in $files) {
    if (-not (Test-Path -LiteralPath (Join-Path $dir $name) -PathType Leaf)) {
        throw "Missing input: $name. No checksums generated."
    }
}
$packages = & python -m pip freeze
if ($LASTEXITCODE -ne 0) { throw "pip freeze failed" }
$packages | Set-Content -Encoding UTF8 (Join-Path $dir "requirements_reconstructed.txt")
$hashes = foreach ($name in $files) {
    $hash = Get-FileHash -LiteralPath (Join-Path $dir $name) -Algorithm SHA256
    "{0}  {1}" -f $hash.Hash.ToLowerInvariant(), $name
}
$hashes | Set-Content -Encoding UTF8 (Join-Path $dir "dataset_sha256.txt")
Write-Host "Saved environment export and dataset hashes; review export for private paths/URLs before publication."
