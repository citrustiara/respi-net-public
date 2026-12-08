param(
    [Parameter(Mandatory = $true)]
    [string] $Port
)

$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    idf.py -p $Port flash monitor
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
