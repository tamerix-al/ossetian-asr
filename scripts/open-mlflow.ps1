[CmdletBinding()]
param(
    [string] $Database,
    [ValidateRange(1, 65535)]
    [int] $Port = 5000
)

$ErrorActionPreference = 'Stop'
$repository = (Get-Item (Join-Path $PSScriptRoot '..')).FullName
if (-not $Database) {
    $databases = @(Get-ChildItem -LiteralPath 'G:\' -Directory | ForEach-Object {
        Join-Path $_.FullName 'ossetian_asr/results/mlflow/tracking.db'
    } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
    if ($databases.Count -ne 1) {
        throw 'Pass -Database with the path to the current Drive tracking.db.'
    }
    $Database = $databases[0]
}

$snapshotDirectory = Join-Path $repository "results/mlflow/ui-$Port"
[IO.Directory]::CreateDirectory($snapshotDirectory) | Out-Null
$snapshot = Join-Path $snapshotDirectory 'tracking.db'
if ((Resolve-Path -LiteralPath $Database).Path -eq $snapshot) {
    throw 'Select the original tracking database as the source.'
}
Copy-Item -LiteralPath $Database -Destination $snapshot -Force

$previousPythonPath = $env:PYTHONPATH
$previousHint = $env:MLFLOW_DISABLE_AGENT_HINT
$cachedTools = Join-Path $repository 'results/asr_tools'
if (Test-Path -LiteralPath (Join-Path $cachedTools 'mlflow') -PathType Container) {
    $env:PYTHONPATH = (@($cachedTools, $previousPythonPath) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
}
$env:MLFLOW_DISABLE_AGENT_HINT = '1'
Push-Location -LiteralPath $snapshotDirectory
try {
    Write-Output "MLflow UI: http://127.0.0.1:$Port"
    python -m mlflow server --backend-store-uri 'sqlite:///tracking.db' --host 127.0.0.1 --port $Port --workers 1
    if ($LASTEXITCODE -ne 0) {
        throw "MLflow exited with code $LASTEXITCODE. If missing, install mlflow==3.18.1."
    }
} finally {
    Pop-Location
    $env:PYTHONPATH = $previousPythonPath
    $env:MLFLOW_DISABLE_AGENT_HINT = $previousHint
}
