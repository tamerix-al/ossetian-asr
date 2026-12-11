[CmdletBinding(SupportsShouldProcess)]
param(
    [string] $Destination
)

$ErrorActionPreference = 'Stop'
$repository = (Get-Item (Join-Path $PSScriptRoot '..')).FullName
if (-not $Destination) {
    $projectRoots = @(Get-ChildItem -LiteralPath 'G:\' -Directory | ForEach-Object {
        Join-Path $_.FullName 'ossetian_asr/project'
    } | Where-Object { Test-Path -LiteralPath $_ -PathType Container })
    if ($projectRoots.Count -ne 1) {
        throw 'Google Drive project folder not found uniquely. Pass -Destination explicitly.'
    }
    $Destination = $projectRoots[0]
}
$Destination = [IO.Path]::GetFullPath($Destination).TrimEnd('\')
if ($Destination -eq $repository -or $Destination.StartsWith("$repository\", 'OrdinalIgnoreCase')) {
    throw 'Destination must be outside the local repository.'
}

$blockedDirectories = @('data', 'results', 'cache', 'model_cache', 'models', 'outputs',
    '__pycache__', 'build', 'dist', 'tmp', 'temp', 'venv')
function Get-ProjectFiles($directory, $extensions) {
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) { return }
    foreach ($item in Get-ChildItem -LiteralPath $directory) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
        if ($item.PSIsContainer) {
            if ($item.Name -notlike '.*' -and $item.Name -notlike 'pytest-cache-files-*' -and
                $item.Name -notin $blockedDirectories) {
                Get-ProjectFiles $item.FullName $extensions
            }
        } elseif ($item.Extension -in $extensions -and $item.Name -notmatch '^(\.|~)|[.~_-](tmp|temp|bak|backup|checkpoint)\.') {
            $item
        }
    }
}

$files = @(Get-ProjectFiles (Join-Path $repository 'src') @('.py', '.pyi')
    Get-ProjectFiles (Join-Path $repository 'notebooks') @('.ipynb')
    Get-ProjectFiles (Join-Path $repository 'configs') @('.toml', '.yaml', '.yml', '.json', '.ini', '.cfg')
    Get-ChildItem -LiteralPath $repository -File | Where-Object {
        $_.Name -in @('pyproject.toml', 'uv.lock', 'poetry.lock', 'environment.yml', 'environment.yaml') -or
        $_.Name -match '^requirements(?:-[\w-]+)?\.(?:txt|in|lock)$'
    })

foreach ($file in $files) {
    $relative = $file.FullName.Substring($repository.Length + 1)
    $target = Join-Path $Destination $relative
    if (Test-Path -LiteralPath $target -PathType Leaf) {
        if ((Get-FileHash -LiteralPath $file.FullName).Hash -eq (Get-FileHash -LiteralPath $target).Hash) {
            continue
        }
        if ($file.Extension -eq '.ipynb') {
            # Keep execution output saved to Drive, including manually reviewed notebooks.
            $notebook = Get-Content -LiteralPath $target -Raw -Encoding utf8 | ConvertFrom-Json
            if ($notebook.cells | Where-Object { $_.outputs.Count -gt 0 }) {
                Write-Warning "Skipped notebook containing Colab outputs: $relative"
                continue
            }
        }
    }
    if ($PSCmdlet.ShouldProcess($target, 'Copy local project file')) {
        [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination $target -Force
        Write-Output $relative
    }
}
