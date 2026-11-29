#Requires -Version 5.1
<#
.SYNOPSIS
    Start the backend (uvicorn --reload) and the frontend (Vite) for development.

.DESCRIPTION
    Generates a random session token, starts the API on 127.0.0.1:<ApiPort> in dev mode,
    then starts Vite and opens the browser with ?token=... so the UI can call the API.
    Press Ctrl+C to stop both. (Kept ASCII-only for Windows PowerShell 5.1.)

.EXAMPLE
    ./scripts/dev.ps1
    ./scripts/dev.ps1 -ApiPort 8766
    ./scripts/dev.ps1 -NoBrowser    # print the URL instead of opening a browser
#>
param(
    [int]$ApiPort = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$backendDir = Join-Path $root 'backend'
$frontendDir = Join-Path $root 'frontend'

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return , @($cmd.Source) }
    if ($env:APPDATA) {
        $candidate = Join-Path $env:APPDATA 'Python\Python312\Scripts\uv.exe'
        if (Test-Path $candidate) { return , @($candidate) }
    }
    return , @('python', '-m', 'uv')
}

if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
    throw 'pnpm not found. Install it with: npm install -g pnpm'
}

$token = [guid]::NewGuid().ToString('N')
$env:TKS_TOKEN = $token
$env:TKS_DEV = '1'
$env:TKS_PORT = "$ApiPort"

$uv = Find-Uv
$uvExe = $uv[0]
$uvArgs = @($uv | Select-Object -Skip 1) + @('run', 'tks', 'serve', '--reload')

Write-Host "[dev] backend  -> http://127.0.0.1:$ApiPort"
$backend = Start-Process -FilePath $uvExe -ArgumentList $uvArgs -WorkingDirectory $backendDir `
    -NoNewWindow -PassThru

try {
    Write-Host "[dev] frontend -> http://127.0.0.1:5173/?token=$token"
    Push-Location $frontendDir
    if ($NoBrowser) {
        pnpm dev
    }
    else {
        pnpm dev --open "/?token=$token"
    }
}
finally {
    Pop-Location
    if ($backend -and -not $backend.HasExited) {
        # uvicorn --reload spawns child processes: kill the whole tree
        & taskkill /PID $backend.Id /T /F | Out-Null
    }
    Write-Host '[dev] stopped'
}
