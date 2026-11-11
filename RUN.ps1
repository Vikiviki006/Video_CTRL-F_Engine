<#
.SYNOPSIS
    VideoCtrl-F task runner (Streamlit + FastAPI + PostgreSQL/Supabase).

.DESCRIPTION
    One entry point for the project after Docker was removed.

.EXAMPLE
    .\RUN.ps1                  # doctor + status
    .\RUN.ps1 -Task setup      # create venv and install requirements
    .\RUN.ps1 -Task supabase   # create schema in Supabase/local DB
    .\RUN.ps1 -Task serve      # backend + Streamlit (Ctrl+C stops both)
    .\RUN.ps1 -Task api        # backend only
    .\RUN.ps1 -Task ui         # Streamlit only
    .\RUN.ps1 -Task test       # pytest
    .\RUN.ps1 -Task eval       # full evaluation study
    .\RUN.ps1 -Task plots      # regenerate figures
#>

[CmdletBinding()]
param(
    [ValidateSet('all', 'doctor', 'setup', 'supabase', 'api', 'ui', 'serve',
                 'test', 'eval', 'eval-dry', 'plots', 'status', 'help')]
    [string]$Task = 'all',

    [int]$TopK = 10,
    [int]$GraphDepth = 2
)

$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$BackendDir = Join-Path $RepoRoot 'backend'
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { $Python = 'python' }

$ApiUrl = 'http://localhost:8000'
$UiUrl = 'http://localhost:8501'

function Write-Step { param([string]$m) Write-Host "`n==> $m" -ForegroundColor Cyan }
function Write-Ok { param([string]$m) Write-Host "    [OK]   $m" -ForegroundColor Green }
function Write-Warn2 { param([string]$m) Write-Host "    [WARN] $m" -ForegroundColor Yellow }
function Write-Fail { param([string]$m) Write-Host "    [FAIL] $m" -ForegroundColor Red }
function Write-Info { param([string]$m) Write-Host "           $m" -ForegroundColor DarkGray }

function Test-Port {
    param([int]$Port)
    try {
        return (Test-NetConnection -ComputerName localhost -Port $Port -WarningAction SilentlyContinue).TcpTestSucceeded
    } catch { return $false }
}

function Invoke-Doctor {
    $problems = 0
    Write-Step 'Python'
    Write-Info "interpreter: $Python"
    & $Python --version

    Write-Step 'Packages'
    $missing = & $Python -c "import importlib.util as u; mods=['fastapi','sqlalchemy','psycopg2','pgvector','torch','transformers','cv2','PIL','streamlit','plotly','pandas','pytest']; print(' '.join(m for m in mods if u.find_spec(m) is None))"
    if ($missing) {
        Write-Fail "missing: $missing"
        Write-Info 'run: .\RUN.ps1 -Task setup'
        $problems++
    } else {
        Write-Ok 'all required packages importable'
    }

    Write-Step 'Services'
    if (Test-Port 8000) { Write-Ok "backend running at $ApiUrl" } else { Write-Info "backend not running ($ApiUrl)" }
    if (Test-Port 8501) { Write-Ok "Streamlit running at $UiUrl" } else { Write-Info "Streamlit not running ($UiUrl)" }

    Write-Step 'Configuration'
    if (Test-Path (Join-Path $RepoRoot '.env')) { Write-Ok '.env present' } else { Write-Warn2 '.env missing (copy .env.example)' }
    $dbMode = & $Python -c "import sys; sys.path.insert(0, r'$RepoRoot'); from config import settings; print('supabase' if settings.SUPABASE_DB_URL else 'local')"
    Write-Ok "database mode: $dbMode"

    Write-Host ''
    if ($problems -eq 0) { Write-Host 'DOCTOR: ready.' -ForegroundColor Green }
    else { Write-Host "DOCTOR: $problems problem(s)." -ForegroundColor Yellow }
    return $problems
}

function Invoke-Setup {
    Write-Step 'Creating .venv and installing requirements'
    if (-not (Test-Path $Python)) { & python -m venv (Join-Path $RepoRoot '.venv') }
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -r (Join-Path $BackendDir 'requirements.txt')
    foreach ($d in @('backend\data\media', 'backend\data\frames', 'backend\data\clips', 'data\models')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot $d) | Out-Null
    }
    if (-not (Test-Path (Join-Path $RepoRoot '.env'))) {
        Copy-Item (Join-Path $RepoRoot '.env.example') (Join-Path $RepoRoot '.env')
        Write-Ok '.env created from .env.example'
    }
    Write-Ok 'setup complete'
}

function Invoke-Supabase {
    Write-Step 'Applying supabase/setup.sql'
    Push-Location $RepoRoot
    try { & $Python 'supabase\setup.py'; if ($LASTEXITCODE -ne 0) { throw 'setup failed' } }
    finally { Pop-Location }
}

function Start-Backend {
    Push-Location $BackendDir
    try {
        $p = Start-Process -FilePath $Python -ArgumentList @(
            '-m', 'uvicorn', 'app.main:app', '--host', '0.0.0.0', '--port', '8000', '--reload'
        ) -NoNewWindow -PassThru
        return $p
    } finally { Pop-Location }
}

function Invoke-Api {
    Write-Step 'Starting FastAPI on :8000'
    Push-Location $BackendDir
    try { & $Python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload }
    finally { Pop-Location }
}

function Invoke-Ui {
    Write-Step 'Starting Streamlit on :8501'
    Push-Location $RepoRoot
    try { & $Python -m streamlit run 'streamlit_app\app.py' }
    finally { Pop-Location }
}

function Invoke-Serve {
    $issues = Invoke-Doctor
    if ($issues -gt 0) { Write-Warn2 'continuing; see HOW_TO_RUN.md if startup fails' }

    foreach ($port in @(8000, 8501)) {
        if (Test-Port $port) {
            Write-Fail "port $port is already in use; stop the existing process first"
            return
        }
    }

    Write-Step 'Starting backend :8000 and Streamlit :8501'
    Write-Info 'Press Ctrl+C to stop both.'
    $backend = Start-Backend
    try {
        $up = $false
        for ($i = 0; $i -lt 90; $i++) {
            Start-Sleep -Seconds 1
            if ($backend.HasExited) { break }
            try {
                if ((Invoke-RestMethod "$ApiUrl/health" -TimeoutSec 3).status -eq 'ok') { $up = $true; break }
            } catch { }
        }
        if (-not $up) { Write-Fail 'backend did not become healthy'; return }
        Write-Ok "backend healthy at $ApiUrl"

        Push-Location $RepoRoot
        try { & $Python -m streamlit run 'streamlit_app\app.py' --server.port 8501 }
        finally { Pop-Location }
    } finally {
        if ($backend -and -not $backend.HasExited) { Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue }
        Write-Ok 'servers stopped'
    }
}

function Invoke-Test {
    Write-Step 'pytest'
    Push-Location $BackendDir
    try { & $Python -m pytest -q; Write-Ok "exit code $LASTEXITCODE" }
    finally { Pop-Location }
}

function Invoke-Eval {
    Write-Step "Full evaluation (top_k=$TopK, depth=$GraphDepth)"
    Push-Location $RepoRoot
    try {
        & $Python -m experiments.evaluation.evaluate_retrieval `
            --dataset experiments/datasets/evaluation.csv `
            --model siglip2 --top-k $TopK --graph --graph-depth $GraphDepth `
            --ablation --depth-sweep --index-metrics --output experiments/results/
    } finally { Pop-Location }
}

function Invoke-EvalDry {
    Write-Step 'Dry run (validates annotations only)'
    Push-Location $RepoRoot
    try { & $Python -m experiments.evaluation.evaluate_retrieval --dataset experiments/datasets/evaluation.csv --dry-run }
    finally { Pop-Location }
}

function Invoke-Plots {
    Write-Step 'Regenerating figures'
    Push-Location $RepoRoot
    try {
        foreach ($s in @('recall', 'precision', 'mrr', 'ndcg', 'latency',
                         'frame_reduction', 'ablation', 'comparison', 'sampling')) {
            & $Python -m "experiments.visualization.plot_$s"
        }
    } finally { Pop-Location }
}

function Invoke-Status {
    Write-Host ''
    Write-Host '  VideoCtrl-F status' -ForegroundColor Cyan
    Write-Host '  ------------------' -ForegroundColor Cyan
    Write-Host ("  backend  :8000  {0}" -f $(if (Test-Port 8000) { 'RUNNING' } else { 'stopped' }))
    Write-Host ("  streamlit:8501  {0}" -f $(if (Test-Port 8501) { 'RUNNING' } else { 'stopped' }))
    Write-Host ("  ui url   : {0}" -f $UiUrl)
    Write-Host ("  api docs : {0}/docs" -f $ApiUrl)
    Write-Host ''
}

switch ($Task) {
    'doctor'   { $null = Invoke-Doctor }
    'setup'    { Invoke-Setup }
    'supabase' { Invoke-Supabase }
    'api'      { Invoke-Api }
    'ui'       { Invoke-Ui }
    'serve'    { Invoke-Serve }
    'test'     { Invoke-Test }
    'eval'     { Invoke-Eval }
    'eval-dry' { Invoke-EvalDry }
    'plots'    { Invoke-Plots }
    'status'   { Invoke-Status }
    'help'     { Get-Help $PSCommandPath -Detailed }
    'all'      { Invoke-Status; $null = Invoke-Doctor }
}
