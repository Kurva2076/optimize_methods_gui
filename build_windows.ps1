
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# Поиск существующего виртуального окружения
$python = $null

$venvPaths = @(
    '.venv\Scripts\python.exe',
    'venv\Scripts\python.exe'
)

foreach ($path in $venvPaths) {
    $candidate = Join-Path $PSScriptRoot $path

    if (Test-Path $candidate) {
        $python = $candidate
        Write-Host "Found virtual environment: $path"
        break
    }
}

# Если окружение не найдено — создаём .venv
if (-not $python) {
    Write-Host 'Virtual environment not found. Creating .venv...'

    py -3.12 -m venv .venv

    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

    if (-not (Test-Path $python)) {
        throw 'Failed to create virtual environment!'
    }
}

& $python -m pip install --upgrade pip
& $python -m pip install -r requirements.txt pyinstaller

& $python -m PyInstaller `
    --clean `
    --noconfirm `
    --onefile `
    --windowed `
    --name PointCloudMLStudio `
    --add-data 'assets;assets' `
    --add-data 'hpo_core;ml_runtime/hpo_core' `
    --add-data 'hpo_pointnet.py;ml_runtime' `
    --add-data 'predict_scene.py;ml_runtime' `
    --add-data 'fuse_scene.py;ml_runtime' `
    --add-data 'fusion_inference.py;ml_runtime' `
    --add-data 'compare_scene.py;ml_runtime' `
    --add-data 'run_all.py;ml_runtime' `
    --add-data 'run_all.cmd;ml_runtime' `
    --add-data 'run_all.ps1;ml_runtime' `
    --add-data 'run_all.sh;ml_runtime' `
    --add-data 'summary_report.py;ml_runtime' `
    --add-data 'mlstudio_engine_checks.py;ml_runtime' `
    --add-data 'setup_ml_environment.ps1;.' `
    --add-data 'setup_ml_environment.cmd;.' `
    --collect-all laspy `
    --collect-all lazrs `
    main.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

Write-Host ''
Write-Host 'Windows executable is ready:' (Join-Path $PSScriptRoot 'dist\PointCloudMLStudio.exe')
