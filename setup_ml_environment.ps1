param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectRoot,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
$VenvRoot = Join-Path $ProjectRoot '.venv311'
$Python = Join-Path $VenvRoot 'Scripts\python.exe'

[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = '1'
$env:PYTHON_MANAGER_AUTOMATIC_INSTALL = 'false'
$Runtime = Join-Path $env:LOCALAPPDATA 'PointCloud\Python\cpython-3.11.18-20261215'
$Portable = Join-Path $Runtime 'python.exe'

function Invoke-Checked {
    param([string]$Program)
    & $Program @args
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $Program $args"
    }
}

function Test-Python311 {
    param([string]$Program, [string[]]$Selector = @())
    if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) { return $false }
    # Missing versions and stale venv launchers can write to stderr in Windows PowerShell.
    $ErrorActionPreference = 'Continue'
    try {
        & $Program @Selector -I -c "import sys,struct,venv,ensurepip; sys.exit(0 if sys.version_info[:2]==(3,11) and struct.calcsize('P')==8 else 1)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function Install-PortablePython {
    $Url = 'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz'
    $Sha256 = '6d08094757f2f7a0dc7bd6f64bdbd4cab2210c4ba203344cd496b1d506c0379e'
    $Tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    if (-not (Test-Path -LiteralPath $Tar)) { throw 'Windows tar.exe is required to unpack Python.' }
    $Stage = "$Runtime.tmp-$([guid]::NewGuid().ToString('N'))"
    $Archive = Join-Path $Stage 'python.tar.gz'
    [IO.Directory]::CreateDirectory($Stage) | Out-Null
    try {
        Write-Output '=== Downloading Python 3.11.18 x64'
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Archive -TimeoutSec 240
        # Get-FileHash may be unavailable in a minimal PowerShell session.
        $Hasher = [Security.Cryptography.SHA256]::Create()
        $Stream = [IO.File]::OpenRead($Archive)
        try {
            $Digest = [BitConverter]::ToString($Hasher.ComputeHash($Stream)).Replace('-', '')
        } finally {
            $Stream.Dispose()
            $Hasher.Dispose()
        }
        if ($Digest -ne $Sha256) {
            throw 'Python archive SHA256 mismatch. Installation cancelled.'
        }
        Write-Output '=== Extracting Python'
        Invoke-Checked $Tar -xzf $Archive -C $Stage
        if (-not (Test-Python311 (Join-Path $Stage 'python\python.exe'))) {
            throw 'Downloaded Python failed the startup check.'
        }
        if (Test-Python311 $Portable) { return }
        if (Test-Path -LiteralPath $Runtime) {
            [IO.Directory]::Move($Runtime, "$Runtime.old-$([guid]::NewGuid().ToString('N'))")
        }
        [IO.Directory]::Move((Join-Path $Stage 'python'), $Runtime)
    } finally {
        Remove-Item -LiteralPath $Stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Output "=== ML Studio environment: $ProjectRoot"
if (-not (Test-Python311 $Python)) {
    $Base = $Portable
    $Selector = @()
    if (-not (Test-Python311 $Base)) {
        $Base = $null
        foreach ($Candidate in (Get-Command python.exe,py.exe -All -CommandType Application -ErrorAction SilentlyContinue)) {
            if ($Candidate.Path -like '*\WindowsApps\*') { continue }
            $Options = @()
            if ($Candidate.Name -eq 'py.exe') { $Options = @('-3.11') }
            if (Test-Python311 $Candidate.Path $Options) {
                $Base = $Candidate.Path
                $Selector = $Options
                break
            }
        }
        if (-not $Base) {
            Install-PortablePython
            $Base = $Portable
        }
    }
    if (Test-Path -LiteralPath $VenvRoot) {
        if (-not (Test-Path -LiteralPath (Join-Path $VenvRoot 'pyvenv.cfg'))) {
            throw "Cannot replace unrecognized folder: $VenvRoot"
        }
        $Backup = "$VenvRoot.old-$([guid]::NewGuid().ToString('N'))"
        Write-Output "=== Backing up incompatible environment to $Backup"
        [IO.Directory]::Move($VenvRoot, $Backup)
    }
    Write-Output "=== Creating .venv311 using $Base"
    Invoke-Checked $Base @Selector -I -X utf8 -m venv $VenvRoot
}
Invoke-Checked $Python -I -X utf8 -m ensurepip --upgrade

$Build = 'cpu'
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    & nvidia-smi | Out-Null
    if ($LASTEXITCODE -eq 0) { $Build = 'cu128' }
}

Write-Output "=== Installing PyTorch 2.8.0 ($Build)"
Invoke-Checked $Python -I -X utf8 -m pip install --upgrade pip
$PipMode = @()
if ($Force) { $PipMode += '--force-reinstall' }
Invoke-Checked $Python -I -X utf8 -m pip install @PipMode 'torch==2.8.0' --index-url "https://download.pytorch.org/whl/$Build"
Write-Output '=== Installing PyG and ML packages'
Invoke-Checked $Python -I -X utf8 -m pip install @PipMode --no-index pyg-lib -f "https://data.pyg.org/whl/torch-2.8.0+$Build.html"
Invoke-Checked $Python -I -X utf8 -m pip install @PipMode 'torch-geometric' 'torch-pointcloud==0.0.16' 'optuna' 'numpy' 'scipy'

Write-Output '=== Verifying packages'
Invoke-Checked $Python -I -c "import torch,pyg_lib,torch_geometric,torch_pointcloud,optuna,numpy,scipy; print('torch',torch.__version__,'cuda',torch.cuda.is_available()); print('optuna',optuna.__version__,'numpy',numpy.__version__)"

$Status = @{
    python = $Python
    build = $Build
    installed_at = (Get-Date).ToString('o')
}
$Status | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $ProjectRoot '.mlstudio-environment.json')
Write-Output '=== ML Studio environment is ready'
