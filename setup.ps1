$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Test-Python312([string]$Command, [string[]]$Arguments) {
    try {
        & $Command @Arguments -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" 2>$null
        return $LASTEXITCODE -eq 0
    }
    catch {
        return $false
    }
}

$PortablePython = Join-Path $PSScriptRoot ".runtime\python312\python.exe"
$OnScreenPython = $null

if ((Test-Path -LiteralPath $PortablePython) -and (Test-Python312 $PortablePython @())) {
    $OnScreenPython = $PortablePython
    Write-Host "Using the project-local Python 3.12 runtime." -ForegroundColor Cyan
}

if ($null -eq $OnScreenPython) {
    $PythonCommand = $null
    $PythonArguments = @()

    $Launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $Launcher -and (Test-Python312 $Launcher.Source @("-3.12"))) {
        $PythonCommand = $Launcher.Source
        $PythonArguments = @("-3.12")
    }

    if ($null -eq $PythonCommand) {
        $Python = Get-Command python -ErrorAction SilentlyContinue
        if ($null -ne $Python -and (Test-Python312 $Python.Source @())) {
            $PythonCommand = $Python.Source
        }
    }

    if ($null -eq $PythonCommand) {
        throw "Python 3.12 (64-bit) was not found. Install it from python.org, then run Install.bat again."
    }

    $OnScreenPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    $VenvIsHealthy = (Test-Path -LiteralPath $OnScreenPython) -and (Test-Python312 $OnScreenPython @())
    if (-not $VenvIsHealthy) {
        Write-Host "Creating a clean Python 3.12 environment..." -ForegroundColor Cyan
        & $PythonCommand @PythonArguments -m venv --clear .venv
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create the Python environment."
        }
    }
}

& $OnScreenPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "Could not update the Python installer tools."
}
& $OnScreenPython -m pip install --no-build-isolation -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Could not install OnScreenTL dependencies."
}

Write-Host ""
Write-Host "OnScreenTL is installed. Double-click Start-OnScreenTL.bat to run it." -ForegroundColor Green
