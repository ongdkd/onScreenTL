$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Test-Python312([string]$Command, [string[]]$Arguments) {
    try {
        & $Command @Arguments -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)" 2>$null
        return $LASTEXITCODE -eq 0
    }
    catch {
        return $false
    }
}

function Find-Python312 {
    $Launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $Launcher -and (Test-Python312 $Launcher.Source @("-3.12"))) {
        return @($Launcher.Source, "-3.12")
    }

    $Python = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $Python -and (Test-Python312 $Python.Source @())) {
        return @($Python.Source)
    }

    $KnownLocations = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:ProgramFiles "Python312\python.exe")
    )
    foreach ($Location in $KnownLocations) {
        if ((Test-Path -LiteralPath $Location) -and (Test-Python312 $Location @())) {
            return @($Location)
        }
    }

    return @()
}

$PortablePython = Join-Path $PSScriptRoot ".runtime\python312\python.exe"
$OnScreenPython = $null

if ((Test-Path -LiteralPath $PortablePython) -and (Test-Python312 $PortablePython @())) {
    $OnScreenPython = $PortablePython
    Write-Host "Using the project-local Python 3.12 runtime." -ForegroundColor Cyan
}

if ($null -eq $OnScreenPython) {
    $PythonInvocation = @(Find-Python312)
    if ($PythonInvocation.Count -eq 0) {
        $Winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($null -eq $Winget) {
            throw "Python 3.12 is required, and Windows Package Manager (winget) was not found. Install Python 3.12 (64-bit) from python.org, then run Install.bat again."
        }

        Write-Host "Python 3.12 was not found. Installing it now..." -ForegroundColor Cyan
        & $Winget.Source install --id Python.Python.3.12 --exact --scope user --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) {
            throw "Windows Package Manager could not install Python 3.12."
        }

        $PythonInvocation = @(Find-Python312)
        if ($PythonInvocation.Count -eq 0) {
            throw "Python 3.12 was installed but could not be located. Close this window and run Install.bat again."
        }
    }

    $PythonCommand = $PythonInvocation[0]
    $PythonArguments = @($PythonInvocation | Select-Object -Skip 1)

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
