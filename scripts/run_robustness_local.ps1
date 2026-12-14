[CmdletBinding()]
param(
    [ValidateRange(1, 64)][int]$CpuThreads = 2,
    [string]$OutputDirectory,
    [switch]$Offline,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
$previousCache = $env:HF_HOME
$previousOffline = $env:HF_HUB_OFFLINE
$previousResults = $env:EMOTION_ROBUSTNESS_RESULTS
$previousMpl = $env:MPLCONFIGDIR
$lock = $null
try {
    if (-not $OutputDirectory) {
        $OutputDirectory = if ($Smoke) { 'results/robustness/smoke' } else { 'results/robustness' }
    }
    $output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
    if ($Smoke -and $output -eq (Join-Path $root 'results\robustness')) {
        throw 'Choose an isolated output directory for smoke mode.'
    }
    if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $root 'data\hf-cache' }
    if ($Offline) { $env:HF_HUB_OFFLINE = '1' }
    $env:EMOTION_ROBUSTNESS_RESULTS = $output
    $env:MPLCONFIGDIR = Join-Path $output 'mpl-cache'
    $logDir = Join-Path $output 'logs'
    $null = New-Item -ItemType Directory -Path $logDir -Force
    $lock = [IO.File]::Open((Join-Path $output '.run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $total = [Diagnostics.Stopwatch]::StartNew()
    Get-Command conda -ErrorAction Stop | Out-Null

    function Invoke-RobustnessStep {
        param([string]$Name, [string[]]$PythonArgs)
        $log = Join-Path $logDir "$stamp-$Name.log"
        $timer = [Diagnostics.Stopwatch]::StartNew()
        Write-Host "Starting $Name ($log)"
        # Conda and datasets emit informational messages on standard error.
        $ErrorActionPreference = 'Continue'
        conda run --no-capture-output -n emotions-dl python -u @PythonArgs 2>&1 |
            ForEach-Object { "$_" } | Tee-Object -FilePath $log | Out-Host
        $code = $LASTEXITCODE
        if ($code -ne 0) { throw "$Name failed with exit code $code. See $log" }
        Write-Host "$Name finished in $($timer.Elapsed.ToString('hh\:mm\:ss'))"
    }

    $common = @('--cpu-threads', "$CpuThreads", '--output-dir', $output)
    $trainingArgs = if ($Smoke) { $common + '--smoke' } else { $common }
    Invoke-RobustnessStep 'preflight' (@('scripts/train_robustness.py', '--preflight') + $trainingArgs)
    foreach ($arm in 'T18A', 'T18B', 'T18C', 'T18D') {
        Invoke-RobustnessStep $arm (@('scripts/train_robustness.py', '--configuration', $arm) + $trainingArgs)
    }
    if (-not $Smoke) {
        Invoke-RobustnessStep 'evaluation' (@('-m', 'scripts.evaluate_robustness') + $common)
        Invoke-RobustnessStep 'notebook' @(
            '-m', 'nbconvert', '--to', 'notebook', '--execute', '--ExecutePreprocessor.timeout=600',
            '--ExecutePreprocessor.kernel_name=python3', '--output-dir', $output,
            '--output', '08_robustness_analysis.executed.ipynb', 'notebooks/08_robustness_analysis.ipynb'
        )
    }
    Write-Host "Finished in $($total.Elapsed.ToString('hh\:mm\:ss')). Results in $output"
}
finally {
    if ($lock) { $lock.Dispose() }
    $env:HF_HOME = $previousCache
    $env:HF_HUB_OFFLINE = $previousOffline
    $env:EMOTION_ROBUSTNESS_RESULTS = $previousResults
    $env:MPLCONFIGDIR = $previousMpl
    Pop-Location
}
