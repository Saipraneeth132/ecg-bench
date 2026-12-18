param([string]$Name = "run3")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$Out = "results\sessions\$Name"
New-Item -ItemType Directory -Force $Out | Out-Null
Start-Transcript -Path "$Out\run_log.txt" -Force | Out-Null
try {
    $t0 = Get-Date
    "Start: $t0"
    "Power scheme: $((powercfg /getactivescheme) -join ' ')"
    "Battery status (2 = plugged in): $((Get-CimInstance Win32_Battery).BatteryStatus)"
    & $py run_all.py --data-dir data --out $Out --threads 1 2 4 8 16 --rounds 5 --seed 0 --skip-train
    if ($LASTEXITCODE -ne 0) { throw "run_all.py failed (exit code $LASTEXITCODE)." }
    "DONE. elapsed: $((Get-Date) - $t0)"
} finally {
    Stop-Transcript | Out-Null
}
