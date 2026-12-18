$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\final | Out-Null
Start-Transcript -Path results\final\run_log.txt -Force | Out-Null
try {
    $t0 = Get-Date
    "Start: $t0"
    & $py run_all.py --data-dir data --out results\final --threads 1 2 4 8 16 --rounds 5 --seed 0 --skip-train
    if ($LASTEXITCODE -ne 0) { throw "run_all.py failed (exit code $LASTEXITCODE)." }
    "DONE. elapsed: $((Get-Date) - $t0)"
} finally {
    Stop-Transcript | Out-Null
}
