$ErrorActionPreference = "Stop"
Set-Location C:\projects\ecg-bench
$py = ".\.venv\Scripts\python.exe"
$T = "1","2","4","8","16"
$B = "1","2","4","8","16","32","64","128","256","512"
function Mem { $o = Get-CimInstance Win32_OperatingSystem; "{0:N0}%" -f (100 * (1 - $o.FreePhysicalMemory / $o.TotalVisibleMemorySize)) }
function Check { if ($LASTEXITCODE -ne 0) { throw "A step failed (exit code $LASTEXITCODE). Stopping." } }
New-Item -ItemType Directory -Force results\final | Out-Null
Start-Transcript -Path results\final\run_log.txt -Force | Out-Null
try {
    $t0 = Get-Date
    "Start: $t0 | memory in use: $(Mem)"
    & $py src\measure_peaks.py --out results\final\peaks_cpu.json; Check
    & $py src\bench_cpu.py --threads $T --batches $B --rounds 5 --no_profile --peaks results\final\peaks_cpu.json --out results\final\pytorch.json; Check
    & $py src\bench_ort.py --threads $T --batches $B --rounds 5 --torch_json results\final\pytorch.json --out results\final\ort.json; Check
    & $py src\bench_ov.py --cpu_threads $T --rounds 5 --out results\final\ov.json; Check
    & $py src\make_report.py --dir results\final; Check
    "DONE. Memory in use: $(Mem) | elapsed: $((Get-Date) - $t0)"
} finally {
    Stop-Transcript | Out-Null
}