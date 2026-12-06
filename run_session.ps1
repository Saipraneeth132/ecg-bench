param([string]$Name = "run3")
$ErrorActionPreference = "Stop"
Set-Location C:\projects\ecg-bench
$py = ".\.venv\Scripts\python.exe"
$Out = "results\sessions\$Name"
$T = "1","2","4","8","16"
$B = "1","2","4","8","16","32","64","128","256","512"
function Mem { $o = Get-CimInstance Win32_OperatingSystem; "{0:N0}%" -f (100 * (1 - $o.FreePhysicalMemory / $o.TotalVisibleMemorySize)) }
function Check { if ($LASTEXITCODE -ne 0) { throw "A step failed (exit code $LASTEXITCODE). Stopping." } }
New-Item -ItemType Directory -Force $Out | Out-Null
Start-Transcript -Path "$Out\run_log.txt" -Force | Out-Null
try {
    $t0 = Get-Date
    "Start: $t0 | memory in use: $(Mem)"
    "Power scheme: $((powercfg /getactivescheme) -join ' ')"
    "Battery status (2 = plugged in): $((Get-CimInstance Win32_Battery).BatteryStatus)"
    & $py src\measure_peaks.py --out "$Out\peaks_cpu.json"; Check
    & $py src\bench_cpu.py --threads $T --batches $B --rounds 5 --no_profile --peaks "$Out\peaks_cpu.json" --out "$Out\pytorch.json"; Check
    & $py src\bench_ort.py --threads $T --batches $B --rounds 5 --torch_json "$Out\pytorch.json" --out "$Out\ort.json"; Check
    & $py src\bench_ov.py --cpu_threads $T --rounds 5 --out "$Out\ov.json"; Check
    & $py src\measure_peaks.py --out "$Out\peaks_end.json"; Check
    & $py src\make_report.py --dir $Out; Check
    "DONE. Memory in use: $(Mem) | elapsed: $((Get-Date) - $t0)"
} finally {
    Stop-Transcript | Out-Null
}