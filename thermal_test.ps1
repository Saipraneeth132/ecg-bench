param([int]$IdleMin = 5, [int]$StressMin = 5, [int]$Cycles = 2)
$ErrorActionPreference = "Stop"
Set-Location C:\projects\ecg-bench
$py = ".\.venv\Scripts\python.exe"
$Out = "results\thermal"
function Check { if ($LASTEXITCODE -ne 0) { throw "A step failed (exit code $LASTEXITCODE). Stopping." } }
function Snap($label) {
    $perf = "n/a"; $temps = "n/a"
    try { $perf = "{0:N0}" -f (Get-Counter '\Processor Information(_Total)\% Processor Performance' -ErrorAction Stop).CounterSamples[0].CookedValue } catch {}
    try { $temps = ((Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples | ForEach-Object { "{0:N0}C" -f ($_.CookedValue - 273.15) }) -join " " } catch {}
    "[{0}] {1} | CPU performance %: {2} | thermal zones: {3}" -f $label, (Get-Date -Format T), $perf, $temps
}
function Bench($name) {
    Snap "$name before"
    & $py src\bench_ov.py --devices GPU NPU --batches 1 16 64 256 512 --rounds 5 --out "$Out\bench_$name.json"; Check
    Snap "$name after"
    & $py src\measure_peaks.py --out "$Out\peak_$name.json"; Check
}
New-Item -ItemType Directory -Force $Out | Out-Null
Start-Transcript -Path "$Out\thermal_log.txt" -Force | Out-Null
try {
    for ($i = 1; $i -le $Cycles; $i++) {
        "=== Cycle ${i}: idle $IdleMin min, then COLD run ==="
        Start-Sleep -Seconds ($IdleMin * 60)
        Bench "cold_$i"
        "=== Cycle ${i}: CPU stress $StressMin min, then HOT run ==="
        & $py src\stress_cpu.py ($StressMin * 60); Check
        Snap "after stress"
        Bench "hot_$i"
    }
    "DONE"
} finally {
    Stop-Transcript | Out-Null
}