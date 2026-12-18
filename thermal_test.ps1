param(
    [int]$IdleMin = 5,
    [int]$StressMin = 5,
    [int]$Cycles = 2,
    [double]$MaxColdStartC = 60.0
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$Out = "results\thermal"
function Check { if ($LASTEXITCODE -ne 0) { throw "A step failed (exit code $LASTEXITCODE). Stopping." } }
function Get-ThermalSnapshot {
    $perf = $null; $temps = @()
    try { $perf = [double](Get-Counter '\Processor Information(_Total)\% Processor Performance' -ErrorAction Stop).CounterSamples[0].CookedValue } catch {}
    try {
        $temps = @(Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop |
            ForEach-Object { [math]::Round(($_.CounterSamples.CookedValue - 273.15), 1) })
    } catch {}
    [pscustomobject]@{
        Time = Get-Date
        PerfPct = $perf
        TempsC = $temps
        MaxTempC = if ($temps.Count -gt 0) { [double]($temps | Measure-Object -Maximum).Maximum } else { $null }
    }
}
function Format-Snapshot($label, $s) {
    $perf = if ($null -ne $s.PerfPct) { "{0:N0}" -f $s.PerfPct } else { "n/a" }
    $temps = if ($s.TempsC.Count -gt 0) { ($s.TempsC | ForEach-Object { "{0:N0}C" -f $_ }) -join " " } else { "n/a" }
    "[{0}] {1} | CPU performance %: {2} | thermal zones: {3}" -f $label, $s.Time.ToString("T"), $perf, $temps
}
function Snap($label) {
    $s = Get-ThermalSnapshot
    Format-Snapshot $label $s
}
function Wait-For-ColdBaseline {
    param([int]$MaxWaitMin = 15, [double]$MaxC = 60.0)
    $deadline = (Get-Date).AddMinutes($MaxWaitMin)
    while ($true) {
        $s = Get-ThermalSnapshot
        Snap "cold-check"
        if ($null -eq $s.MaxTempC) {
            Write-Warning "No thermal-zone counters available; cannot verify cold baseline temperature. Continuing."
            return
        }
        if ($s.MaxTempC -le $MaxC) {
            "Cold baseline OK: max thermal zone $($s.MaxTempC)C <= $MaxC C"
            return
        }
        if ((Get-Date) -ge $deadline) {
            throw "Cold baseline still too hot after ${MaxWaitMin} min (max thermal zone $($s.MaxTempC)C > $MaxC C). Let the machine cool and rerun."
        }
        "Too hot for a cold run ($($s.MaxTempC)C > $MaxC C). Waiting 60s..."
        Start-Sleep -Seconds 60
    }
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
    "Thermal test config: IdleMin=$IdleMin StressMin=$StressMin Cycles=$Cycles MaxColdStartC=$MaxColdStartC"
    for ($i = 1; $i -le $Cycles; $i++) {
        "=== Cycle ${i}: idle $IdleMin min, then COLD run ==="
        Start-Sleep -Seconds ($IdleMin * 60)
        Wait-For-ColdBaseline -MaxWaitMin ([Math]::Max(5, $IdleMin)) -MaxC $MaxColdStartC
        Bench "cold_$i"
        "=== Cycle ${i}: CPU stress $StressMin min, then HOT run ==="
        & $py src\stress_cpu.py ($StressMin * 60); Check
        Snap "after stress"
        Bench "hot_$i"
    }
    & $py src\compare_thermal.py --dir $Out --out "$Out\thermal_compare.json"; Check
    "DONE"
} finally {
    Stop-Transcript | Out-Null
}
