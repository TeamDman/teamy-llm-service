# SPDX-License-Identifier: MPL-2.0
# Start in the benchmark's repository. Monitor the exact executable and GPU 0.
# GPU measurements are device totals. Only the benchmark's own processes are stopped.
#Requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Label,
    [Parameter(Mandatory)][string]$Target,
    [Parameter(Mandatory)][string]$Script,
    [string]$Python = 'python.exe',
    # Optional device-wide floor, including when WDDM hides another PID.
    [uint32]$ReserveMiB = 0,
    [string[]]$Parameters = @()
)
$ErrorActionPreference = 'Stop'
$cwd = (Get-Location).ProviderPath
$gpuLog = [IO.Path]::GetFullPath("$Label.vram.csv", $cwd)
$hostLog = [IO.Path]::GetFullPath("$Label.process.csv", $cwd)
$pythonPath = (Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
# Match Path.resolve() in the runner, including linked parent directories.
$targetPath = (Resolve-Path -LiteralPath $Target).ProviderPath
$resolved = & $pythonPath -I -B -c 'import json, pathlib, sys; print(json.dumps(str(pathlib.Path(sys.argv[1]).resolve(strict=True))))' $targetPath
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve benchmark executable (Python exited $LASTEXITCODE)" }
$exe = $resolved | ConvertFrom-Json
$name = [IO.Path]::GetFileNameWithoutExtension($exe)
$rows = [Collections.Generic.List[object]]::new()
$slot = [Threading.Mutex]::new($false, 'Local\TeamyInferenceBenchmarkGpu0')
$owned = $false
$started = $false
$probe = $null
$err = $null
$run = [Diagnostics.Process]::new()
try {
    try {
        $owned = $slot.WaitOne(0)
    } catch [Threading.AbandonedMutexException] {
        $owned = $true
        Write-Warning 'Previous GPU monitor exited unexpectedly. Benchmark will recheck device availability.'
    }
    if (-not $owned) { throw 'Another inference benchmark is running' }
    foreach ($path in @($Label, $gpuLog, $hostLog)) {
        if (Test-Path -LiteralPath $path) { throw "Results already exist at $path" }
    }
    $run.StartInfo.FileName = $pythonPath
    $run.StartInfo.UseShellExecute = $false
    $run.StartInfo.CreateNoWindow = $true
    $run.StartInfo.WorkingDirectory = $cwd
    $run.StartInfo.RedirectStandardOutput = $true
    $run.StartInfo.RedirectStandardError = $true
    foreach ($item in (@('-I', '-B', (Resolve-Path -LiteralPath $Script).ProviderPath, '--exe', $exe, '--out', $Label) + $Parameters)) {
        $run.StartInfo.ArgumentList.Add($item)
    }
    $probe = Start-Process -WindowStyle Hidden -PassThru -FilePath (Get-Command nvidia-smi.exe).Source -ArgumentList @(
        '-i', '0', '--query-gpu=timestamp,memory.used,utilization.gpu,clocks.gr,power.draw,temperature.gpu',
        '--format=csv,noheader,nounits', '--loop-ms=100'
    ) -RedirectStandardOutput $gpuLog
    $started = $run.Start()
    if (-not $started) { throw 'Could not start benchmark' }
    $guard = [Diagnostics.Stopwatch]::StartNew()
    $owners = [Collections.Generic.HashSet[int]]::new()
    $out = $run.StandardOutput.ReadToEndAsync()
    $err = $run.StandardError.ReadToEndAsync()
    while (-not $run.WaitForExit(95)) {
        foreach ($process in (Get-Process -Name $name -ErrorAction SilentlyContinue)) {
            try {
                if ($process.Path -eq $exe -and $process.StartTime -ge $run.StartTime -and -not $process.HasExited) {
                    [void]$owners.Add($process.Id)
                    $rows.Add([pscustomobject]@{
                        time = [DateTime]::Now.ToString('o')
                        pid = $process.Id
                        rss = $process.WorkingSet64
                        peak = $process.PeakWorkingSet64
                        private = $process.PrivateMemorySize64
                    })
                }
            } catch [InvalidOperationException] {
                # A very short-lived client can exit between two counter reads.
                Write-Verbose "Skipped a sample for $name. $($_.Exception.Message)"
            } catch {
                # Do not query the process again if the OS denied access.
                Write-Warning "Sample failed for $name. $($_.Exception.Message)"
            } finally {
                $process.Dispose()
            }
        }
        # Recheck during long runs too. WDDM also lists ordinary C+G desktop
        # applications. Do not store the general list of process names.
        if ($guard.Elapsed.TotalSeconds -ge 1) {
            $raw = & nvidia-smi.exe -q -x -i 0 2>&1 | Out-String
            $code = $LASTEXITCODE
            if ($code -ne 0) {
                # Keep the driver diagnostic without echoing an XML process inventory.
                $detail = ($raw -split '<', 2)[0].Trim()
                throw "GPU 0 probe exited $code. $detail"
            }
            try {
                $snapshot = [xml]$raw
            } catch {
                throw "Invalid GPU 0 response. $($_.Exception.GetBaseException().Message)"
            }
            if (-not $snapshot.nvidia_smi_log.gpu) { throw 'GPU 0 missing from monitoring response' }
            if ($ReserveMiB) {
                $free = [uint32]($snapshot.nvidia_smi_log.gpu.fb_memory_usage.free -split ' ')[0]
                if ($free -lt $ReserveMiB) {
                    throw "Only $free MiB free on GPU 0. Yielding to preserve the $ReserveMiB MiB reserve."
                }
            }
            foreach ($entry in $snapshot.nvidia_smi_log.gpu.processes.process_info) {
                if ($null -eq $entry) { continue }
                $other = [IO.Path]::GetFileName([string]$entry.process_name)
                if ($entry.type -ne 'C' -and $other -notin @('teamy-llm.exe', 'teamy-embedding-gemma2.exe',
                        'teamy-tts.exe', 'vmmemwsl', 'vmmem', 'wslhost.exe')) { continue }
                # A child may have started since the last host sample.
                $owner = Get-Process -Id $entry.pid -ErrorAction SilentlyContinue
                if ($owner) {
                    try {
                        if ($owner.Path -eq $exe -and $owner.StartTime -ge $run.StartTime) { continue }
                    } catch {
                        Write-Warning "Could not identify sampled GPU PID $($entry.pid). $($_.Exception.Message)"
                    } finally {
                        $owner.Dispose()
                    }
                }
                # WDDM can still report a process that exited between samples.
                # Only accept a vanished PID observed at the exact path during
                # this guard interval. A live, recycled PID must match above.
                if (-not $owner -and $owners.Contains([int]$entry.pid)) { continue }
                throw "Yielding GPU 0 to another compute process (PID $($entry.pid)). Discard this partial run."
            }
            $owners.Clear()
            $guard.Restart()
        }
    }
    $out.GetAwaiter().GetResult()
    $diagnostic = $err.GetAwaiter().GetResult()
    $err = $null
    if ($run.ExitCode -ne 0) { throw "Benchmark exited $($run.ExitCode). $($diagnostic.TrimEnd())" }
    if ($diagnostic) { [Console]::Error.Write($diagnostic) }
    if ($probe.HasExited) { throw "GPU probe exited early with status $($probe.ExitCode)" }
    if (-not $rows.Count) { throw 'No matching process samples' }
} finally {
    try {
        # On contention or a monitor failure, stop only the Python runner we
        # just started and its private children. Never target the other PID.
        if ($started -and -not $run.HasExited) {
            $run.Kill($true)
            $run.WaitForExit()
        }
    } finally {
        try {
            if ($probe) {
                if (-not $probe.HasExited) { $probe.Kill(); $probe.WaitForExit() }
                $probe.Dispose()
            }
            if ($rows.Count) { $rows | Export-Csv -NoTypeInformation -LiteralPath $hostLog }
            if ($err -and $err.IsCompletedSuccessfully -and $err.Result) {
                [Console]::Error.Write($err.Result)
            }
        } finally {
            $run.Dispose()
            if ($owned) { $slot.ReleaseMutex() }
            $slot.Dispose()
        }
    }
}
