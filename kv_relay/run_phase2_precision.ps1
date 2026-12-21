param([int]$ExistingBf16Pid = 0)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Set-Location -LiteralPath $PSScriptRoot
$runner = (Resolve-Path '..\.latentmas_test\venv\Scripts\python.exe').Path
$env:HF_HOME = (Resolve-Path '..\.latentmas_test\hf').Path
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$root = 'runs/phase2'
$model = 'Qwen/Qwen3-0.6B'
$sampleCount = 30

function Read-RunRows($path) {
    $recordPath = Join-Path $path 'records.jsonl'
    if (Test-Path -LiteralPath $recordPath) {
        Get-Content -LiteralPath $recordPath -Encoding utf8 | ForEach-Object { ConvertFrom-Json -InputObject $_ }
    }
}

function Assert-LocalGpuReady {
    $kernels = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match 'python|jupyter' -and $_.CommandLine -match 'ipykernel_launcher|jupyter-(lab|notebook)|-m jupyter'
    })
    if ($kernels.Count) { throw 'A Jupyter kernel is running. GPU job deferred.' }
    nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
}

function Run-Probe($name, $quant, $sweep, $activePid = 0) {
    $path = Join-Path $root $name
    $folder = New-Item -ItemType Directory -Path $path -Force
    $argsForRun = @('-B', '-X', 'utf8', '-u')
    if ($sweep) {
        $flavor = 'm sweep'
        $argsForRun += @('kv_phase2_msweep.py', '--ms', '10,20,40,80')
        $expected = $sampleCount * 4
    } else {
        $flavor = 'P1-P4'
        $argsForRun += @('kv_phase2.py', '--m', '40', '--thinking', '0', '--seed', '0')
        $expected = $sampleCount
    }
    $argsForRun += @('--model', $model, '--quant', $quant, '--n', $sampleCount, '--max_new', '384', '--out', $path)
    if ($activePid -gt 0) {
        Write-Output "[$name] waiting for existing PID $activePid"
        $active = Get-Process -Id $activePid -ErrorAction SilentlyContinue
        if ($active) { $active.WaitForExit() }
    }
    $rows = @(Read-RunRows $path)
    if (@($rows | Where-Object { $_.error -or $_.skipped }).Count) {
        throw "$name contains failed or skipped samples. Inspect the saved records before resuming."
    }
    if ($rows.Count -lt $expected) {
        if ($activePid -gt 0) { throw "$name ended with $($rows.Count)/$expected records. Check run.log and stderr.log." }
        Assert-LocalGpuReady
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $stdout = Join-Path $folder.FullName "run-$stamp.log"
        $stderr = Join-Path $folder.FullName "stderr-$stamp.log"
        $job = Start-Process -FilePath $runner -ArgumentList $argsForRun -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        $null = $job.Handle
        Write-Output "[$name] $flavor PID=$($job.Id) stdout=$stdout stderr=$stderr"
        if (-not $job.WaitForExit(115 * 60 * 1000)) {
            taskkill.exe /PID $job.Id /T /F
            throw "$name hit the 115-minute per-job limit. Review the partial records before requesting a longer run."
        }
        if ($null -ne $job.ExitCode -and $job.ExitCode -ne 0) { throw "$name exited with code $($job.ExitCode). Check $stderr." }
        $rows = @(Read-RunRows $path)
    }
    if ($sweep) {
        $valid = @($rows | Where-Object { $_.m -in 10,20,40,80 -and $null -ne $_.ok } |
            ForEach-Object { "$($_.idx):$($_.m)" } | Sort-Object -Unique)
    } else {
        $valid = @($rows | Where-Object { $_.e2e.solo -and $_.e2e.m0 -and $_.e2e.full -and $_.e2e.cutZ } |
            Select-Object -ExpandProperty idx -Unique)
    }
    if ($rows.Count -ne $expected -or $valid.Count -ne $expected) {
        throw "$name has $($valid.Count) valid unique results, expected $expected."
    }
    if (-not $sweep) {
        & $runner -B -X utf8 phase2_report.py $path | Set-Content -LiteralPath (Join-Path $path 'summary.txt') -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw "Could not summarize $name." }
    }
    Write-Output "[$name] complete with $expected records"
}

Run-Probe 'gsm8k_0p6b_bf16' 'none' $false $ExistingBf16Pid
Run-Probe 'gsm8k_0p6b_nf4' 'nf4' $false
Run-Probe 'msweep_0p6b_bf16' 'none' $true
Run-Probe 'msweep_0p6b_nf4' 'nf4' $true
& $runner -B -X utf8 phase2_precision_report.py --save
if ($LASTEXITCODE -ne 0) { throw 'Could not compare the precision runs.' }
