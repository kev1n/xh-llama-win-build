$ErrorActionPreference = 'Continue'
$Root = 'C:\llm'
Set-Location $Root
$Model = Join-Path $Root 'MiniCPM5-15B-A2.5B-Q4_K_M.gguf'
$Out = Join-Path $Root 'tune2-results.txt'
$Port = 8090
$M = (Get-ChildItem (Join-Path $Root 'bin-13032') -Recurse -Filter llama-server.exe | Select-Object -First 1).DirectoryName

function Log($s) { Write-Host $s; Add-Content -Path $Out -Value $s }
"MiniCPM5 tuning round 2 $(Get-Date -Format s)" | Set-Content $Out
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force

function RagSec($pp, $tg) { if ($pp -gt 0 -and $tg -gt 0) { return [math]::Round(2446 / $pp + 300 / $tg, 2) } return 9999 }

function Bench($name, $extra, [int]$p = 4096) {
  $base = @('-m', $Model, '-ngl', '99', '-fa', 'on', '-r', '2', '-o', 'json', '-p', "$p", '-n', '128')
  $errFile = Join-Path $Root 'tune2-bench-err.log'
  $jsonFile = Join-Path $Root 'tune2-bench.json'
  $proc = Start-Process -FilePath "$M\llama-bench.exe" -ArgumentList ($base + $extra) -RedirectStandardOutput $jsonFile -RedirectStandardError $errFile -WindowStyle Hidden -PassThru -Wait
  $rows = @()
  try { $rows = (Get-Content $jsonFile -Raw) | ConvertFrom-Json } catch {}
  $pp = 0; $tg = 0
  foreach ($r in $rows) {
    if ([int]$r.n_prompt -gt 0 -and [int]$r.n_gen -eq 0) { $pp = [math]::Round([double]$r.avg_ts, 1) }
    if ([int]$r.n_gen -gt 0 -and [int]$r.n_prompt -eq 0) { $tg = [math]::Round([double]$r.avg_ts, 1) }
  }
  if ($tg -eq 0) {
    $tail = (Get-Content $errFile -Tail 2 -ErrorAction SilentlyContinue) -join ' | '
    Log ("{0,-30} FAILED (exit {1}): {2}" -f $name, $proc.ExitCode, $tail)
    return $null
  }
  $t = RagSec $pp $tg
  if ($p -gt 0) { Log ("{0,-30} pp4096 {1,7}  tg128 {2,5}  rag-total {3,6}s" -f $name, $pp, $tg, $t) } else { Log ("{0,-30} tg128 {1,5}" -f $name, $tg) }
  return @{ pp = $pp; tg = $tg; t = $t }
}

Log ""
Log "== A: batch size and pinned memory (ncmoe 24, 8 threads) =="
$bestA = $null
$variants = @(
  @{ name = 'ub2048 mmap'; ub = '2048'; mmp = '1' },
  @{ name = 'ub2048 no-mmap'; ub = '2048'; mmp = '0' },
  @{ name = 'ub4096 mmap'; ub = '4096'; mmp = '1' },
  @{ name = 'ub4096 no-mmap'; ub = '4096'; mmp = '0' }
)
foreach ($v in $variants) {
  $r = Bench $v.name @('-ncmoe', '24', '-t', '8', '-b', $v.ub, '-ub', $v.ub, '-mmp', $v.mmp)
  if ($r -and (-not $bestA -or $r.t -lt $bestA.t)) { $bestA = @{ t = $r.t; ub = $v.ub; mmp = $v.mmp; name = $v.name } }
}
if (-not $bestA) { $bestA = @{ ub = '2048'; mmp = '1'; name = 'ub2048 mmap' } }
Log "Chosen: $($bestA.name)"

Log ""
Log "== B: CPU threads (writing speed only) =="
$bestT = '8'; $bestTg = 0
foreach ($t in 6, 8, 10, 12, 16, 20) {
  $r = Bench "threads $t" @('-ncmoe', '24', '-t', "$t", '-b', $bestA.ub, '-ub', $bestA.ub, '-mmp', $bestA.mmp) 0
  if ($r -and $r.tg -gt $bestTg) { $bestTg = $r.tg; $bestT = "$t" }
}
Log "Chosen: $bestT threads"

Log ""
Log "== C: experts kept in RAM (-ncmoe, lower = more on GPU) =="
$bestN = '24'; $bestNt = 9999
foreach ($nc in 26, 24, 22, 20, 18) {
  $r = Bench "ncmoe $nc" @('-ncmoe', "$nc", '-t', $bestT, '-b', $bestA.ub, '-ub', $bestA.ub, '-mmp', $bestA.mmp)
  if (-not $r) { break }
  if ($r.t -lt $bestNt) { $bestNt = $r.t; $bestN = "$nc" }
}
Log "Chosen: ncmoe $bestN"

$para = 'Section 4.2 of the operations manual states that all incident tickets must be triaged within two business hours, assigned an owner, and tagged with the affected system, the customer impact level, and the expected resolution window. Escalations to the on-call engineer happen automatically when a ticket marked critical has no owner after thirty minutes. Weekly reviews compare resolution times against the service level targets and record the root cause of every breach. '
$doc = ($para * 28)
$shortBody = @{ messages = @(@{ role = 'user'; content = 'Write a 300-word summary of how photosynthesis works.' }); max_tokens = 400 } | ConvertTo-Json -Depth 5
$ragBody = @{ messages = @(@{ role = 'user'; content = "Document:`n$doc`n`nUsing only the document above, list the rules for incident tickets as 5 bullet points, quoting the exact wording where possible." }); max_tokens = 300 } | ConvertTo-Json -Depth 5

function Test-Server($name, $argList) {
  $errLog = Join-Path $Root "tune2-server-$($name -replace '[^A-Za-z0-9]','_').log"
  $p = Start-Process -FilePath "$M\llama-server.exe" -ArgumentList ($argList + @('--port', "$Port")) -RedirectStandardError $errLog -RedirectStandardOutput "$errLog.out" -WindowStyle Hidden -PassThru
  $ready = $false
  for ($i = 0; $i -lt 150; $i++) {
    Start-Sleep 2
    if ($p.HasExited) { break }
    try { $r = Invoke-WebRequest "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { $ready = $true; break } } catch {}
  }
  if (-not $ready) {
    $tail = (Get-Content $errLog -Tail 3 -ErrorAction SilentlyContinue) -join ' | '
    Log ("{0,-30} FAILED TO START: {1}" -f $name, $tail)
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
    Start-Sleep 3
    return $false
  }
  $uri = "http://127.0.0.1:$Port/v1/chat/completions"
  $ok = $true
  try {
    $null = Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $shortBody -TimeoutSec 600
    $s = (Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $shortBody -TimeoutSec 600).timings
    $g = (Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $ragBody -TimeoutSec 600).timings
    $vram = (& nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits) -replace ' ', ''
    $total = [math]::Round($g.prompt_n / $g.prompt_per_second + $g.predicted_n / $g.predicted_per_second, 1)
    Log ("{0,-30} write {1,5}  rag-write {2,5}  rag-read {3,6}  rag-total {4,5}s  vram {5} MiB" -f $name, [math]::Round($s.predicted_per_second, 1), [math]::Round($g.predicted_per_second, 1), [math]::Round($g.prompt_per_second, 1), $total, $vram)
  } catch {
    Log ("{0,-30} REQUEST FAILED: {1}" -f $name, $_.Exception.Message)
    $ok = $false
  }
  Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  Start-Sleep 4
  return $ok
}

Log ""
Log "== D: real server check (16K context, baseline vs tuned) =="
$common = @('-m', $Model, '-ngl', '99', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-c', '16384', '-np', '1', '--jinja', '--reasoning', 'off', '--temp', '0.7', '--top-p', '0.8', '--top-k', '20', '--min-p', '0', '--presence-penalty', '1.5')
$null = Test-Server 'baseline' ($common + @('-ncmoe', '24', '-t', '8', '-b', '2048', '-ub', '2048'))
$final = $null
foreach ($nc in ([int]$bestN)..28) {
  if ($nc % 2 -ne [int]$bestN % 2) { continue }
  $tuned = @('-ncmoe', "$nc", '-t', $bestT, '-b', $bestA.ub, '-ub', $bestA.ub)
  if ($bestA.mmp -eq '0') { $tuned += '--no-mmap' }
  if (Test-Server "tuned ncmoe $nc" ($common + $tuned)) { $final = $tuned; break }
}

Log ""
Log "== E: DSpark draft with sysmem fallback off =="
$Draft = Join-Path $Root 'MiniCPM5-15B-A2.5B-DSpark.gguf'
$dsBase = @('-t', $bestT, '-b', $bestA.ub, '-ub', $bestA.ub)
if ($bestA.mmp -eq '0') { $dsBase += '--no-mmap' }
foreach ($nc in 26, 28) {
  foreach ($n in 3, 4) {
    $null = Test-Server "dspark n$n ncmoe $nc" ($common + $dsBase + @('-ncmoe', "$nc", '-md', $Draft, '--spec-type', 'draft-dspark', '--spec-draft-p-min', '0', '-ngld', '99', '--spec-draft-n-max', "$n"))
  }
}

Log ""
if ($final) {
  Log "Server command:"
  Log ("& `"$M\llama-server.exe`" " + (($common + $final + @('--port', '8080')) -join ' '))
} else {
  Log "Tuned config did not run in the server; keep the baseline command."
}
Log "Saved to $Out"
