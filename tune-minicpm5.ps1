param([int]$Ub = 0)
$ErrorActionPreference = 'Continue'
$Root = 'C:\llm'
Set-Location $Root
$Build = 'b13032'
$BinDir = Join-Path $Root "bin-$($Build.TrimStart('b'))"
$Model = Join-Path $Root 'MiniCPM5-15B-A2.5B-Q4_K_M.gguf'
$Draft = Join-Path $Root 'MiniCPM5-15B-A2.5B-DSpark.gguf'
$Out = Join-Path $Root 'tune-results.txt'
$Port = 8090

function Log($s) { Write-Host $s; Add-Content -Path $Out -Value $s }

"MiniCPM5 tuning run $(Get-Date -Format s)" | Set-Content $Out

if (-not (Test-Path (Join-Path $BinDir 'llama-server.exe')) -and -not (Get-ChildItem $BinDir -Recurse -Filter llama-server.exe -ErrorAction SilentlyContinue)) {
  Log "Downloading llama.cpp $Build"
  curl.exe -fL -o "llama-$Build.zip" "https://github.com/ggml-org/llama.cpp/releases/download/$Build/llama-$Build-bin-win-cuda-12.4-x64.zip"
  curl.exe -fL -o "cudart-$Build.zip" "https://github.com/ggml-org/llama.cpp/releases/download/$Build/cudart-llama-bin-win-cuda-12.4-x64.zip"
  Expand-Archive "llama-$Build.zip" -DestinationPath $BinDir -Force
  Expand-Archive "cudart-$Build.zip" -DestinationPath $BinDir -Force
}
$M = (Get-ChildItem $BinDir -Recurse -Filter llama-server.exe | Select-Object -First 1).DirectoryName
if (-not (Test-Path $Model)) { curl.exe -fL -C - -o $Model https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf }
if (-not (Test-Path $Draft)) { curl.exe -fL -C - -o $Draft https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf }

Log ""
$best = @{ pp = 0; ncmoe = 24; ub = 512 }
if ($Ub -gt 0) { $best.ub = $Ub; $best.pp = 1; Log "Skipping phase 1, using -ub $Ub" }
$benchSet = @(28, 24)
if ($Ub -gt 0) { $benchSet = @() }
else { Log "== Phase 1: prompt reading speed (pp4096) by -ncmoe and -ub ==" }
foreach ($nc in $benchSet) {
  foreach ($ub in 512, 1024, 2048) {
    $json = & "$M\llama-bench.exe" -m $Model -ngl 99 -ncmoe $nc -fa on -t 8 -b 2048 -ub $ub -p 4096 -n 0 -r 2 -o json 2>$null
    $pp = $null
    try { $pp = [math]::Round((($json -join "`n") | ConvertFrom-Json)[0].avg_ts, 1) } catch {}
    if ($pp) {
      Log ("ncmoe {0,2}  ub {1,4}  pp4096 {2,7} tok/s" -f $nc, $ub, $pp)
      if ($nc -eq 24 -and $pp -gt $best.pp) { $best = @{ pp = $pp; ncmoe = $nc; ub = $ub } }
    } else {
      Log ("ncmoe {0,2}  ub {1,4}  FAILED (probably out of VRAM)" -f $nc, $ub)
    }
  }
}
if ($best.pp -eq 0) { $best.ub = 512 }
Log "Chosen -ub for server tests: $($best.ub)"

$para = 'Section 4.2 of the operations manual states that all incident tickets must be triaged within two business hours, assigned an owner, and tagged with the affected system, the customer impact level, and the expected resolution window. Escalations to the on-call engineer happen automatically when a ticket marked critical has no owner after thirty minutes. Weekly reviews compare resolution times against the service level targets and record the root cause of every breach. '
$doc = ($para * 28)
$shortBody = @{ messages = @(@{ role = 'user'; content = 'Write a 300-word summary of how photosynthesis works.' }); max_tokens = 400 } | ConvertTo-Json -Depth 5
$ragBody = @{ messages = @(@{ role = 'user'; content = "Document:`n$doc`n`nUsing only the document above, list the rules for incident tickets as 5 bullet points, quoting the exact wording where possible." }); max_tokens = 300 } | ConvertTo-Json -Depth 5

function Test-Server($name, $extra) {
  $common = @('-m', $Model, '-ngl', '99', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-c', '16384', '-np', '1', '-b', '2048', '-t', '8', '--jinja', '--reasoning', 'off', '--temp', '0.7', '--top-p', '0.8', '--top-k', '20', '--min-p', '0', '--presence-penalty', '1.5', '--port', "$Port")
  $argList = $common + $extra
  $errLog = Join-Path $Root "tune-server-$($name -replace '[^A-Za-z0-9]','_').log"
  $p = Start-Process -FilePath "$M\llama-server.exe" -ArgumentList $argList -RedirectStandardError $errLog -RedirectStandardOutput "$errLog.out" -WindowStyle Hidden -PassThru
  $ready = $false
  for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep 2
    if ($p.HasExited) { break }
    try { $r = Invoke-WebRequest "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { $ready = $true; break } } catch {}
  }
  if (-not $ready) {
    $tail = (Get-Content $errLog -Tail 4 -ErrorAction SilentlyContinue) -join ' | '
    Log ("{0,-34} FAILED TO START: {1}" -f $name, $tail)
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
    Start-Sleep 3
    return
  }
  $uri = "http://127.0.0.1:$Port/v1/chat/completions"
  try {
    $null = Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $shortBody -TimeoutSec 600
    $s = (Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $shortBody -TimeoutSec 600).timings
    $g = (Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $ragBody -TimeoutSec 600).timings
    $acc = ''
    if ($s.draft_n) { $acc = "{0}%" -f [math]::Round(100 * $s.draft_n_accepted / $s.draft_n) }
    Log ("{0,-34} write {1,6}  rag-write {2,6}  rag-read {3,7} ({4} tok)  draft-accept {5}" -f $name, [math]::Round($s.predicted_per_second, 1), [math]::Round($g.predicted_per_second, 1), [math]::Round($g.prompt_per_second, 1), $g.prompt_n, $acc)
  } catch {
    Log ("{0,-34} REQUEST FAILED: {1}" -f $name, $_.Exception.Message)
  }
  Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  Start-Sleep 4
}

Log ""
Log "== Phase 2: server tests (tok/s) =="
$ub = "$($best.ub)"
$dspark = @('-md', $Draft, '--spec-type', 'draft-dspark', '--spec-draft-p-min', '0', '-ngld', '99')
Test-Server "no-draft ncmoe24" @('-ncmoe', '24', '-ub', $ub)
foreach ($n in 2, 3, 4) {
  Test-Server "dspark n$n ncmoe24" (@('-ncmoe', '24', '-ub', $ub, '--spec-draft-n-max', "$n") + $dspark)
}
Test-Server "dspark n2 ncmoe26" (@('-ncmoe', '26', '-ub', $ub, '--spec-draft-n-max', '2') + $dspark)
Test-Server "dspark n2 cache1200 share0.9" (@('-cmoe', '--moe-cache-mib', '1200', '--moe-cache-cpu-share', '0.9', '-ub', $ub, '--spec-draft-n-max', '2') + $dspark)
Test-Server "dspark n2 cache800 share0.9" (@('-cmoe', '--moe-cache-mib', '800', '--moe-cache-cpu-share', '0.9', '-ub', $ub, '--spec-draft-n-max', '2') + $dspark)

Log ""
Log "Done. Results saved to $Out"
