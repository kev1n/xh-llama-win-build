param(
  [Parameter(Mandatory = $true)][string]$Repo,
  [string]$Dir = 'C:\llm\knowledge-hub',
  [string]$DocumentsRoot,
  [string]$Reranker = 'cross-encoder/ettin-reranker-68m-v1'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Llm = 'C:\llm'
$Build = 'b13032'
$BinDir = Join-Path $Llm "bin-$($Build.TrimStart('b'))"
$Model = Join-Path $Llm 'MiniCPM5-15B-A2.5B-Q4_K_M.gguf'

function Step($t) { Write-Host ''; Write-Host "==> $t" -ForegroundColor Cyan }
function Ok($t) { Write-Host "    $t" -ForegroundColor Green }
function Stop-Here($t) { Write-Host ''; Write-Host $t -ForegroundColor Yellow; exit 1 }
function RefreshPath { $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User') }
function Native([scriptblock]$block) { $ErrorActionPreference = 'Continue'; & $block }
function SetEnv($file, $key, $value) {
  $lines = [System.Collections.Generic.List[string]](Get-Content $file)
  $i = $lines.FindLastIndex([Predicate[string]] { param($l) $l -match "^\s*$key\s*=" })
  if ($i -lt 0) { $i = $lines.FindIndex([Predicate[string]] { param($l) $l -match "^\s*#\s*$key\s*=" }) }
  if ($i -ge 0) { $lines[$i] = "$key=$value" } else { $lines.Add("$key=$value") }
  [System.IO.File]::WriteAllLines($file, $lines)
}

Step 'Git'
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
  winget install --id Git.Git --exact --silent --accept-package-agreements --accept-source-agreements
  RefreshPath
  if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Stop-Here 'Git did not install. Install Git for Windows by hand, then run this command again.' }
}
Ok (git --version)

Step 'Repository'
$Source = $Repo
if (Test-Path $Repo -PathType Leaf) {
  $Source = Join-Path $Llm 'knowledge-hub.bundle'
  New-Item -ItemType Directory -Force $Llm | Out-Null
  if ((Resolve-Path $Repo).Path -ne $Source) { Copy-Item $Repo $Source -Force; Ok "copied $Repo to $Source" }
}
if (Test-Path "$Dir\.git") {
  Native { git -C $Dir checkout -- rag_core/src/rag_core/reranker.py }
  Native { git -C $Dir pull --ff-only $Source HEAD }
  if ($LASTEXITCODE -ne 0) { Stop-Here "git pull failed in $Dir (local changes?). Fix it, then run this command again." }
  Ok "updated $Dir"
} else {
  Native { git clone $Source $Dir }
  if ($LASTEXITCODE -ne 0) { Stop-Here 'git clone failed: see the message above.' }
  Ok "cloned to $Dir"
}

Step 'MiniCPM5 files'
if (-not (Get-ChildItem $BinDir -Recurse -Filter llama-server.exe -ErrorAction SilentlyContinue)) {
  New-Item -ItemType Directory -Force $Llm | Out-Null
  curl.exe -fL -o "$Llm\llama-$Build.zip" "https://github.com/ggml-org/llama.cpp/releases/download/$Build/llama-$Build-bin-win-cuda-12.4-x64.zip"
  curl.exe -fL -o "$Llm\cudart-$Build.zip" "https://github.com/ggml-org/llama.cpp/releases/download/$Build/cudart-llama-bin-win-cuda-12.4-x64.zip"
  Expand-Archive "$Llm\llama-$Build.zip" -DestinationPath $BinDir -Force
  Expand-Archive "$Llm\cudart-$Build.zip" -DestinationPath $BinDir -Force
}
$ServerDir = (Get-ChildItem $BinDir -Recurse -Filter llama-server.exe | Select-Object -First 1).DirectoryName
if (-not (Test-Path $Model)) { curl.exe -fL -C - -o $Model https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf }
if (-not (Test-Path $Model)) { Stop-Here 'The MiniCPM5 model download failed. Run this command again to resume it.' }
Ok "llama.cpp $Build (CUDA) in $ServerDir"
Ok "model $Model"

Step 'Docker memory cap (16 GB machine)'
$wsl = Join-Path $env:USERPROFILE '.wslconfig'
if (Test-Path $wsl) { Ok "$wsl exists, left as it is" }
else {
  [System.IO.File]::WriteAllLines($wsl, @('[wsl2]', 'memory=2GB'))
  Ok "wrote $wsl (memory=2GB) so Docker leaves RAM for the model"
}

Step 'Hub setup (the repository''s own setup.ps1)'
$setupArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$Dir\setup.ps1")
if ($DocumentsRoot) { $setupArgs += @('-DocumentsRoot', $DocumentsRoot) }
$venvPy = Join-Path $Dir '.venv\Scripts\python.exe'
$sysPy = @('py', 'python') | Where-Object { Get-Command $_ -ErrorAction SilentlyContinue } | Select-Object -First 1
if ($sysPy) {
  if (-not (Test-Path $venvPy)) { Push-Location $Dir; Native { & $sysPy -m venv .venv }; Pop-Location }
  if (Test-Path $venvPy) {
    Native { & $venvPy -c "import torch" 2>$null }
    if ($LASTEXITCODE -ne 0) {
      Ok 'installing the CPU build of torch (search and re-ranking run on the processor; the GPU is for the answer model)'
      Native { & $venvPy -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu }
      if ($LASTEXITCODE -ne 0) { Stop-Here 'Installing torch failed. Run this command again.' }
    }
  }
}
$qwen = Join-Path $Dir 'models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
Remove-Item "$qwen.part" -Force -ErrorAction SilentlyContinue
$placeholder = -not (Test-Path $qwen)
if ($placeholder) { New-Item -ItemType Directory -Force (Split-Path $qwen) | Out-Null; New-Item -ItemType File $qwen | Out-Null }
Native { & powershell @setupArgs }
$setupExit = $LASTEXITCODE
if ($placeholder -and (Get-Item $qwen).Length -eq 0) { Remove-Item $qwen -Force }
if ($setupExit -ne 0) { Stop-Here 'The hub setup stopped (see the red message above). Fix that, then run this same command again: it skips what is done.' }
RefreshPath
$dockerOk = $false
if (Get-Command docker -ErrorAction SilentlyContinue) {
  Native { docker info --format '{{.ServerVersion}}' *> $null }
  $dockerOk = ($LASTEXITCODE -eq 0)
}
if (-not $dockerOk) { Stop-Here 'Docker Desktop is installed but not running yet: RESTART the computer, open Docker Desktop once and accept its terms, then run this same command again.' }

Step 'Switching the answer model to MiniCPM5 (tuned settings)'
$envFile = Join-Path $Dir '.env'
Copy-Item $envFile "$envFile.before-minicpm5-$(Get-Date -Format yyyyMMdd-HHmmss)"
$settings = [ordered]@{
  LLM_MODEL                   = 'MiniCPM5-15B-A2.5B'
  LLAMA_SERVER_DIR            = $ServerDir
  LLAMA_MODEL_PATH            = $Model
  LLAMA_GPU_LAYERS            = '99'
  LLAMA_CPU_MOE_LAYERS        = '24'
  LLAMA_DEVICE                = ''
  LLAMA_CACHE_TYPE            = 'q8_0'
  LLAMA_UBATCH                = '2048'
  LLAMA_THREADS               = '8'
  LLAMA_CONTEXT               = '16384'
  LLAMA_PARALLEL              = '1'
  LLAMA_START_TIMEOUT_SECONDS = '300'
  LLM_TIMEOUT_SECONDS         = '180'
  RAG_EMBED_DEVICE            = 'cpu'
  RAG_RERANKER                = $Reranker
  RAG_RERANK_DEVICE           = 'cpu'
}
foreach ($k in $settings.Keys) { SetEnv $envFile $k $settings[$k] }
Ok 'written to .env (old copy kept beside it)'

Step 'Re-ranking model'
if ($Reranker) {
  $rr = Join-Path $Dir 'rag_core\src\rag_core\reranker.py'
  $code = [System.IO.File]::ReadAllText($rr)
  if ($code -notmatch 'RAG_RERANK_DEVICE') {
    $code = $code.Replace('        return CrossEncoderReranker(model_id)', '        import os' + "`n" + '        return CrossEncoderReranker(model_id, device=(os.environ.get("RAG_RERANK_DEVICE") or "").strip() or None)')
    [System.IO.File]::WriteAllText($rr, $code)
  }
  if ([System.IO.File]::ReadAllText($rr) -notmatch 'RAG_RERANK_DEVICE') { Stop-Here 'Could not add the CPU setting to reranker.py (the file changed upstream). Tell Claude.' }
  Ok 'reranker.py: RAG_RERANK_DEVICE=cpu keeps it off the full GPU'
  $py = Join-Path $Dir '.venv\Scripts\python.exe'
  Native { & $py -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])" $Reranker }
  if ($LASTEXITCODE -ne 0) { Stop-Here "Downloading $Reranker failed. Run this command again." }
  Push-Location $Dir
  $env:RAG_RERANK_DEVICE = 'cpu'
  $check = Native { & $py -c "import sys, time; from rag_core.reranker import CrossEncoderReranker as R; r = R(sys.argv[1], device='cpu'); t = time.time(); r.score('how fast must tickets be triaged', ['Tickets must be triaged within two business hours and assigned an owner. ' * 20] * 30); print(round(time.time() - t, 2))" $Reranker 2>$null }
  Pop-Location
  if ($LASTEXITCODE -eq 0) { Ok "$Reranker loads on the CPU; 30 passages scored in $(@($check)[-1]) s" }
  else { Stop-Here "$Reranker downloaded but does not load. Tell Claude." }
} else { Ok 'off' }

Step 'Starting the Knowledge Hub'
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Process -FilePath "$Dir\.venv\Scripts\pythonw.exe" -ArgumentList "`"$Dir\launcher\hub_launcher.py`"" -WorkingDirectory $Dir
Ok 'The launcher window opens, starts everything and then opens http://localhost:3000'
Ok 'From now on use the Knowledge Hub icon on the desktop.'
Ok 'After a git pull, run this same command again (not setup.cmd alone): it re-applies the MiniCPM5 settings.'
