# Chained post-training pipeline: wait for a training run, then evaluate + bench + viz.
# Usage: pwsh -File scripts/eval_chain.ps1 -RunDir runs/b0_512_ce -Tag b0 -Epochs 40
param(
    [string]$RunDir = 'runs/b0_512_ce',
    [string]$Tag = 'b0',
    [int]$Epochs = 40
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$py = 'D:\anaconda\envs\defect\python.exe'
$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$run = Join-Path $root $RunDir
$log = Join-Path $run 'log.csv'

"waiting for $Epochs epochs in $log ..."
$deadline = (Get-Date).AddHours(4)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $log) -and ((Get-Content $log).Count -ge ($Epochs + 1))) { break }
    Start-Sleep -Seconds 30
}
"training looks done, evaluating"

Push-Location (Join-Path $root 'src')
try {
    foreach ($tta in 'none', 'flip', 'ms', 'full') {
        & $py evaluate.py --ckpt (Join-Path $run 'best.pt') --tta $tta `
            --out (Join-Path $root "results\eval_${Tag}_$tta.json") 2>&1 |
            Select-String -Pattern 'miou|saved'
    }
    & $py predict.py --ckpt (Join-Path $run 'best.pt') --bench --tag $Tag 2>&1 |
        Select-String -Pattern 'p50|saved'
    & $py viz.py --ckpt (Join-Path $run 'best.pt') --tta flip --n 6 `
        --out (Join-Path $root "results\figs\qual_$Tag.png") 2>&1 | Select-String -Pattern 'saved'
    & $py collect.py --write
}
finally {
    Pop-Location
}
