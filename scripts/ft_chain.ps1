# Finetune-then-evaluate chain.
#   1. wait for a running finetune to reach N epochs
#   2. evaluate it with none/flip/full TTA, benchmark latency, build the qualitative grid
#   3. optionally start a second finetune and repeat
# Usage (execution policy):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ft_chain.ps1 -WaitDir runs/b2_ft10 -Tag b2ft -Epochs 10
param(
    [string]$WaitDir = 'runs/b2_ft10',
    [string]$Tag = 'b2ft',
    [int]$Epochs = 10
)
$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$py = 'D:\anaconda\envs\defect\python.exe'
$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_ENDPOINT = 'https://hf-mirror.com'

function Wait-Epochs([string]$dir, [int]$n) {
    $log = Join-Path (Join-Path $root $dir) 'log.csv'
    "waiting for $n epochs in $log ..."
    $deadline = (Get-Date).AddHours(3)
    while ((Get-Date) -lt $deadline) {
        if ((Test-Path $log) -and ((Get-Content $log).Count -ge ($n + 1))) { return }
        Start-Sleep -Seconds 30
    }
}

function Eval-Run([string]$dir, [string]$tag) {
    Push-Location (Join-Path $root 'src')
    try {
        foreach ($tta in 'none', 'flip', 'full') {
            & $py evaluate.py --ckpt (Join-Path $root "$dir\best.pt") --tta $tta `
                --out (Join-Path $root "results\eval_${tag}_$tta.json") 2>$null |
                Select-String -Pattern '"miou"'
        }
        & $py predict.py --ckpt (Join-Path $root "$dir\best.pt") --bench --tag $tag 2>$null |
            Select-String -Pattern 'p50|saved'
        & $py viz.py --ckpt (Join-Path $root "$dir\best.pt") --tta flip --n 6 `
            --out (Join-Path $root "results\figs\qual_$tag.png") 2>$null | Select-String -Pattern 'saved'
    }
    finally { Pop-Location }
}

Wait-Epochs $WaitDir $Epochs
"finetune done, evaluating $Tag"
Eval-Run $WaitDir $Tag

# second stage: B0 finetune from the official Cityscapes weights (init ablation)
Push-Location (Join-Path $root 'src')
try {
    & $py train.py --model 'nvidia/segformer-b0-finetuned-cityscapes-1024-1024' `
        --epochs 10 --batch-size 8 --lr 1e-5 --workers 4 --val-subset 250 `
        --out (Join-Path $root 'runs\b0_ft10') 2>$null |
        Select-String -Pattern '== epoch|DONE'
}
finally { Pop-Location }
Eval-Run 'runs\b0_ft10' 'b0ft'
