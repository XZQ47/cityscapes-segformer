# Download the Cityscapes parquet mirror shards into data/raw.
# Usage: pwsh -File scripts/fetch_data.ps1 [-IncludeTest]
param(
    [switch]$IncludeTest
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$base = 'https://hf-mirror.com/datasets/Chris1/cityscapes_segmentation/resolve/main/data'
$out = Join-Path $PSScriptRoot '..\data\raw'
New-Item -ItemType Directory -Force $out | Out-Null

$names = @()
0..13 | ForEach-Object { $names += ('train-{0:d5}-of-00014.parquet' -f $_) }
0..2  | ForEach-Object { $names += ('validation-{0:d5}-of-00003.parquet' -f $_) }
if ($IncludeTest) { 0..6 | ForEach-Object { $names += ('test-{0:d5}-of-00007.parquet' -f $_) } }

"downloading $($names.Count) shards to $out"
foreach ($n in $names) {
    $dst = Join-Path $out $n
    if (Test-Path $dst) { "skip $n"; continue }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Invoke-WebRequest -Uri "$base/$n" -OutFile $dst -TimeoutSec 1800
    "{0} -> {1:N1} MB in {2:N0}s" -f $n, ((Get-Item $dst).Length / 1MB), $sw.Elapsed.TotalSeconds
}
"done. next: python src/prepare.py"
