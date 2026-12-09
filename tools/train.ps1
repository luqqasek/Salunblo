param(
    [string[]]$Devices = @('0','1'),
    [string]$Prepared = 'datasets/prepared/v1',
    [string]$Output = 'training-runs/retrain-s7',
    [int]$Seed = 7,
    [ValidateSet('online','offline','disabled')][string]$Wandb = 'disabled',
    [string[]]$Stages = @('base','composition','evaluate'),
    [int]$MetricWorkers = 0,
    [ValidateRange(1,256)][int]$EvalThreads = 2,
    [ValidateRange(0,1048576)][int]$EvalCacheMB = 2048,
    [switch]$Compute
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv-training/Scripts/python.exe'
if (!(Test-Path $Python)) { throw 'Run tools/setup_training.ps1 first' }
if (![IO.Path]::IsPathRooted($Prepared)) { $Prepared = Join-Path $Root $Prepared }
if (![IO.Path]::IsPathRooted($Output)) { $Output = Join-Path $Root $Output }
$ArgsList = @('-m','salunblo.training.run','--prepared',$Prepared,'--output',$Output,
              '--devices',($Devices -join ','),'--seed',"$Seed",'--wandb',$Wandb,
              '--metric-workers',"$MetricWorkers",'--eval-threads',"$EvalThreads",
              '--eval-cache-mb',"$EvalCacheMB",'--stages') + $Stages
if ($Compute) { $ArgsList += '--compute' }
& $Python @ArgsList
if ($LASTEXITCODE -ne 0) { throw "Training recipe failed with exit code $LASTEXITCODE; completed stages remain resumable" }
