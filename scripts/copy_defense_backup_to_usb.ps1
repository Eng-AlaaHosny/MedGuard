# Copy MedGuard defense artefacts to a USB (or any destination).
# Example: .\scripts\copy_defense_backup_to_usb.ps1 -Destination E:\MedGuard_backup
param(
    [Parameter(Mandatory = $true)]
    [string]$Destination
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Dest = Join-Path $Destination 'MedGuard_defense_backup_2026-12-14'

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Dest 'checkpoints') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Dest 'data') | Out-Null

$ckpt = Join-Path $Root 'backend\app\models\checkpoints'
$data = Join-Path $Root 'backend\app\data'

Write-Host "Copying checkpoints from $ckpt"
Copy-Item -Path (Join-Path $ckpt '*.pt') -Destination (Join-Path $Dest 'checkpoints') -Force

Write-Host 'Copying knowledge_graph.pkl and drugbank.db (large)...'
Copy-Item -Path (Join-Path $data 'knowledge_graph.pkl') -Destination (Join-Path $Dest 'data') -Force
Copy-Item -Path (Join-Path $data 'drugbank.db') -Destination (Join-Path $Dest 'data') -Force

# Also copy Lipinski + DDInter CSVs (small, useful for restore)
Copy-Item -Path (Join-Path $data 'DB_compounds_lipinski.csv') -Destination (Join-Path $Dest 'data') -Force -ErrorAction SilentlyContinue
Get-ChildItem (Join-Path $data 'ddinter_code_*.csv') -ErrorAction SilentlyContinue | Copy-Item -Destination (Join-Path $Dest 'data') -Force

# Snapshot of scope + git tip
Copy-Item -Path (Join-Path $Root 'DEFENSE_WEEK_SCOPE.md') -Destination $Dest -Force -ErrorAction SilentlyContinue
Push-Location $Root
git rev-parse HEAD | Out-File (Join-Path $Dest 'GIT_HEAD.txt') -Encoding utf8
git tag -l 'defense*' | Out-File (Join-Path $Dest 'GIT_TAGS.txt') -Encoding utf8
Pop-Location

Write-Host "Done -> $Dest"
Get-ChildItem -Recurse $Dest | Select-Object FullName, Length | Format-Table -AutoSize
