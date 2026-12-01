$ErrorActionPreference = 'Stop'

$repository = 'seamew/ChnSentiCorp'
$revision = '5fad0d07523f9c5fc76b8babaca9ab6fdeb6af2d'
$datasetUrl = "https://huggingface.co/datasets/$repository"
$raw = Join-Path $PSScriptRoot 'data/raw'

New-Item -ItemType Directory -Path $raw -Force | Out-Null
foreach ($name in @(
    'dataset_info.json',
    'chn_senti_corp-train.arrow',
    'chn_senti_corp-validation.arrow',
    'chn_senti_corp-test.arrow'
)) {
    Invoke-WebRequest -Uri "$datasetUrl/resolve/$revision/$name" -OutFile (Join-Path $raw $name)
}

@{
    repository = $repository
    revision = $revision
    source = $datasetUrl
    downloaded_at = (Get-Date -Format o)
} | ConvertTo-Json | Set-Content -Path (Join-Path $raw 'source.json') -Encoding utf8

Write-Output "Downloaded $repository at revision $revision"
