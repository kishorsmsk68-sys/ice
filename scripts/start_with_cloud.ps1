param(
    [Parameter(Mandatory = $true)]
    [string]$CloudUrl,

    [Parameter(Mandatory = $true)]
    [string]$ApiToken,

    [string]$OffloadBrains = "research,system"
)

$env:ICE_CLOUD_URL = $CloudUrl
$env:ICE_CLOUD_API_TOKEN = $ApiToken
$env:ICE_CLOUD_OFFLOAD_ENABLED = "1"
$env:ICE_CLOUD_OFFLOAD_BRAINS = $OffloadBrains

Write-Host "Starting ICE Agent with ICE Cloud offload -> $CloudUrl (brains: $OffloadBrains)"
& "D:\ice\.venv\Scripts\python.exe" -m ice.agent
