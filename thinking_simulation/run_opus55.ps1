param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArguments
)

$ErrorActionPreference = 'Stop'
$connectionPath = Join-Path $PSScriptRoot 'connection.json'
$pythonExecutable = $null
if (Test-Path -LiteralPath $connectionPath) {
    $connection = Get-Content -LiteralPath $connectionPath -Raw -Encoding utf8 | ConvertFrom-Json
    $pythonExecutable = $connection.python_executable
}
if (-not $pythonExecutable -or -not (Test-Path -LiteralPath $pythonExecutable)) {
    $pythonExecutable = (Get-Command python -ErrorAction Stop).Source
}
& $pythonExecutable -X utf8 (Join-Path $PSScriptRoot 'run_opus55.py') @CliArguments
exit $LASTEXITCODE
