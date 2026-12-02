param([string]$Target = '')
$ErrorActionPreference = 'Stop'
$installer = Join-Path $PSScriptRoot 'scripts\setup_amd.py'
$installerArgs = @($installer)
if ($Target) { $installerArgs += @('--target', $Target) }
& py -3.12 @installerArgs
if ($LASTEXITCODE -ne 0) { throw 'AMD setup did not complete. See the output above.' }