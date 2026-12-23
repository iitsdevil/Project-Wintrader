# Install only a per-user sign-in shortcut. Leave the existing Wintrader tasks alone.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$head = (Get-Content -Raw -LiteralPath (Join-Path $root '.git\HEAD')).Trim()
if ($head -ne 'ref: refs/heads/codex/wintrader-studio') { throw 'Wrong desktop branch.' }

$target = Join-Path $root '.venv\Scripts\pythonw.exe'
$entry = Join-Path $root 'scripts\focus15_resume.py'
foreach ($path in @($target, $entry, (Join-Path $root 'data\focus15-forward.sqlite'))) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
}
$folder = [Environment]::GetFolderPath('Startup')
$link = Join-Path $folder 'Wintrader Desktop 15m Trial.lnk'
$arguments = '-B "' + $entry + '"'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($link)
if (Test-Path -LiteralPath $link) {
    if ($shortcut.TargetPath -ne $target -or $shortcut.Arguments -ne $arguments) {
        throw 'A different shortcut with that name already exists.'
    }
}
$shortcut.TargetPath = $target
$shortcut.Arguments = $arguments
$shortcut.WorkingDirectory = $root
$shortcut.Description = 'Resume the Wintrader desktop 15m comparison after sign-in'
$shortcut.Save()
$check = $shell.CreateShortcut($link)
if ($check.TargetPath -ne $target -or $check.Arguments -ne $arguments -or
    $check.WorkingDirectory -ne $root) { throw 'Unexpected shortcut target.' }
Write-Output $link
Write-Output $check.TargetPath
Write-Output $check.Arguments
