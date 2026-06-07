# WhisperStenograff uninstaller.
#
# One click removes the ENTIRE project folder (venv, models, caches, logs,
# output) plus the launch/uninstall shortcuts, with no errors.
#
# How it avoids "cannot delete folder in use": the interactive stage copies
# itself into %TEMP% and relaunches from there (with -Run), so the deleting
# process never lives inside the folder it is removing.

param(
    [switch]$Run,
    [string]$Proj
)

$ErrorActionPreference = 'SilentlyContinue'

# --------------------------------------------------------------- stage 1: ask
if (-not $Run) {
    $proj = Split-Path -Parent $MyInvocation.MyCommand.Path

    Add-Type -AssemblyName PresentationFramework | Out-Null
    $msg = "Полностью удалить WhisperStenograff?`n`n" +
           "Папка:`n$proj`n`n" +
           "Будут удалены виртуальное окружение, модели, кэш, логи, " +
           "результаты и все ярлыки. Действие необратимо."
    $answer = [System.Windows.MessageBox]::Show(
        $msg, "Удаление WhisperStenograff", 'YesNo', 'Warning')
    if ($answer -ne 'Yes') { return }

    $tmp = Join-Path $env:TEMP ("ws_uninstall_" + [guid]::NewGuid().ToString('N') + ".ps1")
    Copy-Item -LiteralPath $MyInvocation.MyCommand.Path -Destination $tmp -Force

    # Relaunch from TEMP. WorkingDirectory must be OUTSIDE the project so its
    # folder handle does not block deletion.
    Start-Process -FilePath 'powershell.exe' -WorkingDirectory $env:TEMP -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
        '-File', "`"$tmp`"", '-Run', '-Proj', "`"$proj`""
    )
    return
}

# ------------------------------------------------------------ stage 2: delete
if ([string]::IsNullOrWhiteSpace($Proj) -or -not (Test-Path -LiteralPath $Proj)) {
    return
}
$Proj = (Resolve-Path -LiteralPath $Proj).Path.TrimEnd('\')

# Let the launching console/app release file handles.
Start-Sleep -Seconds 1

# Close the running app and any python interpreter living inside the project
# venv, so torch/CUDA DLLs are not locked when we delete.
Get-Process -Name 'WhisperStenograff' -ErrorAction SilentlyContinue |
    Stop-Process -Force -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.ExecutablePath -and
    $_.ExecutablePath.StartsWith($Proj, [System.StringComparison]::OrdinalIgnoreCase)
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

Start-Sleep -Seconds 1

# Remove desktop shortcuts (the in-folder ones go with the folder).
$desktop = [Environment]::GetFolderPath('Desktop')
foreach ($name in @(
    'WhisperStenograff.lnk',
    'Запустить WhisperStenograff.lnk',
    'Удалить WhisperStenograff.lnk'
)) {
    Remove-Item -LiteralPath (Join-Path $desktop $name) -Force -ErrorAction SilentlyContinue
}

# Delete the whole project folder, retrying a few times for stubborn handles.
for ($i = 0; $i -lt 6 -and (Test-Path -LiteralPath $Proj); $i++) {
    try {
        # Clear read-only attributes (e.g. .git pack files) so nothing blocks rmdir.
        Get-ChildItem -LiteralPath $Proj -Recurse -Force -ErrorAction SilentlyContinue |
            ForEach-Object { $_.Attributes = 'Normal' }
        Remove-Item -LiteralPath $Proj -Recurse -Force -ErrorAction Stop
    } catch {
        Start-Sleep -Seconds 1
    }
}

# Self-delete this temp copy.
Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
