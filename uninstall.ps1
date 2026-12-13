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

function Test-GitLocation([string]$Path) {
    $folder = [IO.DirectoryInfo]::new($Path)
    while ($null -ne $folder) {
        if (Test-Path -LiteralPath (Join-Path $folder.FullName '.git')) {
            return $true
        }
        $folder = $folder.Parent
    }
    return $false
}

function Show-Confirm($title, $msg) {
    # Try WinForms first (always present on a stock Windows install).
    try {
        Add-Type -AssemblyName System.Windows.Forms | Out-Null
        $result = [System.Windows.Forms.MessageBox]::Show(
            $msg, $title,
            [System.Windows.Forms.MessageBoxButtons]::YesNo,
            [System.Windows.Forms.MessageBoxIcon]::Warning,
            [System.Windows.Forms.MessageBoxDefaultButton]::Button2,
            [System.Windows.Forms.MessageBoxOptions]::DefaultDesktopOnly
        )
        return ($result -eq [System.Windows.Forms.DialogResult]::Yes)
    } catch { }

    # Fallback 1: WPF MessageBox.
    try {
        Add-Type -AssemblyName PresentationFramework | Out-Null
        $r = [System.Windows.MessageBox]::Show($msg, $title, 'YesNo', 'Warning')
        return ($r -eq 'Yes')
    } catch { }

    # Fallback 2: COM dialog (works even on stripped Windows installs).
    try {
        $sh = New-Object -ComObject WScript.Shell
        # 4 = Yes/No, 48 = warning icon, 4096 = system modal/topmost
        $r = $sh.Popup($msg, 0, $title, 4 + 48 + 4096)
        return ($r -eq 6)  # 6 = Yes
    } catch { }

    # Last resort: plain console prompt.
    Write-Host ""
    Write-Host $title -ForegroundColor Yellow
    Write-Host $msg
    $a = Read-Host "Удалить? Введите Y для подтверждения"
    return ($a -match '^[YyДд]')
}

# --------------------------------------------------------------- stage 1: ask
if (-not $Run) {
    $proj = Split-Path -Parent $MyInvocation.MyCommand.Path
    if (Test-GitLocation $proj) {
        Write-Warning 'Удаление заблокировано: папка находится внутри Git-репозитория.'
        return
    }

    Write-Host ""
    Write-Host "  WhisperStenograff — удаление" -ForegroundColor Cyan
    Write-Host "  Папка: $proj"
    Write-Host ""

    $msg = "Полностью удалить WhisperStenograff?`n`n" +
           "Папка:`n$proj`n`n" +
           "Будут удалены виртуальное окружение, модели, кэш, логи, " +
           "результаты и все ярлыки. Действие необратимо."
    $confirmed = Show-Confirm "Удаление WhisperStenograff" $msg
    if (-not $confirmed) {
        Write-Host "  Отменено пользователем."
        Start-Sleep -Seconds 1
        return
    }

    Write-Host "  Удаление запущено в фоне..."

    $tmp = Join-Path $env:TEMP ("ws_uninstall_" + [guid]::NewGuid().ToString('N') + ".ps1")
    Copy-Item -LiteralPath $MyInvocation.MyCommand.Path -Destination $tmp -Force

    # Relaunch from TEMP, hidden. WorkingDirectory must be OUTSIDE the project
    # so its folder handle does not block deletion.
    Start-Process -FilePath 'powershell.exe' -WorkingDirectory $env:TEMP -WindowStyle Hidden -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', "`"$tmp`"", '-Run', '-Proj', "`"$proj`""
    )
    Start-Sleep -Seconds 1
    return
}

# ------------------------------------------------------------ stage 2: delete
if ([string]::IsNullOrWhiteSpace($Proj) -or -not (Test-Path -LiteralPath $Proj)) {
    return
}
$Proj = (Resolve-Path -LiteralPath $Proj).Path.TrimEnd('\')

if (Test-GitLocation $Proj) {
    Write-Warning 'Удаление заблокировано: папка находится внутри Git-репозитория.'
    return
}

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
