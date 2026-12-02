# RTQuake scripted test: runcfg.ps1 -Cfg explo.cfg -Extra "+rt_mode 2 +rt_pathtrace 1" -Tag dxr_pt
# Runs "+map <Map> +exec <Cfg>" headless; the cfg must end with rt_autoshot so the game exits
# (or with a timedemo when -Extra has -timedemoquit, like condemo.cfg).  The cfg is one of your own, in
# the game directory (mg3): none is part of the repository.
# config.cfg is backed up and restored, PNGs named in -Shots get the tag appended.
# -Fullscreen runs in a borderless fullscreen window instead of a window, e.g.
#   runcfg.ps1 -Exe .\rtquake-arm64.exe -Cfg condemo.cfg -Fullscreen -Width 960 -Height 600 -Extra "-timedemoquit -rtlog +rt_mode 2" -Shots @()
param(
    [switch]$Fullscreen,
    [string]$Cfg = "explo.cfg",
    [string]$Extra = "",
    [string]$Tag = "",
    [string]$Map = "start",
    [string[]]$Shots = @("explo_a.png", "explo_b.png", "explo_c.png"),
    [int]$Timeout = 180000,
    [int]$Width = 1280,
    [int]$Height = 720,
    [string]$Exe = "$PSScriptRoot\rtquake.exe"
)
$root = $PSScriptRoot     # the executables and the game directories are next to this script
$gamedir = "$root\mg3"
Remove-Item -ErrorAction SilentlyContinue "$gamedir\qconsole.log", "$root\rtquake_error.txt", "$root\rtquake_crash.txt"
foreach ($s in $Shots) { Remove-Item -ErrorAction SilentlyContinue "$gamedir\$s" }
Copy-Item "$gamedir\config.cfg" "$gamedir\config.cfg.bak" -Force
$t0 = Get-Date
$mode = if ($Fullscreen) { "-fullscreen" } else { "-window" }
$argline = "-basedir $root -game mg3 -condebug -nomsgbox -nosound -nomouse $mode -width $Width -height $Height $Extra +map $Map +exec $Cfg"
Write-Output "args: $argline"
$p = Start-Process -FilePath $Exe -ArgumentList $argline -WorkingDirectory $root -PassThru
$exited = $p.WaitForExit($Timeout)
if (-not $exited) { Write-Output "TIMEOUT - killing"; Stop-Process -Id $p.Id -Force }
Write-Output ("exit code: {0}, elapsed {1:N1}s" -f $p.ExitCode, ((Get-Date) - $t0).TotalSeconds)
Copy-Item "$gamedir\config.cfg.bak" "$gamedir\config.cfg" -Force
if (Test-Path "$root\rtquake_error.txt") { Write-Output "=== rtquake_error.txt ==="; Get-Content "$root\rtquake_error.txt" }
if (Test-Path "$root\rtquake_crash.txt") { Write-Output "=== rtquake_crash.txt ==="; Get-Content "$root\rtquake_crash.txt" | Select-Object -First 30 }
if (Test-Path "$gamedir\qconsole.log") {
    $log = Get-Content "$gamedir\qconsole.log"
    Write-Output ("log lines: {0}" -f $log.Count)
    $log | Select-String -Pattern "RT:|rt_autoshot|Wrote|Error|error|Host_Shutdown|Bad|overflow|DXR" | Select-Object -First 30
}
foreach ($s in $Shots) {
    if (Test-Path "$gamedir\$s") {
        if ($Tag -ne "") {
            $dst = "$gamedir\" + [IO.Path]::GetFileNameWithoutExtension($s) + "_" + $Tag + ".png"
            Move-Item "$gamedir\$s" $dst -Force
            Write-Output "shot: $dst"
        } else { Write-Output "shot: $gamedir\$s" }
    } else { Write-Output "missing: $s" }
}
