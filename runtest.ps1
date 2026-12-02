# RTQuake headless test runner: runtest.ps1 -Extra "<switches>" -Png name.png -Frames N -Timeout ms [-Exe rtquake-arm64.exe]
param(
    [string]$Extra = "",
    [string]$Png = "shot.png",
    [int]$Frames = 40,
    [int]$Timeout = 120000,
    [string]$Map = "start",
    [string]$Exe = "$PSScriptRoot\rtquake.exe"
)
$root = $PSScriptRoot     # the executables and the game directories are next to this script
$gamedir = "$root\mg3"
Remove-Item -ErrorAction SilentlyContinue "$gamedir\qconsole.log", "$root\rtquake_error.txt", "$gamedir\$Png"
$t0 = Get-Date
$argline = "-basedir $root -game mg3 -condebug -nomsgbox -nosound -window -width 1280 -height 720 -rtlog $Extra +map $Map +rt_autoshot $Frames $Png"
Write-Output "args: $argline"
$p = Start-Process -FilePath $Exe -ArgumentList $argline -WorkingDirectory $root -PassThru
$exited = $p.WaitForExit($Timeout)
if (-not $exited) { Write-Output "TIMEOUT - killing"; Stop-Process -Id $p.Id -Force }
Write-Output ("exit code: {0}, elapsed {1:N1}s" -f $p.ExitCode, ((Get-Date) - $t0).TotalSeconds)
if (Test-Path "$root\rtquake_error.txt") { Write-Output "=== rtquake_error.txt ==="; Get-Content "$root\rtquake_error.txt" }
if (Test-Path "$gamedir\qconsole.log") {
    $log = Get-Content "$gamedir\qconsole.log"
    Write-Output ("log lines: {0}" -f $log.Count)
    $log | Select-String -Pattern "RT |RT:|rt_|Error|error|Host_Shutdown|Bad|overflow" | Select-Object -First 40
}
if (Test-Path "$gamedir\$Png") { Write-Output ("png written at +{0:N1}s" -f (((Get-Item "$gamedir\$Png").LastWriteTime - $t0).TotalSeconds)) }
