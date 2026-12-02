# Runs the ray tracer over a list of maps and summarizes results into mapbatch.txt
param([string]$Maps = "map1,map2,map5,map6,secret2,boss,dm1,hub", [string]$Extra = "+rt_mode 1 +rt_pathtrace 0", [int]$Frames = 40)
$out = "$PSScriptRoot\mapbatch.txt"
"map batch $(Get-Date)  extra: $Extra" | Out-File $out
foreach ($m in $Maps.Split(",")) {
    $png = "batch_$m.png"
    $res = & "$PSScriptRoot\runtest.ps1" -Extra "$Extra +scr_conspeed 100000" -Png $png -Frames $Frames -Timeout 180000 -Map $m
    $exit = ($res | Select-String -Pattern "exit code").Line
    $built = (Get-Content "$PSScriptRoot\mg3\qconsole.log" | Select-String -Pattern "scene built").Line
    $frame = (Get-Content "$PSScriptRoot\mg3\qconsole.log" | Select-String -Pattern "RT frame 21").Line
    $err = (Get-Content "$PSScriptRoot\mg3\qconsole.log" | Select-String -Pattern "Host_Error|Sys_Error|overflow|Bad |too many" ) -join "; "
    $errfile = ""
    if (Test-Path "$PSScriptRoot\rtquake_error.txt") { $errfile = (Get-Content "$PSScriptRoot\rtquake_error.txt") -join " " }
    "$m | $exit | $built | $frame | $err | $errfile" | Out-File $out -Append
}
Get-Content $out
