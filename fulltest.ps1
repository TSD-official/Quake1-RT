# Full regression: single DXR shots at full resolution, then all maps in DXR RT, DXR PT and CPU RT modes.
Set-Location $PSScriptRoot
$out = "$PSScriptRoot\fulltest.txt"
"full test $(Get-Date)" | Out-File $out
Remove-Item -ErrorAction SilentlyContinue "$PSScriptRoot\mg3\config.cfg", rtquake_crash.txt

"### start DXR RT full res" | Out-File $out -Append
(& .\runtest.ps1 -Extra "+rt_mode 2 +rt_pathtrace 0 +scr_conspeed 100000 +rt_showstats 1" -Png "final_dxr_rt.png" -Frames 90 -Timeout 90000 | Select-String -Pattern "exit code|RT frame 81").Line | Out-File $out -Append
"### start DXR PT full res" | Out-File $out -Append
(& .\runtest.ps1 -Extra "+rt_mode 2 +rt_pathtrace 1 +scr_conspeed 100000 +rt_showstats 1" -Png "final_dxr_pt.png" -Frames 120 -Timeout 90000 | Select-String -Pattern "exit code|RT frame 101").Line | Out-File $out -Append
"### start CPU PT half res" | Out-File $out -Append
(& .\runtest.ps1 -Extra "+rt_mode 1 +rt_pathtrace 1 +scr_conspeed 100000 +rt_showstats 1" -Png "final_cpu_pt.png" -Frames 120 -Timeout 90000 | Select-String -Pattern "exit code|RT frame 101").Line | Out-File $out -Append
if (Test-Path rtquake_crash.txt) { "CRASH:" | Out-File $out -Append; Get-Content rtquake_crash.txt | Select-Object -First 12 | Out-File $out -Append; Remove-Item rtquake_crash.txt }

$maps = "start,hub,map1,map2,map2b,map3,map4,map5,map6,map7,map8,secret1,secret2,secret3,secret4,secret5,secret6,boss,boss2,dm1"
foreach ($mode in @(@("DXR RT", "+rt_mode 2 +rt_pathtrace 0"), @("DXR PT", "+rt_mode 2 +rt_pathtrace 1"), @("CPU RT", "+rt_mode 1 +rt_pathtrace 0"))) {
    "### batch $($mode[0])" | Out-File $out -Append
    foreach ($m in $maps.Split(",")) {
        $res = & .\runtest.ps1 -Extra "$($mode[1]) +scr_conspeed 100000" -Png "b_$m.png" -Frames 40 -Timeout 120000 -Map $m
        $exit = ($res | Select-String -Pattern "exit code").Line
        $frame = (Get-Content "$PSScriptRoot\mg3\qconsole.log" | Select-String -Pattern "RT frame 21").Line
        $err = ((Get-Content "$PSScriptRoot\mg3\qconsole.log" | Select-String -Pattern "Host_Error|Sys_Error|DXR: device|d3d12 ERROR") -join "; ")
        $crash = ""
        if (Test-Path rtquake_crash.txt) { $crash = (Get-Content rtquake_crash.txt | Select-Object -First 3) -join " / "; Remove-Item rtquake_crash.txt }
        "$m | $exit | $frame | $err | $crash" | Out-File $out -Append
    }
}
"done $(Get-Date)" | Out-File $out -Append
