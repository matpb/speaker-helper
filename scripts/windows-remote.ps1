# Runs on the Windows test machine, called by scripts/check-windows.sh. Starts an embed process that waits on stdin, lists
# the modules it loaded, closes stdin and times the exit.
param([string]$Dir = "speaker-helper-test", [string]$Embed = "nemo_en_titanet_large.onnx")
$root = Join-Path $env:USERPROFILE $Dir
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = Join-Path $root "speaker-helper.exe"
$psi.Arguments = "embed --protocol 1 --embed-model `"$Embed`" --turns empty-turns.json"
$psi.WorkingDirectory = $root
$psi.RedirectStandardInput = $true; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
$psi.UseShellExecute = $false
$p = [System.Diagnostics.Process]::Start($psi)
$hello = $p.StandardOutput.ReadLine()
Write-Output "HELLO $hello"
$p.Refresh()
foreach ($m in $p.Modules) { Write-Output "MODULE $($m.FileName)" }
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$p.StandardInput.Close()
$exited = $p.WaitForExit(10000)
$sw.Stop()
if (-not $exited) { $p.Kill() }
Write-Output "CLOSE_TO_EXIT_MS $([int]$sw.ElapsedMilliseconds) exited=$exited code=$($p.ExitCode)"
Write-Output "REST $($p.StandardOutput.ReadToEnd().Trim())"
