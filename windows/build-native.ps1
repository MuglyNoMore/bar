# Builds barfoo.exe for this PC's own processor, into target\native\release: all the release
# build's optimisations and LTO, and target-cpu=native. It may not start on another PC, so never
# give it away; windows\package.ps1 doesn't look there. Takes what windows\build.ps1 takes:
# windows\build-native.ps1 -DaemonOnly
# windows\build-native.ps1 test dst::

param([switch]$DaemonOnly, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)

$ErrorActionPreference = 'Stop'
# These outlive the script in the shell it is run from: put back, or later builds there would be
# native too.
$names = 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'CARGO_TARGET_DIR'
$before = @{}
foreach ($n in $names) { $before[$n] = [Environment]::GetEnvironmentVariable($n) }
try {
    $env:RUSTFLAGS = "$env:RUSTFLAGS -C target-cpu=native".Trim()
    $env:CARGO_TARGET_DIR = "$(Split-Path -Parent $PSScriptRoot)\target\native"
    & "$PSScriptRoot\build.ps1" -DaemonOnly:$DaemonOnly @Rest
} finally {
    foreach ($n in $names) { [Environment]::SetEnvironmentVariable($n, $before[$n]) }
}
exit $LASTEXITCODE
