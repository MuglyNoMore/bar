# Builds the shared FFmpeg, libbluray and GTK 4 that barfoo links against on Windows, with
# vcpkg, into barfoo\ in the vcpkg folder. Needs VCPKG_ROOT, which must not be in a user's own
# folder: some libraries keep the path they were built for.
# -DaemonOnly leaves GTK out, -NoTests the ffmpeg program that the tests run.
#
# Barfoo's FFmpeg is libavcodec and libavutil, with the lossy decoders in tools\ffmpeg-audio.txt and the encoders for
# MP3 and AAC. The program has everything and libraries of its own, in barfoo-tests\ in the vcpkg folder: only
# windows\build.ps1 test looks there, so none of it gets into a package.
#
# FFmpeg must be 9.1 or later, as in the other builds: `git pull` in the vcpkg folder brings its
# ports up to date. An FFmpeg of another version than the port's is built again.
#
# Barfoo links libbluray directly for playlist access. The overlay supplies LAME 4.1
# from windows\ports in place of vcpkg's 3.100.

param([switch]$DaemonOnly, [switch]$NoTests)

$ErrorActionPreference = 'Stop'
$vcpkg = $env:VCPKG_ROOT
if (-not $vcpkg -or -not (Test-Path "$vcpkg\vcpkg.exe")) { throw 'Set VCPKG_ROOT to a bootstrapped vcpkg folder.' }

$version = [string](Get-Content -Raw "$vcpkg\ports\ffmpeg\vcpkg.json" | ConvertFrom-Json).version
if ([version]$version -lt [version]'9.1') { throw "vcpkg's FFmpeg is $version, and barfoo needs 9.1: run git pull in $vcpkg." }

$root = "$vcpkg\barfoo"
$overlay = "$root\overlay-ports"
# The stock port with only what barfoo uses.
$port = "$overlay\ffmpeg"
if (Test-Path $port) { Remove-Item -Recurse -Force $port }
New-Item -ItemType Directory -Force $overlay | Out-Null
Copy-Item -Recurse "$vcpkg\ports\ffmpeg" $port
$audio = (Get-Content "$PSScriptRoot\..\tools\ffmpeg-audio.txt" | Where-Object { $_ }) -join ','
if (-not $audio) { throw 'Missing the list of FFmpeg decoders.' }
$options = "--disable-everything --enable-decoder=$audio --enable-encoder=aac,libmp3lame"
$template = "$port\build.sh.in"
$text = Get-Content -Raw $template
if (-not $text.Contains('@CONFIGURE_OPTIONS@')) { throw 'Check updated FFmpeg port configure options.' }
[IO.File]::WriteAllText((Get-Item $template).FullName, $text.Replace('@CONFIGURE_OPTIONS@', "@CONFIGURE_OPTIONS@ $options"))
$stamp = "$root\ffmpeg-options"
# Copied as well: used from here, vcpkg's records would name this folder.
$lame = "$overlay\mp3lame"
if (Test-Path $lame) { Remove-Item -Recurse -Force $lame }
Copy-Item -Recurse "$PSScriptRoot\ports\mp3lame" $lame

$triplet = 'x64-windows-release'
# vcpkg install keeps an installed LAME of any version. One that wasn't built from these files goes, and FFmpeg,
# which has it inside, goes with it.
$lameStamp = "$root\mp3lame-port"
$lameFiles = (Get-ChildItem -File $lame | Sort-Object Name | ForEach-Object { "$($_.Name) $((Get-FileHash $_.FullName).Hash)" }) -join "`n"
if ((Test-Path "$root\vcpkg\status") -and (!(Test-Path $lameStamp) -or (Get-Content -Raw $lameStamp) -ne $lameFiles)) {
    $installed = & "$vcpkg\vcpkg.exe" list mp3lame --classic --x-install-root $root
    if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
    if ($installed -match "^mp3lame:$triplet\s") {
        & "$vcpkg\vcpkg.exe" remove "mp3lame:$triplet" --recurse --classic --overlay-ports $overlay --x-install-root $root
        if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
    }
}
# vcpkg install retains features. An FFmpeg with more of them, or with other options, goes before
# the port is installed again.
$oldFeatures = $false
if (Test-Path "$root\vcpkg\status") {
    $installed = & "$vcpkg\vcpkg.exe" list ffmpeg --classic --x-install-root $root
    if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
    $changed = !(Test-Path $stamp) -or (Get-Content -Raw $stamp) -ne $options
    $oldFeatures = ($changed -and ($installed -match "^ffmpeg:$triplet\s")) -or $installed -match "^ffmpeg\[(?!core\]|avcodec\]|opus\]|mp3lame\])[^\]]+\]:$triplet\s"
}
$tools = "$root\$triplet\tools\ffmpeg\ffmpeg.exe"
$header = "$root\$triplet\include\libavutil\ffversion.h"
if ($oldFeatures -or (Test-Path $tools) -or ((Test-Path $header) -and (Get-Content -Raw $header) -notmatch ('"n?' + [regex]::Escape($version) + '"'))) {
    & "$vcpkg\vcpkg.exe" remove "ffmpeg:$triplet" --classic --overlay-ports $overlay --x-install-root $root
    if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
}
# --recurse below lets a changed feature list rebuild what is installed. Barfoo uses mp3lame through FFmpeg.
# Its own Opus decoder would need swresample; libopus doesn't.
$packages = @('ffmpeg[core,avcodec,opus,mp3lame]', 'libbluray')
# pkgconf is how the GTK crates find the libraries.
if (-not $DaemonOnly) { $packages += 'gtk', 'pkgconf' }
& "$vcpkg\vcpkg.exe" install @packages `
    --triplet $triplet --host-triplet $triplet --classic `
    --overlay-ports $overlay --x-install-root $root --recurse
if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
Set-Content -NoNewline -Path $stamp -Value $options
Set-Content -NoNewline -Path $lameStamp -Value $lameFiles
Write-Output "The libraries are in $root\$triplet"

# The program for the tests: the port as it is, with the same LAME.
if (-not $NoTests) {
    $tests = "$vcpkg\barfoo-tests"
    $header = "$tests\$triplet\include\libavutil\ffversion.h"
    $old = (Test-Path $header) -and (Get-Content -Raw $header) -notmatch ('"n?' + [regex]::Escape($version) + '"')
    $lameTests = "$tests\mp3lame-port"
    if ($old -or ((Test-Path "$tests\vcpkg\status") -and (!(Test-Path $lameTests) -or (Get-Content -Raw $lameTests) -ne $lameFiles))) {
        Remove-Item -Recurse -Force $tests
    }
    & "$vcpkg\vcpkg.exe" install 'ffmpeg[ffmpeg,mp3lame,opus,speex,zlib]' `
        --triplet $triplet --host-triplet $triplet --classic --overlay-ports $lame --x-install-root $tests --recurse
    if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
    Set-Content -NoNewline -Path $lameTests -Value $lameFiles
    Write-Output "The tests' ffmpeg is in $tests\$triplet\tools\ffmpeg"
}
