# Builds the shared FFmpeg, libbluray and GTK 4 that barfoo links against on Windows, with
# vcpkg, into barfoo\ in the vcpkg folder. Needs VCPKG_ROOT, which must not be in a user's own
# folder: some libraries keep the path they were built for.
# -DaemonOnly leaves GTK out.
#
# FFmpeg must be 9.1 or later, as in the other builds: `git pull` in the vcpkg folder brings its
# ports up to date. An FFmpeg of another version than the port's is built again.
#
# Barfoo links libbluray directly for playlist access. The overlay supplies LAME 4.1
# from windows\ports in place of vcpkg's 3.100.

param([switch]$DaemonOnly)

$ErrorActionPreference = 'Stop'
$vcpkg = $env:VCPKG_ROOT
if (-not $vcpkg -or -not (Test-Path "$vcpkg\vcpkg.exe")) { throw 'Set VCPKG_ROOT to a bootstrapped vcpkg folder.' }

$version = [string](Get-Content -Raw "$vcpkg\ports\ffmpeg\vcpkg.json" | ConvertFrom-Json).version
if ([version]$version -lt [version]'9.1') { throw "vcpkg's FFmpeg is $version, and barfoo needs 9.1: run git pull in $vcpkg." }

$root = "$vcpkg\barfoo"
$overlay = "$root\overlay-ports"
# Restrict the stock port to audio decoding and local file access.
$port = "$overlay\ffmpeg"
if (Test-Path $port) { Remove-Item -Recurse -Force $port }
New-Item -ItemType Directory -Force $overlay | Out-Null
Copy-Item -Recurse "$vcpkg\ports\ffmpeg" $port
$audio = (Get-Content "$PSScriptRoot\..\tools\ffmpeg-audio.txt") -join ','
$skipDemuxers = (Get-Content "$PSScriptRoot\..\tools\ffmpeg-skip-demuxers.txt") -join ','
if (-not $audio -or -not $skipDemuxers) { throw 'Missing FFmpeg component lists.' }
$options = "--disable-network --disable-protocols --enable-protocol=file --disable-decoders --enable-decoder=$audio --disable-demuxer=$skipDemuxers --disable-muxer=spdif,ogg"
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
# vcpkg install retains features. Drop older FFmpeg builds that included the
# Blu-ray protocol, SoX or swresample before installing the updated port.
$oldFeatures = $false
if (Test-Path "$root\vcpkg\status") {
    $installed = & "$vcpkg\vcpkg.exe" list ffmpeg --classic --x-install-root $root
    if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
    $changed = !(Test-Path $stamp) -or (Get-Content -Raw $stamp) -ne $options
    $oldFeatures = ($changed -and ($installed -match "^ffmpeg:$triplet\s")) -or $installed -match "^ffmpeg\[(bluray|soxr|swresample)\]:$triplet\s"
}
$tools = "$root\$triplet\tools\ffmpeg\ffmpeg.exe"
$header = "$root\$triplet\include\libavutil\ffversion.h"
if ($oldFeatures -or (Test-Path $tools) -or ((Test-Path $header) -and (Get-Content -Raw $header) -notmatch ('"n?' + [regex]::Escape($version) + '"'))) {
    & "$vcpkg\vcpkg.exe" remove "ffmpeg:$triplet" --classic --overlay-ports $overlay --x-install-root $root
    if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
}
# --recurse below lets a changed feature list rebuild what is installed. Barfoo links the soxr DLL directly and uses mp3lame through FFmpeg.
# Use libopus so FFmpeg does not need swresample.
$packages = @('ffmpeg[core,avcodec,avformat,opus,zlib,mp3lame]', 'soxr', 'libbluray')
# pkgconf is how the GTK crates find the libraries.
if (-not $DaemonOnly) { $packages += 'gtk', 'pkgconf' }
& "$vcpkg\vcpkg.exe" install @packages `
    --triplet $triplet --host-triplet $triplet --classic `
    --overlay-ports $overlay --x-install-root $root --recurse
if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
Set-Content -NoNewline -Path $stamp -Value $options
Write-Output "The libraries are in $root\$triplet"
