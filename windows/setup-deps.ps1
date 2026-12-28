# Builds the shared FFmpeg, libbluray and GTK 4 that barfoo links against on Windows, with
# vcpkg, into barfoo\ in the vcpkg folder. Needs VCPKG_ROOT, which must not be in a user's own
# folder: some libraries keep the path they were built for.
# -DaemonOnly leaves GTK out.
#
# FFmpeg must be 9.1 or later, as in the other builds: `git pull` in the vcpkg folder brings its
# ports up to date. An FFmpeg of another version than the port's is built again.
#
# vcpkg's ffmpeg port has no libbluray option, and barfoo reads Blu-ray discs through FFmpeg's
# `bluray:` protocol, so the port is copied and given a `bluray` feature. Its LAME is 3.100,
# so barfoo has its own port of 4.1, in windows\ports.

param([switch]$DaemonOnly)

$ErrorActionPreference = 'Stop'
$vcpkg = $env:VCPKG_ROOT
if (-not $vcpkg -or -not (Test-Path "$vcpkg\vcpkg.exe")) { throw 'Set VCPKG_ROOT to a bootstrapped vcpkg folder.' }

$version = [string](Get-Content -Raw "$vcpkg\ports\ffmpeg\vcpkg.json" | ConvertFrom-Json).version
if ([version]$version -lt [version]'9.1') { throw "vcpkg's FFmpeg is $version, and barfoo needs 9.1: run git pull in $vcpkg." }

$root = "$vcpkg\barfoo"
$overlay = "$root\overlay-ports"
$port = "$overlay\ffmpeg"
if (Test-Path $port) { Remove-Item -Recurse -Force $port }
New-Item -ItemType Directory -Force $overlay | Out-Null
Copy-Item -Recurse "$vcpkg\ports\ffmpeg" $port
# Copied as well: used from here, vcpkg's records would name this folder.
$lame = "$overlay\mp3lame"
if (Test-Path $lame) { Remove-Item -Recurse -Force $lame }
Copy-Item -Recurse "$PSScriptRoot\ports\mp3lame" $lame

# Edited as text: files are written without a BOM, which vcpkg requires.
$utf8 = New-Object System.Text.UTF8Encoding $false
function Edit-PortFile($file, $find, $replace) {
    $text = [IO.File]::ReadAllText($file)
    $at = $text.IndexOf($find)
    if ($at -lt 0) { throw "The vcpkg ffmpeg port has changed: '$find' is not in $file" }
    $text = $text.Substring(0, $at) + $replace + $text.Substring($at + $find.Length)
    [IO.File]::WriteAllText($file, $text, $utf8)
}
Edit-PortFile "$port\vcpkg.json" '    "xml2": {' @'
    "bluray": {
      "description": "Blu-ray discs through libbluray",
      "dependencies": [
        "libbluray"
      ]
    },
    "xml2": {
'@
Edit-PortFile "$port\portfile.cmake" 'if("xml2" IN_LIST FEATURES)' @'
if("bluray" IN_LIST FEATURES)
    set(OPTIONS "${OPTIONS} --enable-libbluray")
else()
    set(OPTIONS "${OPTIONS} --disable-libbluray")
endif()

if("xml2" IN_LIST FEATURES)
'@

$triplet = 'x64-windows-release'
# "install" leaves an older version as it is.
$header = "$root\$triplet\include\libavutil\ffversion.h"
if ((Test-Path $header) -and (Get-Content -Raw $header) -notmatch ('"n?' + [regex]::Escape($version) + '"')) {
    & "$vcpkg\vcpkg.exe" remove "ffmpeg:$triplet" --classic --overlay-ports $overlay --x-install-root $root
    if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
}
# --recurse below lets a changed feature list rebuild what is installed. soxr is the resampler barfoo asks FFmpeg for, mp3lame its MP3 encoder.
$packages = @('ffmpeg[core,avcodec,avdevice,avfilter,avformat,swresample,swscale,ffmpeg,zlib,bluray,soxr,mp3lame]')
# pkgconf is how the GTK crates find the libraries.
if (-not $DaemonOnly) { $packages += 'gtk', 'pkgconf' }
& "$vcpkg\vcpkg.exe" install @packages `
    --triplet $triplet --host-triplet $triplet --classic `
    --overlay-ports $overlay --x-install-root $root --recurse
if ($LASTEXITCODE -ne 0) { throw "vcpkg failed ($LASTEXITCODE)" }
Write-Output "The libraries are in $root\$triplet"
