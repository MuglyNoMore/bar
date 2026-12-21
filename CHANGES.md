# Changes from the original source

This lists what differs between the original `barfoo-main` source and what is in this repository,
and between the original Windows package and the current `barfoo-setup.exe`.

## In this repository (source)

- **Discogs as a tagging source** (merged in pull request #1).
  - New `src/discogs.rs`: searches Discogs and reads a release into the same `Release` types
    MusicBrainz uses, so track matching, the preview and tag writing are shared.
  - `src/ui/lookup.rs`: the window is now "Look up tags", with a Source box (MusicBrainz or
    Discogs). Discogs asks for a personal access token (discogs.com > Settings > Developers), which is
    remembered. The last source chosen is remembered. Release links and ids work for both sources.
  - `src/musicbrainz.rs`: `Release` gained `discogs`, `genre`, `style` and `cover_url`. Tags written from
    Discogs add `genre`, `style`, `discogs_release_id` and `discogs_master_id` instead of the
    MusicBrainz ids. The front cover is saved from Discogs when the folder has no picture.
  - `src/ui.rs`, `src/main.rs`: the menu entry is "Look up tags (MusicBrainz or Discogs)..." and the new
    module is registered.
- **`windows/barfoo.nsi`**: the NSIS script for the Windows 11 installer (see below).
- Tested: Discogs parsing unit tests and the existing test suite pass on a Linux build; confirmed
  working with a real Discogs token and the installer on Windows 11.

## In the Windows installer, not in this repository

These were part of earlier work on the Windows package. The original source does not contain them.

- **`barfoo.exe` is a small launcher.** It starts `barfoo-app.exe` without a terminal window and empties
  the playlists when barfoo closes (playlists themselves and settings stay). An empty file named
  `keep-playlist` beside `barfoo.exe` keeps the playlists between runs. For "Open with" it puts the file
  in the first playlist before barfoo starts, and for disc images (.iso, .cue) it opens the Add file(s)
  window and enters the name. **Its source code is not in this repository**: only the compiled exe
  exists, carried over unchanged from the earlier installer.
- **`barfoo-app.exe`** is the program without a console window (Windows GUI subsystem).
  **`barfoo-cli.exe`** is the console build, for commands such as `isoformats`.
- The installer registers barfoo under "Open with" for .flac .wav .mp3 .m4a .aac .ogg .opus .wv .ape .aif
  .aiff .dsf .dff .iso .mka .wma, adds Start menu and optional desktop shortcuts, and an uninstaller.
- The installer's README has a Discogs section.

## How the current Windows build was made

- Cross-compiled on Linux with MinGW (target `x86_64-pc-windows-gnu`) against the FFmpeg 9.0.2, GTK 4 and
  other DLLs from the earlier installer, instead of Visual Studio as `windows/build.ps1` does.
- The icon comes from `windows/barfoo.rc`. `barfoo-app.exe` is the same build with its PE subsystem set to GUI.
- The installer is built with `makensis -DSTAGE=<folder with the files> windows/barfoo.nsi`, where the folder
  holds the exes, DLLs, `share`, `licenses`, `README.txt` and the phone app. `barfoo.ico` must sit one
  folder above it.
