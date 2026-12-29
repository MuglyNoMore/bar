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
- **Opens a disc's tag XML.** Dropping `Album.xml` in (or adding it, or naming it in an .m3u) adds the ISO
  beside it with the same name, or the Blu-ray folder it is in; `barfoo.xml` adds the files it has tags
  for. An XML under another name finds its ISO by the id in it (`src/xmllist.rs`, `metabase::store_id`).
- **Asks which versions of a disc to add.** A disc with its music in several formats or channel layouts
  (2.0, 5.1, 7.1...) shows them when it is added, to tick. What ISO Track Loading would pick is ticked to
  begin with. The choice can be repeated for the other discs of the same add. A new "Ask which versions to
  add" box in Settings > ISO Track Loading (`iso.ask`, on by default) turns it off; "Load all tracks" also does.
  - `src/ui/versions.rs` is the window. `scan::spawn` takes a channel to ask on and waits for the answer
    there, so the playlist keeps the order of the files. Adds from the phone app never ask.
  - A Blu-ray's lossy copies (AC-3, DTS beside a lossless stream) are offered too. They used to be left out
    everywhere, and still are when barfoo picks. They share tags with the other versions of the same songs.
- **Fix: writing tags to a Blu-ray disc ended the program on Windows.** `Handle::read_file` (`src/bluray.rs`)
  released memory from libbluray's DLL with barfoo's own C library, which differs in the MinGW build. The
  file is now read through `bd_open_file_dec` into barfoo's own memory. The XML written is unchanged.
- **Opens .m3u and .m3u8 playlist files.** New `src/m3u.rs` reads them; `scan::expand` puts the files they
  name in their place, so Add file(s), drag and drop, the command line and the new menu entry "Open playlist
  file (.m3u)..." all take them. Files that aren't there and internet streams are left out and reported in the
  problem log. Playlist files inside an added folder are passed over. A playlist file the Windows launcher
  put in a playlist ("Open with") is replaced by its files when barfoo starts (`src/ui.rs`).
- **Catalog number in the Discogs lookup.** Look up tags has a Catalog number box when the source is
  Discogs. It narrows the search by artist and album; if nothing fits all three, the catalog number is
  searched alone. It also works with the album left empty (`discogs::search`, `src/ui/lookup.rs`).
- **XML file as a tagging source.** Look up tags has a third Source, "XML file": choose any
  metabase XML (such as a DVD-Audio `Album.xml` from foobar2000's SACD plugin), wherever it is and
  whatever it is called.
  - New `src/xmltags.rs` reads the file's tags and ReplayGain per track. The disc structure
    entries (`dvda_*`) are not tags.
  - Tracks are matched to the selected disc tracks by id, not by title or length: DVD-Audio
    `titleset.title.track` (for example `1.3.2`) becomes barfoo's `titleset*10000 + title*100 +
    track`; SACD and Blu-ray ids are turned into barfoo's the way the sidecar XML does
    (`metabase::disc_kind`, `disc_track_id`). If no id matches, the usual match by track number
    applies. Tags are written through the normal path, so for an ISO they land in the XML beside it.
  - `src/ui/lookup.rs`: the XML row (file box and Choose...) replaces the search rows for this source.
- **Names files from the tagging XML.** Look up tags has "Rename the files too, from the XML's tags" when the
  source is an XML file: off until ticked, with an editable pattern, both remembered (`lookup.rename*`).
  - Audio files are named from their own tags (`[%discnumber%.]%tracknumber%. %title%`), a disc image from the tags all the
    XML's songs share (`[%album artist% - ]%album%`). Cue sheets and disc folders keep their names.
  - The preview lists the new names. Nothing is overwritten, and a file whose tags lack part of the name keeps its own.
  - Files are renamed before the tags are written. A disc's own XML, or a file's entry in `barfoo.xml`, is renamed with
    it (`fileops::plan_names`, `rename_tagged`, `metabase::file_renamed`), and playlists follow.
- **DVD-Video discs.** An .iso with VIDEO_TS (and no DVD-Audio titles) plays: chapters are the songs, and its
  AC-3, DTS, LPCM and MPEG streams are versions to choose from. CSS-protected discs are refused. New
  `src/dvdv.rs`; `probe_dvdv` and `Source::Dvdv` in `src/decode.rs`; metabase type "DVDV" (`src/metabase.rs`).
  This replaces the code setup9 had, whose source was never pushed: song numbers, store ids and tag files are
  the same (checked against setup9 on test discs), so discs tagged with setup9 keep their tags.
- **Match in order.** Look up tags can name the selected tracks after a release's songs one after another when
  they don't match by title and length, such as a disc with "Chapter 1" titles and more or fewer tracks than
  the release (`musicbrainz::in_order`, `src/ui/lookup.rs`). A tick box, with lists to choose which selected
  track is the first and which song it gets. It is ticked by itself when nothing matches otherwise. A disc's
  versions of one song (stereo and surround) get the same song. The preview shows the result before writing.
- **Volume for each channel.** A button beside the volume slider opens one slider per channel of the
  playing track (stereo 2, 5.1 six, and so on; `ui/channels.rs`), -30 to +6 dB, double-click to reset.
  The engine applies the trims in the ReplayGain stage in one rounding (`engine::scale`), so at 0 dB
  samples are untouched and playback stays bit-perfect. Settings are kept in `channels.gain`. Not
  applied to bitstream passthrough, DLNA or phone output (the button is greyed there).
- **No separate launcher on Windows.** What `barfoo.exe`, the launcher, did is in barfoo itself, so `barfoo.exe` is
  now the player:
  - Files and folders can be named on the command line (`barfoo <paths...>`), and "Open with" uses that. They are added
    to the current playlist the same way as with Add file(s), disc images and playlist files included.
  - If barfoo is open already, the new one gives it the files and ends (`src/ui/handover.rs`: a locked file says who is
    first, notes in `%LOCALAPPDATA%\barfoo\open` carry the names). GTK's own way needs D-Bus: under Wine it opened a
    second window on the same playlists. Files opened together are added in order of name.
  - Settings > Library > **Empty the playlists when barfoo closes** (`ui.empty_on_close`): on by default on Windows, off
    elsewhere. Until it is set, a `keep-playlist` file beside the program still turns it off. After a crash the
    playlists are emptied at the next start (`Db::window_opens`).
- **Remembers files it has read.** New `src/filecache.rs`: adding a file or disc again takes its details from
  `filecache.db` (beside `barfoo.db`, so emptying the playlists leaves it alone) while its size, date and time of
  last change, and those of its tag XML, cue sheet or Blu-ray folder, are the same. Refreshing and everything
  after a tag edit read the file itself. Failures aren't remembered. Settings > Library > Remembered files shows
  how many there are and can forget them. Raise `VERSION` there whenever probing gives something new.
- **Loads at speed from the start.** New `src/readers.rs`: adding and refreshing begin with 8 files at once on an
  SSD, 2 on a hard drive and 4 on a network or unknown drive (Windows is asked which it is), then half as
  many again each second while that helps. It used to begin with 2 and add one every 4 seconds.
- **Faster sorting.** `sort::sort` works out each track's sort key once; `sort::compare` still defines the order and
  a test checks that they agree for every column. The new order is saved in the background
  (`db::OrderSaver`), which finishes before barfoo closes. Tracks being added go in a few at a time, so the
  window stays responsive.
- **Fix:** `src/main.rs` had `mod musicbrainz;` ungated since the Discogs change, and `mod discogs;`
  gated in its place. Both are behind the `gui` feature again, as `musicbrainz` was originally.
- **`windows/barfoo.nsi`**: the NSIS script for the Windows 11 installer (see below).
- Tested: Discogs parsing unit tests and the existing test suite pass on a Linux build; confirmed
  working with a real Discogs token and the installer on Windows 11.

## In the Windows installer, not in this repository

These were part of earlier work on the Windows package. The original source does not contain them.

- **`barfoo.exe`** is the program without a console window (Windows GUI subsystem). **`barfoo-cli.exe`** is the
  same build as a console program, for commands such as `isoformats`. (Up to setup12, `barfoo.exe` was a launcher whose
  source was lost, and the player was `barfoo-app.exe`. When upgrading, the installer keeps that name as a copy of
  `barfoo.exe`, for shortcuts pinned to the taskbar.)
- The installer registers barfoo under "Open with" for .flac .wav .mp3 .m4a .aac .ogg .opus .wv .ape .aif
  .aiff .dsf .dff .iso .cue .mka .wma .m3u .m3u8, adds Start menu and optional desktop shortcuts, and an uninstaller.
- It removes each signed-in user's own "Open with" entry for `barfoo.exe`, which goes before the installer's and could
  keep starting an older copy in another folder.
- The installer's README has Discogs and XML file sections.

## How the current Windows build was made

- Cross-compiled on Linux with MinGW (target `x86_64-pc-windows-gnu`) against the FFmpeg 9.0.2, GTK 4 and
  other DLLs from the earlier installer, instead of Visual Studio as `windows/build.ps1` does.
- If rustup can't fetch the target's standard library, `-Zbuild-std=std,panic_unwind` with the `library` folder
  of rust-lang/rust at the compiler's tag builds it (`RUSTC_BOOTSTRAP=1`).
- The icon comes from `windows/barfoo.rc`. `barfoo-cli.exe` is the build
  as it comes; `barfoo.exe` is the same file with its PE subsystem set to GUI (2 instead of 3).
- The installer is built with `makensis -DSTAGE=<folder with the files> windows/barfoo.nsi`, where the folder
  holds the exes, DLLs, `share`, `licenses`, `README.txt` and the phone app. `barfoo.ico` must sit one
  folder above it.
