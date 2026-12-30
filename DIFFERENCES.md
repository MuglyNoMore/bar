# How this version differs from Walrusbonzo/barfoo

This branch, `walrusbonzo-0.1.5-combined`, is Walrusbonzo/barfoo 0.1.2 (main at `f398d9f`) with MuglyNoMore's changes on top. The
number is only in the branch's name: the program still calls itself 0.1.2.

| | This branch | Pull request [#5](https://github.com/Walrusbonzo/barfoo/pull/5) | Walrusbonzo main |
|---|---|---|---|
| Convert to MKA (FLAC in Matroska) | Yes | Yes | No |
| Convert to MKA (original track, not converted; keeps Dolby Atmos and DTS:X) | Yes | Yes | No |
| Setting: empty all playlists when barfoo closes | Yes, **on** by default on Windows | Yes, **off** by default | No, only the tick for a single playlist |
| `crash.log` beside `barfoo.db` | Yes | Yes | No |
| Name files from the XML used for tagging | Yes | No | No |

Everything else is the same in all three.

## Only in this branch

- **Naming files from the tagging XML**, in Look up tags: renames audio files and disc images in their folder, with a pattern for each. A
  disc's XML and a hybrid WavPack's correction file are renamed along with it. It is in `src/fileops.rs`, `src/ui/lookup.rs`,
  `src/ui/actions.rs`, `src/titlefmt.rs` and `src/metabase.rs`.
- **Playlists are emptied on close unless told otherwise.** On Windows this is so until it is changed in Settings > Library, or while a
  file named `keep-playlist` is beside the program. The code is in `src/db.rs`.
