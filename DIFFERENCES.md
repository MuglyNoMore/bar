# How this version differs from Walrusbonzo/barfoo

This branch, `walrusbonzo-0.1.5-combined`, is Walrusbonzo's main at `0120ee9` (version 0.1.3, with pull requests
[#5](https://github.com/Walrusbonzo/barfoo/pull/5) and [#6](https://github.com/Walrusbonzo/barfoo/pull/6) merged) plus the changes below. The number 0.1.5 is only in the branch's name: the
program calls itself 0.1.3.

| | This branch | Walrusbonzo main at `0120ee9` |
|---|---|---|
| Setting: empty all playlists when barfoo closes | **On** by default on Windows | **Off** by default |
| Start on Windows waits up to two seconds for a helper, `gdbus.exe`, that barfoo doesn't use | No | Yes (the fix is on their branch `mka-and-crash-log`) |
| Speaker icon on the button with a volume per channel, on Windows | Yes | No, a placeholder |
| Installer removes libraries left by the 0.1.2 combined setup of December 30 | Yes | No |

Both MKA formats, the crash log, naming files from the tagging XML and the start without a command prompt are in both.

**Playlists on close.** In this branch, on Windows, they are emptied until this is changed in Settings > Library, unless a file named
`keep-playlist` is beside the program. The code is in `src/db.rs`.
