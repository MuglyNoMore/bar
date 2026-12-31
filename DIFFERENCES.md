# How this version differs from Walrusbonzo/barfoo

This branch, `walrusbonzo-0.1.5-combined`, is Walrusbonzo's main at `810c928` (version 0.1.2, with pull request
[#5](https://github.com/Walrusbonzo/barfoo/pull/5) merged) plus the changes below. The number 0.1.5 is only in the branch's name: the
program still calls itself 0.1.2.

| | This branch | Walrusbonzo main at `810c928` |
|---|---|---|
| Setting: empty all playlists when barfoo closes | **On** by default on Windows | **Off** by default |
| Command prompt when barfoo starts on Windows | No | Yes, until it has loaded (the fix is on their branch `mka-and-crash-log`) |
| Installer removes libraries left by the 0.1.2 combined setup of December 30 | Yes | No |

Both MKA formats, the crash log and naming files from the tagging XML are in both.

**Playlists on close.** In this branch, on Windows, they are emptied until this is changed in Settings > Library, unless a file named
`keep-playlist` is beside the program. The code is in `src/db.rs`.
