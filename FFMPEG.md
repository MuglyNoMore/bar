# Where Barfoo uses FFmpeg

The player, daemon, Android engine and command-line utilities link three shared libraries directly through [ffmpeg-next](Cargo.toml). The `ffmpeg` executable is only used by development tests and benchmarks. Barfoo does not call `ffprobe`.

| Shared library | Main uses |
|---|---|
| libavcodec | Audio decoding, compressed frame parsing and MP3/AAC encoding |
| libavformat | File probing, packet input, seeking, metadata, container writing and compressed packet input |
| libavutil | Sample formats, channel layouts, frames, metadata dictionaries and error handling |

Android and Windows use FFmpeg’s libopus wrapper with floating-point output. Both disable libswresample and pass raw DSD from FFmpeg to Barfoo’s filter. Linux uses the distribution’s FFmpeg, which may load libswresample internally. Only Linux reference tests call its API directly.

## File editing

[Barfoo's remuxer](src/tags/remux.rs) copies compressed packets in process. Edits go to a temporary file before replacing the original.

| Operation | Formats and conditions | Source |
|---|---|---|
| Optimise or minimise file layout | The [native MP4 editor](src/tags/mp4.rs) relocates progressive files. Fragmented files, offset overflow and unsupported layouts use the remuxer. | [optimize](src/tags.rs#L557) |
| Remove all tags and pictures | MP4 with track references (including chapters) or unsupported layouts. Simple files use the native editor. | [remove_all](src/tags.rs) |

[Ogg editing](src/tags/edit.rs) uses Lofty for Vorbis, Opus and Speex. [FLAC in Ogg](src/tags/ogg.rs) uses Barfoo’s FLAC metadata editor and ogg_pager. All four support stripping fields and pictures without FFmpeg.

[Ogg metadata reads](src/tags/ogg.rs) use Barfoo’s virtual filesystem and verify the checksums and sequence of the header pages. Properties and cover lookup read Vorbis, Opus, Speex and Ogg FLAC comments, including legacy COVERART and FLAC picture blocks. Text-only reads skip image decoding. Unsupported headers, interleaved streams encountered in the headers, damaged pages, headers over 64 MiB and more than 4,096 fields fall back to FFmpeg. Playback and playlist probing still use FFmpeg for Ogg stream input.

Ordinary MP3 and MP4 tag writes use Lofty. For MP3 properties and artwork Barfoo reads ID3v2 and ID3v1 with Lofty through the virtual filesystem. Text-only reads skip pictures. APE tags, unsupported headers and parse failures use FFmpeg as a fallback. Playlist probes still use FFmpeg for MP3 stream parameters and the tags it returns with them. [MP3 tag removal](src/mp3fix.rs#L414) copies the audio region, including its Xing/LAME header. Tag reads can still need the libraries.

## Linked libraries in the player and tools

| Feature | What FFmpeg supplies | Main implementation |
|---|---|---|
| Startup | Library initialisation, error reporting and log level. | [main](src/main.rs#L108), [decode](src/decode.rs#L17) |
| Library scans, playlist additions, refresh and file properties | Best audio stream, codec, sample rate, channels, valid bits, duration, bitrate, container and stream tags. Standalone FLAC, common PCM WAV and AIFF files and supported DSF and DFF files have native probes. Barfoo probes WavPack directly, including floating-point files. It falls back to FFmpeg for unknown lengths, cut streams, legacy ID3v1 tags and unsupported headers. | [probe_file](src/decode.rs#L1856) |
| Tags and album artwork | Read metadata, count attached pictures, detect and extract a front cover or first picture. Standalone FLAC reads its own metadata and pictures. Lofty reads APEv2 text and covers in WavPack and [ID3v2 text and covers](src/tags.rs) in MP3, DSF and DFF. | [read_with_pictures](src/tags.rs#L111), [has_picture](src/tags.rs#L610), [embedded_cover](src/tags.rs#L675) |
| File and container input | Open files, identify streams, split audio into packets, read timestamps and seek. On Android, Barfoo supplies SMB/NFS read and seek callbacks. | [open_input](src/decode.rs#L480), [VFS](src/vfs.rs#L440) |
| General audio decoding | The selected FFmpeg audio decoder handles formats outside Barfoo's native paths. Examples include ALAC, APE, TTA, TAK, MP3, MPEG audio, AAC, Vorbis, Opus, Musepack, WMA, AC-3 and E-AC-3. The installed FFmpeg build determines the full set. | [open_plain](src/decode.rs#L678) |
| WAV and AIFF | Barfoo reads integer and floating-point PCM, speaker masks, RIFF INFO and basic AIFF text. FFmpeg handles compressed or unsupported variants, richer metadata and artwork. | [PCM reader](src/pcm.rs) |
| FLAC and WavPack | Native standalone FLAC and WavPack decoding, including 32-bit floating-point samples. FFmpeg extracts FLAC packets from Ogg, Matroska and MP4, and handles some bare FLAC identification. | [FLAC source](src/flacsrc.rs), [WavPack dispatch](src/decode.rs#L678), [WavPack probe](src/wavpack/mod.rs#L648), [APEv2](src/tags.rs#L470) |
| MLP, TrueHD and Atmos | FFmpeg supplies packets and timing from files and Blu-ray. Barfoo decodes MLP/TrueHD and handles Atmos itself. DVD-Audio MLP has its own disc reader. | [MLP source](src/mlpsrc.rs) |
| DTS family | FFmpeg identifies profiles, extracts packets and decodes core, lossy and unsupported variants. Barfoo decodes supported DTS-HD MA streams. Unwrapping DTS hidden in stereo PCM also uses FFmpeg's DTS decoder. | [DTS source](src/dtssrc.rs), [wrapped DTS](src/decode.rs#L572) |
| Blu-ray | Barfoo calls libbluray directly for playlists, chapters and disc access. FFmpeg demultiplexes the supplied transport stream, selects audio by PID, probes streams and handles seeking with Barfoo's index. | [Blu-ray input](src/bluray.rs#L764), [probe](src/decode.rs#L1979) |
| DVD-Video and DVD-Audio | Barfoo unpacks and decodes 16-, 20- and 24-bit LPCM on both disc types. DVD-Video uses FFmpeg parsers and decoders for AC-3, MPEG audio and DTS. | [DVD-Video](src/dvdv.rs), [disc dispatch](src/decode.rs#L761) |
| DSF/DFF, SACD and DST | Barfoo reads DSF, DFF and SACD directly and normally decompresses DST. Barfoo reads a single ID3v2 tag from a DSF trailer or a DFF ID3 chunk at the top level or inside PROP. Unknown layouts, inconsistent tag boundaries, tags over 64 MiB and parse errors fall back to FFmpeg for probing. Setting `BARFOO_FFMPEG_DST` selects FFmpeg's DST decoder for comparison on the PCM path. Native DSD streaming can bypass PCM conversion. | [DSF and DFF reader](src/dsdfile.rs), [DSD source](src/dsdsrc.rs), [SACD](src/decode.rs#L738), [DFF](src/decode.rs#L857) |
| DSD to PCM | Barfoo's native 96-tap filter converts each DSD channel to float at one eighth of the bit rate, including after DST or WavPack decompression. If the output rate differs, Barfoo uses the shared resampler below. | [DSD conversion](src/dsdpcm.rs), [filter](src/dsdpcm/filter.rs) |
| Resampling and sample formats | Playback, DSD, DLNA, phone output and the converter use [direct libsoxr](src/soxr.rs) with linear-phase filtering. Precision defaults to 28 bits. Settings > Resampling changes it for local PCM and DSD playback. The converter has its own SoX precision setting. Linux loads the library on demand. Windows imports its DLL. Android links it statically. Without libsoxr, requests to change rate return an error. Barfoo prepares MP3 and AAC input planes directly and uses its own speaker matrix if the encoder changes the layout. | [playback](src/decode.rs#L121), [converter](src/convert.rs), [encoder input](src/lossy.rs#L278) |
| HDMI bitstream passthrough | FFmpeg supplies packets and codec profiles. [Barfoo’s native writer](src/spdif/burst.rs) wraps AC-3, E-AC-3, DTS, DTS-HD and TrueHD in IEC 61937 bursts. | [passthrough](src/spdif.rs) |
| Converter | MP3 via libmp3lame and AAC via FFmpeg's encoder. FFmpeg writes MP3 with ID3/Xing information and AAC in M4A via the ipod muxer. FLAC and WavPack encoders are native. | [lossy encoding](src/lossy.rs), [converter](src/convert.rs#L829) |
| Phone and DLNA streaming | Low-quality phone output uses LAME V4 via FFmpeg. High-quality phone output uses native FLAC. Transcoding can use the common decoder and resampler. Barfoo [names speaker layouts](src/speakers.rs) and shows a channel count for ambiguous assignments. Direct file delivery bypasses transcoding. | [phone streaming](src/convert.rs#L739), [HTTP server](src/httpd.rs) |
| Shared infrastructure | Frames, packets, buffers, channel layouts at codec and container boundaries, dictionaries, options, errors and time bases. Only FFmpeg decoders allocate a receive frame in Barfoo. Native decoders pass the sample format, channel count and rates to the resampler and supply PCM slices. FFmpeg may still allocate frames internally when probing containers. | [decode](src/decode.rs), [DSD](src/dsdpcm.rs), [DTS](src/dtssrc.rs) |

ReplayGain scanning, device profiling, conversion, command-line probing, PCM extraction, checksums and verification inherit the relevant input and decoder paths. Barfoo implements the loudness and checksum calculations itself. See [ReplayGain](src/rg.rs), [profiles](src/profile.rs) and [commands](src/main.rs).

## Tests and benchmarks

- [MLP/TrueHD](src/mlp/tests.rs) and [DTS](src/dts/tests.rs) compare native output with FFmpeg. [Decoder tests](src/decode.rs#L2877) also use FFmpeg to create containers.
- [Built-in benchmarks](src/bench.rs#L408) and tests use FFmpeg's experimental [MLP/TrueHD encoders](src/mlp/made.rs#L796) to make test streams.
- [Artwork](src/art.rs#L115), [tag editing](src/tags/edit.rs#L344) and [passthrough](src/spdif.rs) tests launch the executable to make fixtures. Some skip when it is unavailable.
- [Benchmark tools](tools/bench/README.md) build a comparison FFmpeg, call the executable to prepare clips and use the libraries for [reference timings and comparisons](tools/bench/suite.rs).

## Builds and further reductions

- [Cargo](Cargo.toml) enables format (which includes codec). Only the test dependency enables software resampling. Device registration, filter graphs and video scaling are disabled.
- [Android](android/native/build-deps.sh) builds the three libraries without programs. The [engine build](android/native/build-engine.sh) stages three shared libraries beside Barfoo. [Windows](windows/setup-deps.ps1) installs libsoxr separately from FFmpeg. Barfoo imports the SoX DLL directly so the [packager](windows/package.ps1) includes it and its dependencies.
- The [FFmpeg 9.1 audio decoder list](tools/ffmpeg-audio.txt) uses configure names. It omits alternate AAC, AC-3 and MPEG audio implementations that Barfoo never selects. Check that avcodec_find_decoder still selects the same decoder for every audio codec ID. Compare the enabled audio decoders with a full build after upgrades. The only enabled protocol is file. Android supplies its own network callbacks.
- Android and Windows [exclude standalone non-audio demuxers](tools/ffmpeg-skip-demuxers.txt) by configure name. New demuxers stay enabled by default. Keep containers with audio, including video files, and the readers used by FFmpeg’s `set_codec_from_probe_data` in `libavformat/demux.c`. For example, without `mpegvideo`, probing MPEG-PS can identify a video stream as another MP3 track. When updating the list, compare the type and codec of every stream, attached pictures and decoded PCM against the full demuxer build.
- Android needs opus-1.6.1 unpacked under `$DEPS/src` from [Xiph](https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz) (SHA-256 `6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1`). It is linked statically into libavcodec. Windows uses vcpkg’s opus feature.
- Android and Windows link libbluray directly. [Barfoo supplies its own playlist stream](src/bluray.rs#L785), so neither package needs FFmpeg’s Blu-ray protocol. Android also avoids embedding a second copy of libbluray in libavformat.
