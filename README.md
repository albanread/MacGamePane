# MacGamePane

A retro-2D-game audio + graphics engine for macOS, in Rust — a reusable
**component for building 2D retro-style games**: the kind of layered,
palette-indexed, sprite-driven, chiptune-scored engine that powered
1980s-1990s home computers and consoles, running today through Metal and
AVFoundation instead of custom silicon.

> **Status: a quick, working port — not a polished, hardened library yet.**
> Every subsystem below is real and tested (76 tests, several of which
> compile actual Metal shaders and run real GPU render/compute passes), and
> the end-to-end demo has been visually confirmed working. But this was
> built in one focused session, ported and adapted from three separate
> reference implementations rather than designed from scratch as a public
> API — expect rough edges, missing ergonomics, and API surfaces that will
> want revisiting before this is something you'd casually drop into a
> larger project without reading the source. Treat it as a solid
> foundation, not a finished 1.0.

## Why this exists

The same idea — palette-indexed graphics with per-scanline palette tricks
and a sprite layer, plus a small SFX synth and an ABC-notation tune player
— had already been built three separate times across sibling projects on
this machine: once in Modula-2 (`MacModula2`), once as a never-finished
Windows-derived stub, and once as a mature C++/Objective-C++ engine
(`SuperTerminalMetal`). MacGamePane exists to stop that cycle: one real,
standalone, Rust implementation that any future project (this author's
`MACVM` Smalltalk VM included, eventually) can just depend on instead of
rebuilding. The full research trail — which reference each piece was
grounded in, and why — is in [`docs/DESIGN.md`](docs/DESIGN.md).

## What's in it

### Audio (`macgamepane-audio`)

- **`synth`** — a software oscillator-stack SFX synthesizer: sine / square
  / saw / triangle / noise / pulse waveforms, a frequency sweep, a noise
  blend, an ADSR envelope, `tanh` soft-clip distortion, and echo/delay
  taps, all peak-normalized at the end. Eleven hand-tuned presets (`beep`,
  `coin`, `jump`, `zap`, `shoot`, `explode`, `powerup`, `hurt`, `click`,
  `bang`, `blip`) plus generic `tone`/`noise` builders. Fully deterministic
  given a seed (its own small linear-congruential RNG, threaded explicitly
  rather than hidden in global state, so tests — and your own code — can
  run it in parallel without racing).
- **`abc`** — a from-scratch ABC music notation parser: headers, inline
  fields, `%%MIDI` directives, key-signature-aware accidentals (with
  bar-line-scoped overrides), fractional/dotted durations, ties, broken
  rhythm, tuplets, chords, rests, repeat (`|: :|`) expansion, and
  multi-voice tunes — compiled down to a flat, time-sorted list of MIDI
  events with absolute millisecond timestamps, so playback does zero music
  theory at run time.
- **`wav`/`smf`** — read/write canonical 16-bit PCM `.wav`, and write
  Standard MIDI Files (format 0, with a real tempo meta event) from a
  parsed tune.
- **`voice`** — a small stateful multi-voice mixer: hold N independent
  notes at once, each with its own waveform/frequency/ADSR, a real
  attack→decay→sustain-held→release envelope *state machine* (not a
  fixed-duration effect — a note can be held indefinitely and released
  whenever you like).
- **`playback`** — live sound on a real Mac: `Sfx` drives `AVAudioEngine` +
  `AVAudioPlayerNode` for overlapping, non-blocking SFX playback from a
  rendered buffer; `play_tune_non_blocking`/`play_wav_non_blocking` play a
  tune or file through `AVMIDIPlayer`/`NSSound` on their own background
  thread, so nothing in this library ever stalls your game loop waiting
  for audio to finish.

### Graphics (`macgamepane-graphics`)

A layered, Metal-rendered game pane, composited in a fixed order every
frame:

- **`shader_pane`** (layer 0) — a full-screen background driven by a
  fragment shader *you* supply as an MSL string at runtime (just the
  `fmain` body — the vertex shader, a `Uniforms{time, aspect, params[8]}`
  block, and the full-screen triangle are handled for you). Compiled live
  via `MTLDevice::newLibraryWithSource:`, so you can swap shaders without
  recompiling Rust.
- **`indexed_pane`** (layer 1) — an 8-bit palette-indexed framebuffer:
  index 0 is always transparent (letting the shader layer show through),
  indices 1-15 are **per-scanline** palette entries (16 colours per line —
  classic raster-bar/copper-list tricks), indices 16-255 are a shared
  global palette. Drawing primitives (`pset`/`fill_rect`/`line`/`circle`/
  `disc`) operate on an **overscan world buffer genuinely bigger than the
  viewport**, panned smoothly by a scroll offset the compositor applies —
  draw your level once, then just move the camera. Eight named buffer
  slots (front, back, and six general-purpose "asset" buffers) so you can
  pre-render off-screen content and blit it in later.
- **`blitter`** — GPU compute-shader "bitblt" between any two buffer
  slots: unconditional copy, colour-keyed transparent copy (index 0 =
  skip), a bitwise AND/OR/XOR combine with the destination (the classic
  Amiga-blitter "minterm" idea, scoped to the three operations actually
  useful here), and a rectangular clear.
- **`sprites`** (layer 2) — 16-colour, multi-frame sprites, each with its
  *own* small palette, composited with per-instance position (world
  coordinates, so sprites scroll naturally with the camera), scale,
  rotation, and alpha. Persistent per-sprite GPU textures, reused until
  actually redefined. Bounding-box hit-testing between any two instances.
- **`text_overlay`** (layer 3) — a genuinely separate, always-composited-
  last text/HUD layer, so it survives whatever the indexed pane clears
  underneath it. Real seven-segment digit glyphs (the standard, well-known
  segment-bitmask table) for `0`-`9`/`:`/`-`; any other character (the
  whole alphabet, currently) draws as a correctly-spaced placeholder box
  rather than silently vanishing — good enough for score/timer HUDs today,
  a real font is future work.
- **`input`** — polled keyboard state (`key_held(code)`, backed by a
  first-responder `NSView` subclass) plus a minimal `GameController`
  hookup (first connected extended gamepad: buttons, left thumbstick).
- **`window`** — the `NSWindow`/`NSApplication`/`CAMetalLayer` boilerplate
  and a manual event-pump game loop, so a consumer just supplies a
  per-frame closure.

### `macgamepane-objc`

The shared raw Cocoa/AppKit/AVFoundation/GameController dispatch layer
everything above is built on — zero external crates (no `objc`/`objc2`
wrapper dependency), following the same `dlopen`/`dlsym` +
`objc_msgSend`-transmute approach as this author's other native-macOS
projects. (Metal itself goes through the `metal` crate rather than raw
dispatch — its pipeline/descriptor object graph was judged genuinely
harder to hand-roll correctly than anything else here; see
`docs/DESIGN.md` for the reasoning.)

## Try it

```sh
cargo run -p starfield_demo
```

Opens a window with a twinkling shader-generated starfield showing through
a sparse field of scattered, coloured platforms (proving the transparency
and overscan), a handful of animated coin sprites (arrow keys move the big
one), a text HUD, a synthesized "zap" on Space, and an ABC tune ("Twinkle
Twinkle") playing once at startup through the Mac's built-in synth.

## Using this from another project

No crates.io publish (`publish = false` throughout) — depend on it via a
relative path, the same convention its sibling `MACVM` project uses for
its own internal crates:

```toml
[dependencies]
macgamepane-audio = { path = "../MacGamePane/audio" }
macgamepane-graphics = { path = "../MacGamePane/graphics" }
```

Depend on just one half if you only need it — each pulls in
`macgamepane-objc` on its own.

## Build & test

```sh
cargo build   # whole workspace
cargo test    # 76 tests across both crates — several compile real MSL
              # shaders and run real Metal render/compute passes against
              # an actual MTLDevice, not mocks
cargo clippy
```

## What's deliberately not here yet

SID chip emulation, a bytecode voice-sequencer language, a fourth
tile-grid layer distinct from the indexed pane, advanced synthesis (FM,
additive, granular, physical modeling), a full reverb/chorus effects
chain, and gamepad rumble/haptics were all considered and explicitly
deferred rather than half-built — see `docs/DESIGN.md` §6 for the full
list and reasoning. If you need one of these, that's the place to start.

## License

BSD 2-Clause — see [`LICENSE`](LICENSE).
