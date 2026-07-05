# MacGamePane — design

A retro-2D-game audio + graphics engine for macOS, in Rust: a Metal-rendered
layered game pane (shader background, an 8-bit indexed framebuffer with
per-line palettes/overscan/front-back-asset buffers and a GPU blitter, a
sprite layer, a text overlay) plus an SFX synthesizer and ABC-notation tune
player, both played live via Cocoa/AVFoundation. Built to stop the same idea
being reinvented across sibling projects (see §1) — a real, standalone,
independently-tested library other projects (MACVM included) can depend on.

## 0. Scope and non-goals

- **Built now**: everything in `objc`/`audio`/`graphics` and the
  `starfield_demo` example — a real, working, tested engine, not a stub.
- **Not built now** (§7): SID chip emulation, a bytecode voice-sequencer
  language, a fourth tilemap-grid layer, advanced synthesis (FM/additive/
  granular/physical modeling), a full reverb/chorus effects chain, gamepad
  rumble/haptics, and — deliberately out of THIS repo's scope entirely —
  wiring any specific consumer (MACVM included) to depend on it.

## 1. Ground truth: three references, checked directly

The same idea — retro palette-indexed graphics with per-line palettes and
sprites, plus SFX synthesis and ABC tune playback — already exists three
times over in sibling projects on this machine:

- **`~/claudeprojects/MacModula2`** — a Modula-2 port, itself citing exact
  line numbers from a *fourth*, unreachable source (`newaudio-core`/
  `newaudio-abc`, pure Rust crates whose own source lives only at a Windows
  path, `E:\NewAudio\NewAudio\`, absent from every sister repo on this
  machine — confirmed by direct search). Its `library/sharedmod/Audio.mod`/
  `Abc.mod`/`WavFile.mod`/`SmfFile.mod` (SFX synth + ABC parser + file I/O)
  and `library/macrtmod/Sfx.mod`/`Sound.mod` (Cocoa playback) are fully read
  and are `audio/`'s primary source. Its `library/macrtmod/IndexedPane.mod`/
  `ShaderPane.mod` (a real, Metal-GPU-rendered game pane, "the macOS
  counterpart of the Windows GameViewGpu module") were read in full for
  their Metal-bridging mechanics and per-line-palette math, but have **no
  multi-buffer or blit concept at all** — single immediate-mode target,
  confirmed directly in `IndexedPane.mod`'s body.
- **`~/claudeprojects/SuperTerminalMetal`** (cloned fresh per request; a
  local copy pre-existed at `~/Framework`, same repo, same remote) — a
  mature C++/Objective-C++ engine. Its `Audio/` (`ABCParser`, `SynthEngine`,
  `MidiEngine`, `CoreAudioEngine`, `SIDPlayer`, a `Voice/` stateful-mixer
  subsystem) and `Metal`/`Display`/`Tilemap` (the indexed framebuffer +
  blitter + sprite + tilemap renderer) were both explored by dedicated
  research agents this session. Its `MetalRenderer.mm`'s `loresTextures[8]`/
  etc. arrays (`[0]`=front, `[1]`=back, `[2..7]`=scratch/asset) are an
  **exact numeric match** to "front buffer, back buffer, and 6 asset
  buffers" — almost certainly what the original spec was recalling — and
  its compute-shader blitter pipelines are the direct model for `blitter.rs`.
- **`~/Framework`** — confirmed (via `git remote -v`) to be the same
  checkout as `SuperTerminalMetal`, just under a different local path.

## 2. What was taken from which reference, and why

| Piece | Source | Why |
|---|---|---|
| SFX synth (oscillators, ADSR, noise, distortion, echo, 11+ presets) | MacModula2 `Audio.mod` | Compact, proven, directly portable. SuperTerminalMetal's `SynthEngine` declares far more (FM/additive/granular/physical modeling, full effects chain, LFOs) but those are declared-only stubs (`SynthEngine.mm:575-579`) — not worth chasing for v1. |
| ABC parser | MacModula2 `Abc.mod` | The more complete of the two: has tuplets and `%%MIDI` directives, which SuperTerminalMetal's `ABCParser` explicitly lacks. |
| Live SFX playback | MacModula2 `Sfx.mod` (AVAudioEngine) | Already non-blocking (`scheduleBuffer:` is fire-and-forget). |
| Tune playback | Neither exactly | `Sound.mod`'s `PlayMidi` blocks the caller — would freeze a real game loop. `playback::play_tune_non_blocking` spawns a background thread instead, matching the *spirit* of SuperTerminalMetal's own `MidiEngine` ("detached playback thread per sequence"). |
| Stateful multi-voice (`voice.rs`) | SuperTerminalMetal's `VoiceController` (concept only) | A scoped-down direct API (waveform/freq/ADSR/gate per voice); the `VoiceScript` bytecode language itself is deferred. Needed a genuinely new ADSR *state machine* (attack→decay→sustain-held→release), since `synth.rs`'s envelope assumes a fixed total note duration known up front — neither reference has a real-time holdable voice. |
| Shader background (layer 0) | MacModula2 `ShaderPane.mod` | SuperTerminalMetal has **no** parametrized full-screen shader layer at all (confirmed by an Explore agent) — this piece has exactly one real reference. |
| Indexed framebuffer + per-line palette (layer 1) | Both agree | Identical math confirmed in both: index 0 transparent, 1-15 per-scanline (16 colours/line), 16-255 global (240 shared). |
| Front/back/asset buffers + GPU blitter | **SuperTerminalMetal, primary** | MacModula2 has none. SuperTerminalMetal's 8-slot texture arrays + Amiga-style minterm compute blitter are the direct model. |
| Overscan (world bigger than viewport, panned) | **Neither, built new** | SuperTerminalMetal uses a `Camera`/tile-culling model (re-render visible tiles each frame), not a pre-rendered buffer sampled with an offset. `indexed_pane.rs` builds a true overscan buffer instead — closer to the original ask (smooth compositor-side panning). |
| Sprites (layer 2) | MacModula2's API shape + SuperTerminalMetal's `SpriteIndexed` GPU layout | Cleanest small API (`define_sprite`/`add_frame`/`place`/`set_scale`/`set_rotation`/`set_alpha`/`animate`/`hit`) + the proven per-sprite-palette GPU data layout. |
| Text overlay (layer 3) | New | Both references draw text differently (into the pane itself, or a static background shader); a genuinely separate always-composited-last layer is new. Uses a seven-segment digit renderer (the standard, well-established segment-bitmask table) rather than a hand-drawn bitmap alphabet — deliberately lower-risk than freehand dot-matrix letterforms with no way to visually check them during development (see `text_overlay.rs`'s doc comment). |
| Input | MacModula2's `KeyHeld` polling model | Simple, proven. Gamepad support (`input::Gamepad`) is wholly new — neither reference has any (confirmed: zero `GameController` references in SuperTerminalMetal's `Input/InputManager.h`). |

## 3. Architecture

```
MacGamePane/
  objc/         macgamepane-objc:    raw Cocoa/AppKit/AVFoundation/GameController
                                     dispatch, ported from MACVM's gui/src/objc.rs
  audio/        macgamepane-audio:   synth, abc, wav, smf, voice, playback
  graphics/     macgamepane-graphics: window, shader_pane, indexed_pane, blitter,
                                     sprites, text_overlay, input (uses the `metal` crate)
  examples/starfield_demo/           the end-to-end proof
```

**Why the `metal` crate, not raw FFI, for Metal specifically**: every other
Cocoa/AppKit/AVFoundation call in this project goes through hand-rolled raw
`objc_msgSend` dispatch (`objc/`), matching this whole project family's
established "zero wrapper crates" stance. Metal was the one deliberate
exception (chosen via an explicit user decision after weighing both): its
pipeline/descriptor object graph is meaningfully more complex to hand-roll
correctly than anything this family had attempted in Rust before — proven
achievable in Modula-2 (`IndexedPane.mod`), but new, higher-risk ground in
Rust. The `metal` crate is a thin wrapper (still just FFI underneath, not a
heavy dependency tree) that measurably de-risked the trickiest new surface
in this whole project.

**Rendering pipeline per frame** (`starfield_demo`'s own loop is the
reference): `ShaderPane::render` (layer 0, `MTLLoadAction::Clear`) →
`IndexedPane::render` (layer 1, `Load`) → `Sprites::render` (layer 2,
`Load`) → `TextOverlay::render` (layer 3, `Load`) → `present_drawable` +
`commit`. Each layer's `render` takes the same command buffer and target
texture, composited in that fixed order.

**A real, discovered concurrency hazard** (not a design choice, a fact
found the hard way): starting two `AVAudioEngine` instances concurrently
from different threads aborts the process — Rust's default parallel test
runner triggered this immediately until `audio/src/playback.rs`'s tests
were serialized behind a `Mutex`. Doesn't affect real use (one `Sfx` per
game session), but is a real constraint worth knowing.

## 4. Verification

98 tests total (44 `macgamepane-audio` synth/abc/wav/smf/voice tests + 3
`playback` tests touching real `AVAudioEngine`/temp-file `AVMIDIPlayer`
calls, 29 `macgamepane-graphics` tests — several of which compile real MSL
shaders and run real Metal render/compute passes against an actual
`MTLDevice`, not mocks). `cargo clippy` is clean across the workspace
except one pre-existing-style `too_many_arguments` warning on
`send_window_init` (mirrors the identical, accepted warning in MACVM's own
`gui/src/objc.rs`).

`examples/starfield_demo` was run directly (not just built) and confirmed
to start, hold a live Metal window + audio engine, and run stably for
~12 seconds with zero error output before being stopped — the strongest
check possible without eyes/ears on the actual window, since (like MACVM's
own native GUI) a bare `cargo run` binary has no `.app` bundle registration,
so computer-use tools can't attach to it (confirmed: absent from the
computer-use tool's own installed-app list). **Visual/audio confirmation
(does the starfield twinkle, does the scroll look smooth, does the zap/tune
actually sound right) needs the user to run it themselves.**

## 5. Depending on this from another project

No registry publish (`publish = false` throughout) — depend via a relative
`path` dependency, same convention as MACVM's own internal crates
(`ffi_gen`/`image_store`). Depend on just `macgamepane-audio` or just
`macgamepane-graphics` (each pulls in `macgamepane-objc` itself) if you only
need one half.

## 6. Deferred (explicit, not silently dropped)

- SID chip emulation (`libsidplayfp`-based, per SuperTerminalMetal's
  `SIDPlayer`/`SIDBank`) — a real external *C* dependency, breaking the
  zero-C-dependency norm everything else here follows. Possible future
  optional feature, not v1.
- The `VoiceScript` bytecode sequencer language — `voice.rs` ships the
  direct API only.
- A fourth, separate tilemap-grid layer distinct from the indexed pane.
- Advanced synthesis (FM/additive/granular/physical modeling) and a full
  reverb/chorus effects chain — declared in SuperTerminalMetal but stubbed
  even there.
- Gamepad rumble/haptics, multi-controller player-index management.
- MACVM (or any other project) actually depending on this — this repo is
  the standalone deliverable; wiring a consumer up to it is a follow-up.

## 7. Cross-references

- MACVM's own `gui/src/objc.rs` — the raw-dispatch pattern `objc/` ports.
- MACVM's `docs/CANVAS.md`/`docs/FFI.md`/`docs/ASM.md` — the same
  "non-disruptive side-track, grounded in real source" pattern this whole
  design follows.
