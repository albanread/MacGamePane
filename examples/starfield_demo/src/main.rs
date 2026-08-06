//! End-to-end proof that every MacGamePane layer works together — the same
//! role `asm_preview`/`ffi_gen`/MACVM's Canvas "Run Demo" played for their
//! own features: a real, runnable program, not just a passing test suite.
//!
//! What it shows: a Metal shader-generated starfield background (layer 0),
//! a scrolling indexed-colour tilemap-ish pattern in a world buffer bigger
//! than the viewport (layer 1, proving overscan), a few animated sprites
//! incl. one you steer with the arrow keys (layer 2), a text HUD (layer 3),
//! a synthesized "zap" SFX on Space, and an ABC tune ("Twinkle Twinkle")
//! playing once at startup, non-blocking.

use macgamepane_audio::{abc, playback, synth};
use macgamepane_graphics::{
    indexed_pane::IndexedPane, input, shader_pane::ShaderPane, sprites::Sprites,
    text_overlay::TextOverlay, window::GameWindow,
};

const VIEWPORT_W: u32 = 480;
const VIEWPORT_H: u32 = 320;
const WORLD_W: u32 = 960; // 2x viewport in each direction -> real overscan margin
const WORLD_H: u32 = 640;

const STARFIELD_SHADER: &str = r#"
fragment float4 fmain(VOut in [[stage_in]], constant Uniforms& u [[buffer(0)]]) {
    float2 uv = in.uv * float2(u.aspect, 1.0);
    float3 col = float3(0.02, 0.02, 0.06);
    for (int i = 0; i < 3; i++) {
        float layer = float(i);
        float scale = 18.0 + layer * 14.0;
        float2 grid = uv * scale + layer * 11.0;
        float2 cellId = floor(grid);
        float2 cellUv = fract(grid) - 0.5;
        float h = fract(sin(dot(cellId, float2(12.9898, 78.233)) + layer * 3.7) * 43758.5453);
        float star = smoothstep(0.06, 0.0, length(cellUv)) * step(0.97, h);
        float twinkle = 0.5 + 0.5 * sin(u.time * (2.0 + h * 4.0) + h * 12.0);
        col += float3(star * twinkle);
    }
    return float4(col, 1.0);
}
"#;

fn build_world_pattern(pane: &mut IndexedPane) {
    // `load_default_palette`'s global range (16..255) is one smooth 240-step
    // hue wheel — indices 17..22 (what the brick loop below used to use)
    // span only 6 of those 240 steps, i.e. about 9 degrees of hue: visually
    // indistinguishable from each other AND from the old index-16
    // background. Explicit, widely-spaced colours instead, so the pattern
    // is actually legible rather than "everything's red."
    const BRICK_COLORS: [(u8, u8, u8); 6] = [
        (180, 60, 60),
        (200, 130, 40),
        (170, 170, 60),
        (60, 160, 90),
        (60, 120, 190),
        (140, 70, 170),
    ];
    for (i, &(r, g, b)) in BRICK_COLORS.iter().enumerate() {
        pane.set_rgb(17 + i as u8, r, g, b);
    }

    // Sparse, scattered platforms — NOT a wall-to-wall tiled brick pattern
    // (the previous version covered the whole world buffer, 40px apart with
    // only 4px gaps, so the starfield behind it only ever showed through
    // thin mortar seams). Everything starts transparent (`cls(0)`) and
    // stays that way except these dozen rectangles, so most of the frame
    // is genuinely open — the starfield (layer 0) shows through generously,
    // not just in slivers, which is the whole point of a layered composite.
    pane.set_active(macgamepane_graphics::indexed_pane::FRONT);
    pane.cls(0);
    const PLATFORMS: [(i64, i64, i64, i64); 12] = [
        (80, 100, 120, 20),
        (300, 180, 150, 20),
        (600, 120, 100, 20),
        (820, 220, 110, 20),
        (150, 300, 100, 24),
        (400, 340, 140, 24),
        (700, 380, 120, 24),
        (50, 450, 130, 20),
        (350, 480, 100, 20),
        (600, 500, 150, 24),
        (850, 460, 90, 20),
        (200, 550, 120, 20),
    ];
    for (i, &(x, y, w, h)) in PLATFORMS.iter().enumerate() {
        pane.fill_rect(x, y, w, h, 17 + (i as u8 % 6));
    }
    // Per-line palette demo: a vertical gradient using indices 1..15 across
    // the visible viewport rows, independent of the global brick colours.
    for line in 0..VIEWPORT_H {
        let t = line as f64 / VIEWPORT_H as f64;
        pane.set_line_rgb(
            line,
            1,
            (t * 40.0) as u8,
            (t * 10.0) as u8,
            (60.0 + t * 80.0) as u8,
        );
    }
}

fn main() {
    let Some(window) = GameWindow::create(
        "MacGamePane — starfield_demo",
        VIEWPORT_W as f64,
        VIEWPORT_H as f64,
    ) else {
        eprintln!("no Metal device on this machine — cannot run the demo");
        return;
    };

    let mut shader_pane =
        ShaderPane::new(&window.device, STARFIELD_SHADER).expect("starfield shader should compile");
    shader_pane.set_aspect(VIEWPORT_W as f32 / VIEWPORT_H as f32);

    let mut pane = IndexedPane::new(&window.device, WORLD_W, WORLD_H, VIEWPORT_W, VIEWPORT_H)
        .expect("indexed pane should initialize");
    build_world_pattern(&mut pane);

    // An 8x8 coin disc (the original 4x4 was too small to read as anything
    // but a sparkle-shaped blob at typical scales) — a round outline (index
    // 1) around a shine highlight (index 2) that shifts diagonally between
    // the two frames, animating like a glinting coin rather than just a
    // flat colour swap.
    let mut sprites = Sprites::new(&window.device).expect("sprites pipeline should initialize");
    let coin_def = sprites
        .define_sprite("..1111../.111111./11122111/11122111/11122111/11122111/.111111./..1111..")
        .expect("valid 8x8 sprite");
    sprites.add_frame(
        coin_def,
        "..1111../.111111./12211111/12211111/11112211/11112211/.111111./..1111..",
    );
    sprites.sprite_rgb(coin_def, 1, 255, 215, 0);
    sprites.sprite_rgb(coin_def, 2, 255, 255, 180);
    sprites.sprite_rgb(coin_def, 3, 255, 235, 100);

    // World Y must land inside the viewport's Y-range, which never moves
    // (only scroll_x drifts below) — [scroll_y, scroll_y + VIEWPORT_H) =
    // [160, 480). Y=80 (the original value) was permanently off-screen,
    // which is why only the player coin, placed at the world center, was
    // ever visible. X is spread across the whole world width so some
    // coins start in view and others are revealed as the camera scrolls.
    let decorative_coins: Vec<usize> = [50.0, 250.0, 480.0, 700.0, 900.0]
        .into_iter()
        .map(|x| {
            let inst = sprites.place(coin_def, x, 300.0);
            sprites.set_scale(inst, 3.0);
            sprites.animate(inst, 4.0);
            inst
        })
        .collect();

    let player = sprites.place(coin_def, WORLD_W as f64 / 2.0, WORLD_H as f64 / 2.0);
    sprites.set_scale(player, 4.0);
    sprites.animate(player, 6.0);

    let mut text = TextOverlay::new(&window.device, VIEWPORT_W, VIEWPORT_H)
        .expect("text overlay should initialize");

    let mut sfx = macgamepane_audio::playback::Sfx::new();
    sfx.start();
    sfx.define(0, &synth::zap(0.3, &mut synth::Lcg::new(42)));

    if let Some(tune) = abc::parse_tune("C C G G A A G2 F F E E D D C2") {
        let _ = playback::play_tune_non_blocking(&tune);
    }

    let mut last_space_held = false;
    let mut scroll_x: f64 = (WORLD_W - VIEWPORT_W) as f64 / 2.0;
    let scroll_y: f64 = (WORLD_H - VIEWPORT_H) as f64 / 2.0;

    window.run(|win| {
        let dt = 1.0 / 60.0;

        let mut dx = 0.0;
        let mut dy = 0.0;
        if input::key_held(input::KEY_LEFT) {
            dx -= 2.0;
        }
        if input::key_held(input::KEY_RIGHT) {
            dx += 2.0;
        }
        if input::key_held(input::KEY_UP) {
            dy -= 2.0;
        }
        if input::key_held(input::KEY_DOWN) {
            dy += 2.0;
        }
        sprites.move_to(
            player,
            sprites.sprite_x(player) + dx,
            sprites.sprite_y(player) + dy,
        );

        // Slow automatic scroll, matching the coin drift, plus whatever the
        // player's own movement nudges — proves the overscan margin by
        // panning smoothly instead of ever needing to redraw the world.
        scroll_x = (scroll_x + 0.3).min((WORLD_W - VIEWPORT_W) as f64).max(0.0);
        pane.set_scroll(scroll_x as i64, scroll_y as i64);

        let space_held = input::key_held(input::KEY_SPACE);
        if space_held && !last_space_held {
            sfx.play(0);
        }
        last_space_held = space_held;

        sprites.tick(dt);

        pane.upload();
        text.clear();
        text.draw_text(4, 4, "0-9 :- DEMO", 220, 220, 255, 1);
        text.upload();

        let Some(drawable) = win.next_drawable() else {
            return;
        };
        let texture = drawable.texture();
        let command_buffer = win.command_queue.new_command_buffer();

        shader_pane.render(command_buffer, texture);
        pane.render(command_buffer, texture, metal::MTLLoadAction::Load);
        sprites.render(
            command_buffer,
            texture,
            scroll_x,
            scroll_y,
            VIEWPORT_W as f64,
            VIEWPORT_H as f64,
        );
        text.render(command_buffer, texture);

        command_buffer.present_drawable(drawable);
        command_buffer.commit();
    });

    let _ = decorative_coins;
}
