//! The game window: `NSWindow` + `NSApplication` + `CAMetalLayer` (raw
//! dispatch via `macgamepane_objc`) driving an `MTLDevice`/`MTLCommandQueue`
//! (the `metal` crate — see `../../docs/DESIGN.md` for why this crate was
//! chosen over hand-rolled Metal FFI). Conceptually mirrors `IndexedPane.mod`'s
//! `Create`/`Run` (MacModula2), but rolls its own event-pump loop instead of
//! `[NSApp run]` so `tick()` can be a plain Rust closure — no Objective-C
//! IMP trampoline/static needed for the per-frame callback itself, only for
//! the key-capable view's `keyDown:`/`keyUp:` (see `input.rs`).
//!
//! Every Cocoa call's ABI shape here was verified against the `cocoa_data`
//! sibling database (`mcp__cocoa-data__get_method_abi`), not assumed.

use core_graphics_types::geometry::CGSize;
use macgamepane_objc as objc;
use metal::foreign_types::ForeignType;
use std::time::{Duration, Instant};

const NS_BACKING_STORE_BUFFERED: u64 = 2;
const NS_WINDOW_STYLE_MASK_TITLED: u64 = 1 << 0;
const NS_WINDOW_STYLE_MASK_CLOSABLE: u64 = 1 << 1;
const NS_WINDOW_STYLE_MASK_MINIATURIZABLE: u64 = 1 << 2;
const NS_WINDOW_STYLE_MASK_RESIZABLE: u64 = 1 << 3;
const NS_APPLICATION_ACTIVATION_POLICY_REGULAR: i64 = 0;
/// `NSEventMaskAny` — every event type, so the pump loop below dispatches
/// everything (key/mouse/window) rather than filtering.
const NS_EVENT_MASK_ANY: u64 = u64::MAX;

pub struct GameWindow {
    pub device: metal::Device,
    pub command_queue: metal::CommandQueue,
    pub layer: metal::MetalLayer,
    pub view: objc::Id,
    window: objc::Id,
    app: objc::Id,
}

impl GameWindow {
    /// Opens a titled, resizable window of `width`x`height` points and wires
    /// a `CAMetalLayer` to its content view. `None` if this Mac has no Metal
    /// device (shouldn't happen on any arm64 Mac, but `Device::system_default`
    /// is itself fallible, so this stays a real `Option` rather than an
    /// unwrap).
    pub fn create(title: &str, width: f64, height: f64) -> Option<Self> {
        objc::bootstrap();

        let app = objc::send0(
            objc::get_class("NSApplication"),
            objc::sel("sharedApplication"),
        );
        objc::send1_i64(
            app,
            objc::sel("setActivationPolicy:"),
            NS_APPLICATION_ACTIVATION_POLICY_REGULAR,
        );

        let device = metal::Device::system_default()?;
        let command_queue = device.new_command_queue();

        let style_mask = NS_WINDOW_STYLE_MASK_TITLED
            | NS_WINDOW_STYLE_MASK_CLOSABLE
            | NS_WINDOW_STYLE_MASK_MINIATURIZABLE
            | NS_WINDOW_STYLE_MASK_RESIZABLE;
        let window_alloc = objc::send0(objc::get_class("NSWindow"), objc::sel("alloc"));
        let window = objc::send_window_init(
            window_alloc,
            objc::sel("initWithContentRect:styleMask:backing:defer:"),
            100.0,
            100.0,
            width,
            height,
            style_mask,
            NS_BACKING_STORE_BUFFERED,
            false,
        );
        objc::send1_id(window, objc::sel("setTitle:"), objc::nsstring(title));

        // A plain NSView's `acceptsFirstResponder` is NO by default, so
        // keyDown:/keyUp: would never fire — swap in `input.rs`'s
        // key-capable subclass as the content view instead of accepting
        // the window's own default one. Registers the class first (must
        // happen before `alloc_init` can look it up by name).
        crate::input::key_capable_view_class();
        let view = objc::alloc_init("MacGamePaneKeyView");
        objc::send1_id(window, objc::sel("setContentView:"), view);
        objc::send1_bool(view, objc::sel("setWantsLayer:"), true);

        let layer = metal::MetalLayer::new();
        layer.set_device(&device);
        layer.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        layer.set_drawable_size(CGSize::new(width, height));
        let layer_ptr = layer.as_ptr() as objc::Id;
        objc::send1_id(view, objc::sel("setLayer:"), layer_ptr);

        objc::send1_id(window, objc::sel("makeKeyAndOrderFront:"), objc::NIL);
        objc::send1_id(window, objc::sel("makeFirstResponder:"), view);
        objc::send1_bool(app, objc::sel("activateIgnoringOtherApps:"), true);

        Some(Self {
            device,
            command_queue,
            layer,
            view,
            window,
            app,
        })
    }

    /// The next presentable texture, or `None` if the compositor has none
    /// ready yet (skip the frame — this happens occasionally, not an error).
    pub fn next_drawable(&self) -> Option<&metal::MetalDrawableRef> {
        self.layer.next_drawable()
    }

    pub fn set_title(&self, title: &str) {
        objc::send1_id(self.window, objc::sel("setTitle:"), objc::nsstring(title));
    }

    /// A manual event-pump loop at a fixed ~60 Hz cadence: drain every
    /// pending `NSEvent` (so keyDown/keyUp/mouse/window events all reach
    /// their normal Cocoa targets — the key-capable view from `input.rs`
    /// included), then call `tick`, then sleep out the frame's remainder.
    /// Returns when the window is closed (`windowShouldClose:` isn't wired
    /// up separately — `isVisible` on the window going false is what ends
    /// the loop, so closing the window via its red button is what quits).
    pub fn run(&self, mut tick: impl FnMut(&GameWindow)) {
        let distant_past = objc::send0(objc::get_class("NSDate"), objc::sel("distantPast"));
        let default_run_loop_mode = objc::nsstring("kCFRunLoopDefaultMode");
        let frame_budget = Duration::from_secs_f64(1.0 / 60.0);

        loop {
            if !objc::send0_bool(self.window, objc::sel("isVisible")) {
                break;
            }
            let frame_start = Instant::now();

            loop {
                let event = objc::send_next_event(
                    self.app,
                    objc::sel("nextEventMatchingMask:untilDate:inMode:dequeue:"),
                    NS_EVENT_MASK_ANY,
                    distant_past,
                    default_run_loop_mode,
                    true,
                );
                if event.is_null() {
                    break;
                }
                objc::send1_id(self.app, objc::sel("sendEvent:"), event);
            }

            tick(self);

            let elapsed = frame_start.elapsed();
            if elapsed < frame_budget {
                std::thread::sleep(frame_budget - elapsed);
            }
        }
    }
}
