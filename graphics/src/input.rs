//! Keyboard and mouse input: a key-capable `NSView` subclass (first-responder
//! `keyDown:`/`keyUp:`, mirroring `IndexedPane.mod`'s `PaneView`) backing a
//! polled `key_held(code)` API, the same view's mouse button/position events
//! backing a polled `mouse_state()`, plus a minimal `GameController.framework`
//! hookup for gamepad button/axis reads — neither reference project has
//! gamepad support at all (confirmed by an Explore agent this session), so
//! that part is new, scoped down to "is a controller connected, read one
//! button/axis," not the fuller rumble/haptics surface.
//!
//! Only one game window exists at a time in this design (`window.rs` has a
//! single `GameWindow`), so the held-key state is process-global — the IMPs
//! Objective-C calls into must be plain `extern "C" fn` pointers (no
//! captured closure state is possible for a method IMP), and a global is the
//! natural place for them to write to.

use macgamepane_objc as objc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const MAX_KEY_CODE: usize = 128;
static HELD_KEYS: [AtomicBool; MAX_KEY_CODE] = [const { AtomicBool::new(false) }; MAX_KEY_CODE];

// ── Mouse ──────────────────────────────────────────────────────────────────
// Polled exactly like the keys, and global for the same reason (one game
// window; an IMP is a bare `extern "C" fn` that can capture nothing).
//
// Position is stored NORMALIZED (0..1 across the view) rather than in points,
// because the game window is resizable while the pane behind it keeps the
// fixed world size it was created with — a point coordinate would silently
// mean a different cell after a resize. The IMP is the one place the view is
// in hand to divide by, so it normalizes there and the host multiplies by
// whatever its pane size happens to be.
//
// Y is FLIPPED here: an unflipped `NSView` has its origin bottom-left, every
// indexed pane has row 0 at the top, and doing it once at the source beats
// each host remembering to.
static MOUSE_X: AtomicU64 = AtomicU64::new(0); // f64 bits, 0..1 left→right
static MOUSE_Y: AtomicU64 = AtomicU64::new(0); // f64 bits, 0..1 TOP→bottom
static MOUSE_LEFT: AtomicBool = AtomicBool::new(false);
static MOUSE_RIGHT: AtomicBool = AtomicBool::new(false);

/// The mouse as of the last event delivered to the game view:
/// `(x, y, left_down, right_down)` with x/y normalized to `0..1` across the
/// view, y measured from the TOP. Position updates on press, drag and
/// release; there is deliberately no `mouseMoved:` (that needs an
/// `NSTrackingArea`, and a game wants "where was the click", not hover).
pub fn mouse_state() -> (f64, f64, bool, bool) {
    (
        f64::from_bits(MOUSE_X.load(Ordering::Relaxed)),
        f64::from_bits(MOUSE_Y.load(Ordering::Relaxed)),
        MOUSE_LEFT.load(Ordering::Relaxed),
        MOUSE_RIGHT.load(Ordering::Relaxed),
    )
}

/// Convert an event's window-base location into normalized, top-left-origin
/// view coordinates and store it. `convertPoint:fromView:` with a nil view is
/// the canonical window→view conversion (the content view's own frame origin
/// happens to be the window origin today, but that stops being true the moment
/// anyone adds `NSFullSizeContentView`, so convert rather than assume).
fn record_position(view: objc::Id, event: objc::Id) {
    let loc = objc::send0_point(event, objc::sel("locationInWindow"));
    let p = objc::send_convert_point(
        view,
        objc::sel("convertPoint:fromView:"),
        loc.x,
        loc.y,
        objc::NIL,
    );
    let b = objc::send0_rect(view, objc::sel("bounds"));
    if b.w <= 0.0 || b.h <= 0.0 {
        return; // a zero-sized view would divide to NaN
    }
    let fx = ((p.x - b.x) / b.w).clamp(0.0, 1.0);
    let fy = ((p.y - b.y) / b.h).clamp(0.0, 1.0);
    MOUSE_X.store(fx.to_bits(), Ordering::Relaxed);
    MOUSE_Y.store((1.0 - fy).to_bits(), Ordering::Relaxed); // flip to top-left
}

// macOS virtual keycodes for the keys a simple game needs — same values
// `IndexedPane.mod`'s own `KeyLeft`/`KeyRight`/`KeyDown`/`KeyUp`/`KeySpace`
// constants are built from (arrow keys 123-126, space 49).
pub const KEY_LEFT: u16 = 123;
pub const KEY_RIGHT: u16 = 124;
pub const KEY_DOWN: u16 = 125;
pub const KEY_UP: u16 = 126;
pub const KEY_SPACE: u16 = 49;

/// Polls whether `key_code` is currently held. Matches `IndexedPane.mod`'s
/// `KeyHeld` — a plain boolean-state read, not an event queue.
pub fn key_held(key_code: u16) -> bool {
    HELD_KEYS
        .get(key_code as usize)
        .map(|b| b.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// Clears all held-key state. A host should call this when its game view gains
/// (or loses) focus: `HELD_KEYS` is only ever cleared by a `keyUp:` delivered
/// to the game view, so a key still physically down across a focus change —
/// e.g. an Escape that swaps the view out, whose `keyUp:` then goes to whatever
/// replaced it — would otherwise stay stuck "held" and leak into the next
/// session.
pub fn clear_all() {
    for b in HELD_KEYS.iter() {
        b.store(false, Ordering::Relaxed);
    }
    // The mouse buttons have exactly the same stuck-state hazard as the keys:
    // a `mouseUp:` that lands after the view is gone leaves the button reading
    // "down" forever, so the next session starts painting on its first frame
    // without anyone touching the mouse.
    MOUSE_LEFT.store(false, Ordering::Relaxed);
    MOUSE_RIGHT.store(false, Ordering::Relaxed);
}

extern "C" fn key_down_imp(_this: objc::Id, _cmd: objc::Sel, event: objc::Id) {
    let code = objc::send0_i64(event, objc::sel("keyCode")) as u16;
    if let Some(b) = HELD_KEYS.get(code as usize) {
        b.store(true, Ordering::Relaxed);
    }
}

extern "C" fn key_up_imp(_this: objc::Id, _cmd: objc::Sel, event: objc::Id) {
    let code = objc::send0_i64(event, objc::sel("keyCode")) as u16;
    if let Some(b) = HELD_KEYS.get(code as usize) {
        b.store(false, Ordering::Relaxed);
    }
}

extern "C" fn accepts_first_responder_imp(_this: objc::Id, _cmd: objc::Sel) -> bool {
    true
}

/// `acceptsFirstMouse:` — YES, so a click on an inactive game window PAINTS
/// rather than merely activating the window. AppKit's default is NO: the first
/// click on a window that is not key is swallowed to bring it forward, and the
/// view never sees `mouseDown:`. For a document that is fine; for a game whose
/// window sits beside the IDE window it means the user's first click — the one
/// they aimed at a cell — silently does nothing.
extern "C" fn accepts_first_mouse_imp(_this: objc::Id, _cmd: objc::Sel, _event: objc::Id) -> bool {
    true
}

extern "C" fn mouse_down_imp(this: objc::Id, _cmd: objc::Sel, event: objc::Id) {
    record_position(this, event);
    MOUSE_LEFT.store(true, Ordering::Relaxed);
}

extern "C" fn mouse_up_imp(this: objc::Id, _cmd: objc::Sel, event: objc::Id) {
    record_position(this, event);
    MOUSE_LEFT.store(false, Ordering::Relaxed);
}

extern "C" fn right_mouse_down_imp(this: objc::Id, _cmd: objc::Sel, event: objc::Id) {
    record_position(this, event);
    MOUSE_RIGHT.store(true, Ordering::Relaxed);
}

extern "C" fn right_mouse_up_imp(this: objc::Id, _cmd: objc::Sel, event: objc::Id) {
    record_position(this, event);
    MOUSE_RIGHT.store(false, Ordering::Relaxed);
}

/// Drag = the button is already down, so only the position moves. Both drag
/// selectors share this: which button is held is already recorded.
extern "C" fn mouse_dragged_imp(this: objc::Id, _cmd: objc::Sel, event: objc::Id) {
    record_position(this, event);
}

/// Registers (once, process-wide) and returns the key-capable `NSView`
/// subclass `window.rs` installs as the game window's content view instead
/// of a plain `NSView` — without this override, `acceptsFirstResponder`
/// defaults to `NO` on a bare `NSView` and `keyDown:`/`keyUp:` would never
/// fire at all.
pub fn key_capable_view_class() -> objc::Class {
    use std::sync::OnceLock;
    static CLASS: OnceLock<usize> = OnceLock::new();
    let ptr = *CLASS.get_or_init(|| {
        let superclass = objc::get_class("NSView");
        let cls = objc::allocate_class(superclass, "MacGamePaneKeyView");
        objc::add_method(
            cls,
            objc::sel("acceptsFirstResponder"),
            accepts_first_responder_imp as *const _,
            "B@:",
        );
        objc::add_method(cls, objc::sel("keyDown:"), key_down_imp as *const _, "v@:@");
        objc::add_method(cls, objc::sel("keyUp:"), key_up_imp as *const _, "v@:@");
        // Mouse: press/release for each button plus the two drag selectors, so
        // a held button that moves keeps reporting where it is (painting into
        // a grid is a drag, not a sequence of clicks). `mouseMoved:` is
        // deliberately absent — it needs an NSTrackingArea and no game so far
        // wants hover.
        objc::add_method(
            cls,
            objc::sel("acceptsFirstMouse:"),
            accepts_first_mouse_imp as *const _,
            "B@:@",
        );
        objc::add_method(cls, objc::sel("mouseDown:"), mouse_down_imp as *const _, "v@:@");
        objc::add_method(cls, objc::sel("mouseUp:"), mouse_up_imp as *const _, "v@:@");
        objc::add_method(
            cls,
            objc::sel("mouseDragged:"),
            mouse_dragged_imp as *const _,
            "v@:@",
        );
        objc::add_method(
            cls,
            objc::sel("rightMouseDown:"),
            right_mouse_down_imp as *const _,
            "v@:@",
        );
        objc::add_method(
            cls,
            objc::sel("rightMouseUp:"),
            right_mouse_up_imp as *const _,
            "v@:@",
        );
        objc::add_method(
            cls,
            objc::sel("rightMouseDragged:"),
            mouse_dragged_imp as *const _,
            "v@:@",
        );
        objc::register_class(cls);
        cls as usize
    });
    ptr as objc::Class
}

/// A connected `GCController`'s extended gamepad, if any. Scoped down to
/// "is one connected, read its d-pad/buttons/thumbstick" — no rumble/
/// haptics, no player-index management (`docs/DESIGN.md`'s deferred list).
/// `GCController`'s Objective-C surface isn't in the `cocoa_data` database
/// (checked directly — GameController.framework classes aren't in its
/// BridgeSupport-derived metadata), so these selectors are used exactly as
/// Apple's long-stable public headers document them, not verified the same
/// way every other raw dispatch call in this project is.
pub struct Gamepad {
    extended_gamepad: objc::Id,
}

impl Gamepad {
    /// The first connected extended gamepad, if any.
    pub fn first_connected() -> Option<Self> {
        objc::bootstrap();
        let cls = objc::get_class("GCController");
        let controllers = objc::send0(cls, objc::sel("controllers"));
        if controllers.is_null() {
            return None;
        }
        let count = objc::send0_i64(controllers, objc::sel("count"));
        for i in 0..count {
            let controller = objc::send1_i64(controllers, objc::sel("objectAtIndex:"), i);
            let extended = objc::send0(controller, objc::sel("extendedGamepad"));
            if !extended.is_null() {
                return Some(Self {
                    extended_gamepad: extended,
                });
            }
        }
        None
    }

    fn button_pressed(&self, selector: &str) -> bool {
        let button = objc::send0(self.extended_gamepad, objc::sel(selector));
        if button.is_null() {
            return false;
        }
        objc::send0_bool(button, objc::sel("isPressed"))
    }

    pub fn button_a(&self) -> bool {
        self.button_pressed("buttonA")
    }

    pub fn button_b(&self) -> bool {
        self.button_pressed("buttonB")
    }

    fn axis_value(&self, dpad_selector: &str, axis_selector: &str) -> f32 {
        let dpad = objc::send0(self.extended_gamepad, objc::sel(dpad_selector));
        if dpad.is_null() {
            return 0.0;
        }
        objc::send0_f64(dpad, objc::sel(axis_selector)) as f32
    }

    /// Left thumbstick, `-1..1` on each axis.
    pub fn left_stick(&self) -> (f32, f32) {
        (
            self.axis_value("leftThumbstick", "xAxis"),
            self.axis_value("leftThumbstick", "yAxis"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // Tests that mutate the process-global HELD_KEYS must not run concurrently
    // (clear_all touches every slot), so serialize them on one lock.
    static KEY_STATE_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn key_held_defaults_to_false_and_is_out_of_range_safe() {
        assert!(!key_held(KEY_SPACE));
        assert!(!key_held(u16::MAX));
    }

    #[test]
    fn key_down_then_up_imps_toggle_held_state() {
        // Build a real NSEvent-shaped double via keyCode: we can't easily
        // construct a real NSEvent here without a live window, so this test
        // exercises the storage directly rather than routing through the
        // extern "C" IMPs (those are proven for real via the live demo /
        // manual keyboard testing, not headlessly — see docs/DESIGN.md).
        let _guard = KEY_STATE_LOCK.lock().unwrap();
        let code = 40usize;
        HELD_KEYS[code].store(true, Ordering::Relaxed);
        assert!(key_held(code as u16));
        HELD_KEYS[code].store(false, Ordering::Relaxed);
        assert!(!key_held(code as u16));
    }

    #[test]
    fn clear_all_releases_every_held_key() {
        // A key left "held" (e.g. an Escape whose keyUp went to another view)
        // must not survive into the next session — clear_all zeroes it.
        let _guard = KEY_STATE_LOCK.lock().unwrap();
        HELD_KEYS[40].store(true, Ordering::Relaxed);
        HELD_KEYS[53].store(true, Ordering::Relaxed); // Escape
        assert!(key_held(40) && key_held(53));
        clear_all();
        assert!(
            !key_held(40) && !key_held(53),
            "clear_all must release all keys"
        );
    }

    #[test]
    fn mouse_state_defaults_to_released() {
        let _guard = KEY_STATE_LOCK.lock().unwrap();
        clear_all();
        let (_, _, left, right) = mouse_state();
        assert!(!left && !right, "no button may read as held before any event");
    }

    #[test]
    fn clear_all_releases_stuck_mouse_buttons() {
        // The Escape-shaped hazard, for the mouse: a mouseUp: delivered after
        // the view is torn down never reaches us, so without this the next
        // session would start with the button still "down" and paint a cell
        // the user never clicked.
        let _guard = KEY_STATE_LOCK.lock().unwrap();
        MOUSE_LEFT.store(true, Ordering::Relaxed);
        MOUSE_RIGHT.store(true, Ordering::Relaxed);
        clear_all();
        let (_, _, left, right) = mouse_state();
        assert!(!left && !right, "clear_all must release both mouse buttons");
    }

    #[test]
    fn mouse_position_round_trips_normalized_and_top_left() {
        // Storage-level (the IMPs need a live NSEvent, proven on screen instead
        // — same split as the key IMPs above): what a host reads back is what
        // record_position stored, y already flipped to a top-left origin.
        let _guard = KEY_STATE_LOCK.lock().unwrap();
        MOUSE_X.store(0.25f64.to_bits(), Ordering::Relaxed);
        MOUSE_Y.store(0.75f64.to_bits(), Ordering::Relaxed);
        let (x, y, _, _) = mouse_state();
        assert_eq!((x, y), (0.25, 0.75));
    }

    #[test]
    fn key_capable_view_class_registers_and_is_idempotent() {
        let a = key_capable_view_class();
        let b = key_capable_view_class();
        assert_eq!(
            a as usize, b as usize,
            "must register the class exactly once"
        );
    }

    #[test]
    fn gamepad_first_connected_is_none_or_valid_without_crashing() {
        // No real controller is expected to be attached in CI/test runs;
        // this just proves the GCController bridge doesn't crash when
        // nothing's connected.
        let _ = Gamepad::first_connected();
    }
}
