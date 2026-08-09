//! Minimal Cocoa/AppKit/AVFoundation/GameController bridge shared by the
//! `audio` and `graphics` crates.
//!
//! Deliberately dependency-free: `dlopen`/`dlsym` resolve the Objective-C
//! runtime and framework entry points at process startup, and every message
//! send is a raw `objc_msgSend` call transmuted to the ABI shape that
//! particular call site needs (self/`_cmd` plus whatever arguments, per
//! AAPCS64 — integer/pointer args in `x0..`, floating-point args in `d0..`,
//! counted independently).
//!
//! Ported from MACVM's `gui/src/objc.rs`, itself following the same
//! raw-dispatch approach MacModula2's own `objc.rs`/`ObjC.mod` uses (see
//! `IndexedPane.mod`/`ShaderPane.mod` for the Metal-bridging precedent this
//! whole repo is based on). This copy drops WebKit (no web view here) and
//! `performSelectorOnMainThread:` (no worker-thread/main-thread thread model
//! here — audio plays on its own thread via AVFoundation's own thread
//! safety, and the game loop runs entirely on the main thread), and adds a
//! few message-send shapes MACVM's GUI never needed: a zero-arg
//! double-returning send (gamepad axis/trigger values), and two-argument
//! shapes mixing an `Id`/`f64` with an `i64` (`AVAudioFormat`'s
//! `initStandardFormatWithSampleRate:channels:`, `AVAudioPCMBuffer`'s
//! `initWithPCMFormat:frameCapacity:`) plus a two-`f64` send
//! (`CAMetalLayer`'s `setDrawableSize:`, a `CGSize` passed as two doubles).

#![allow(dead_code)]

use std::ffi::{c_void, CStr, CString};
use std::sync::OnceLock;

pub type Id = *mut c_void;
pub type Sel = *mut c_void;
pub type Class = *mut c_void;

const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;
const RTLD_NOW: i32 = 0x2;

unsafe extern "C" {
    fn dlopen(path: *const i8, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
}

/// Map the frameworks this bridge needs into the process so their classes
/// and C entry points resolve via `dlsym(RTLD_DEFAULT, …)`. Idempotent.
/// `Metal.framework` itself isn't dlopen'd here — the `metal` crate links it
/// directly; this list only covers what the raw-dispatch side of the bridge
/// (windowing, input, audio playback) touches.
pub fn bootstrap() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        for path in [
            "/System/Library/Frameworks/Cocoa.framework/Cocoa",
            "/System/Library/Frameworks/AppKit.framework/AppKit",
            "/System/Library/Frameworks/Foundation.framework/Foundation",
            "/System/Library/Frameworks/AVFoundation.framework/AVFoundation",
            "/System/Library/Frameworks/GameController.framework/GameController",
            "/System/Library/Frameworks/QuartzCore.framework/QuartzCore",
            "/usr/lib/libobjc.A.dylib",
        ] {
            if let Ok(c) = CString::new(path) {
                unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            }
        }
    });
}

fn sym(name: &str) -> *mut c_void {
    bootstrap();
    let c = CString::new(name).expect("symbol name has no interior NUL");
    let p = unsafe { dlsym(RTLD_DEFAULT, c.as_ptr()) };
    if p.is_null() {
        panic!("objc bridge: symbol \"{name}\" not found — is the framework list in bootstrap() complete?");
    }
    p
}

fn msg_send_ptr() -> *mut c_void {
    static PTR: OnceLock<usize> = OnceLock::new();
    *PTR.get_or_init(|| sym("objc_msgSend") as usize) as *mut c_void
}

/// `objc_getClass(name)`.
pub fn get_class(name: &str) -> Class {
    let c = CString::new(name).unwrap();
    let f: extern "C" fn(*const i8) -> Class = unsafe { std::mem::transmute(sym("objc_getClass")) };
    f(c.as_ptr())
}

/// `sel_registerName(name)`.
pub fn sel(name: &str) -> Sel {
    let c = CString::new(name).unwrap();
    let f: extern "C" fn(*const i8) -> Sel =
        unsafe { std::mem::transmute(sym("sel_registerName")) };
    f(c.as_ptr())
}

/// `+[NSString stringWithUTF8String:]` — an autoreleased `NSString*` from a
/// Rust `&str`.
pub fn nsstring(s: &str) -> Id {
    let c = CString::new(s).unwrap_or_default();
    let cls = get_class("NSString");
    let f: extern "C" fn(Id, Sel, *const i8) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(cls, sel("stringWithUTF8String:"), c.as_ptr())
}

/// `[nsstr UTF8String]` read back into an owned `String`. Empty string for
/// a nil/non-UTF8 input rather than panicking.
pub fn string_from_nsstring(nsstr: Id) -> String {
    if nsstr.is_null() {
        return String::new();
    }
    let f: extern "C" fn(Id, Sel) -> *const i8 = unsafe { std::mem::transmute(msg_send_ptr()) };
    let ptr = f(nsstr, sel("UTF8String"));
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

// ── Typed message sends, one per ABI shape actually used ───────────────────
// Named by (return, args) shape rather than by any particular selector —
// each is reused across many call sites.

pub fn send0(recv: Id, s: Sel) -> Id {
    let f: extern "C" fn(Id, Sel) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s)
}

pub fn send0_bool(recv: Id, s: Sel) -> bool {
    let f: extern "C" fn(Id, Sel) -> bool = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s)
}

pub fn send0_i64(recv: Id, s: Sel) -> i64 {
    let f: extern "C" fn(Id, Sel) -> i64 = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s)
}

/// Zero-arg, `f64`-returning send — e.g. `GCControllerAxisInput.value`,
/// `GCControllerButtonInput.value` (analog stick/trigger reads).
pub fn send0_f64(recv: Id, s: Sel) -> f64 {
    let f: extern "C" fn(Id, Sel) -> f64 = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s)
}

pub fn send1_id(recv: Id, s: Sel, a: Id) -> Id {
    let f: extern "C" fn(Id, Sel, Id) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a)
}

pub fn send1_i64(recv: Id, s: Sel, a: i64) -> Id {
    let f: extern "C" fn(Id, Sel, i64) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a)
}

pub fn send1_bool(recv: Id, s: Sel, a: bool) -> Id {
    let f: extern "C" fn(Id, Sel, bool) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a)
}

pub fn send1_f64(recv: Id, s: Sel, a: f64) -> Id {
    let f: extern "C" fn(Id, Sel, f64) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a)
}

pub fn send2_id(recv: Id, s: Sel, a: Id, b: Id) -> Id {
    let f: extern "C" fn(Id, Sel, Id, Id) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a, b)
}

/// `-[NSApplication nextEventMatchingMask:untilDate:inMode:dequeue:]`-shaped:
/// one `u64` (an `NSUInteger` mask) then three more general-register args.
/// Verified against `cocoa_data` (`arg_classes: "g,g,g,g"`) rather than
/// assumed — the manual event-pump loop in `window.rs` is the one place
/// this project rolls its own `NSApplication` run loop instead of calling
/// `-[NSApplication run]`.
pub fn send_next_event(
    recv: Id,
    s: Sel,
    mask: u64,
    until_date: Id,
    in_mode: Id,
    dequeue: bool,
) -> Id {
    let f: extern "C" fn(Id, Sel, u64, Id, Id, bool) -> Id =
        unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, mask, until_date, in_mode, dequeue)
}

pub fn send3_id(recv: Id, s: Sel, a: Id, b: Id, c: Id) -> Id {
    let f: extern "C" fn(Id, Sel, Id, Id, Id) -> Id =
        unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a, b, c)
}

/// `-[AVAudioFormat initStandardFormatWithSampleRate:channels:]`-shaped: one
/// `f64` then one `i64` argument.
pub fn send1_f64_i64(recv: Id, s: Sel, a: f64, b: i64) -> Id {
    let f: extern "C" fn(Id, Sel, f64, i64) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a, b)
}

/// `-[AVAudioPCMBuffer initWithPCMFormat:frameCapacity:]`-shaped: one `Id`
/// then one `i64` argument.
pub fn send1_id_i64(recv: Id, s: Sel, a: Id, b: i64) -> Id {
    let f: extern "C" fn(Id, Sel, Id, i64) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a, b)
}

/// `-[NSSound initWithContentsOfFile:byReference:]`-shaped: one `Id` then
/// one `bool` argument.
pub fn send1_id_bool(recv: Id, s: Sel, a: Id, b: bool) -> Id {
    let f: extern "C" fn(Id, Sel, Id, bool) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a, b)
}

/// Two-`f64` send — e.g. `-[CAMetalLayer setDrawableSize:]`, whose one
/// `CGSize` argument is two `f64` fields passed as two separate arguments on
/// arm64 (same reasoning as `send_frame_init`'s four-`f64` `CGRect`).
pub fn send2_f64(recv: Id, s: Sel, a: f64, b: f64) -> Id {
    let f: extern "C" fn(Id, Sel, f64, f64) -> Id = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, a, b)
}

/// `-initWithFrame:` — `CGRect`'s four `f64` fields passed as four separate
/// arguments (ABI-correct on arm64: a homogeneous floating-point aggregate's
/// members are counted independently in `d0..`, not packed into `x` registers).
pub fn send_frame_init(recv: Id, s: Sel, x: f64, y: f64, w: f64, h: f64) -> Id {
    let f: extern "C" fn(Id, Sel, f64, f64, f64, f64) -> Id =
        unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, x, y, w, h)
}

/// A returned `CGPoint`/`NSPoint` — two `f64` fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// A returned `CGRect`/`NSRect` — origin then size, four `f64` fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Zero-arg, `CGPoint`-returning send — e.g. `-[NSEvent locationInWindow]`.
/// A two-`f64` struct is a homogeneous floating-point aggregate, so arm64
/// returns it in `v0`/`v1` rather than through the `sret` pointer the
/// `objc_msgSend_stret` variant exists for — which is why this can be a
/// plain typed cast of `objc_msgSend` like every other send here. Confirmed
/// against the `cocoa_data` ABI database (`NSEvent locationInWindow` →
/// `ret_class: h2`), not assumed.
pub fn send0_point(recv: Id, s: Sel) -> Point {
    let f: extern "C" fn(Id, Sel) -> Point = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s)
}

/// Zero-arg, `CGRect`-returning send — e.g. `-[NSView bounds]`. Four `f64`
/// fields is still an HFA (`cocoa_data`: `NSView bounds` → `ret_class: h4`),
/// returned in `v0..v3`; see [`send0_point`].
pub fn send0_rect(recv: Id, s: Sel) -> Rect {
    let f: extern "C" fn(Id, Sel) -> Rect = unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s)
}

/// `-[NSView convertPoint:fromView:]` — converts a point from another view's
/// coordinates (or window base coordinates when `from` is nil) into the
/// receiver's. The `CGPoint` argument's two `f64` members are passed
/// independently in `v0`/`v1` (the HFA argument rule, same as
/// [`send_frame_init`]), the view in `x2`; `cocoa_data` gives
/// `arg_classes: h2,g` and `ret_class: h2`.
pub fn send_convert_point(recv: Id, s: Sel, x: f64, y: f64, from: Id) -> Point {
    let f: extern "C" fn(Id, Sel, f64, f64, Id) -> Point =
        unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, x, y, from)
}

/// `-initWithContentRect:styleMask:backing:defer:` on `NSWindow`.
pub fn send_window_init(
    recv: Id,
    s: Sel,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    style_mask: u64,
    backing: u64,
    defer: bool,
) -> Id {
    let f: extern "C" fn(Id, Sel, f64, f64, f64, f64, u64, u64, bool) -> Id =
        unsafe { std::mem::transmute(msg_send_ptr()) };
    f(recv, s, x, y, w, h, style_mask, backing, defer)
}

// ── Runtime class registration (for view subclasses / delegate objects) ───

/// `objc_allocateClassPair(superclass, name, extraBytes:0)` — begin defining
/// a new Objective-C class. Add methods, then [`register_class`]. Used for
/// e.g. a key-capable `NSView` subclass (`acceptsFirstResponder`/`keyDown:`/
/// `keyUp:`, mirroring `IndexedPane.mod`'s `PaneView`) — see `graphics`'s
/// `input.rs`.
pub fn allocate_class(superclass: Class, name: &str) -> Class {
    let c = CString::new(name).unwrap();
    let f: extern "C" fn(Class, *const i8, usize) -> Class =
        unsafe { std::mem::transmute(sym("objc_allocateClassPair")) };
    f(superclass, c.as_ptr(), 0)
}

/// `class_addMethod(cls, sel, imp, types)`. `types` is the Objective-C type
/// encoding string, e.g. `"v@:@@"` for `-(void)foo:(id)a bar:(id)b`, `"B@:@"`
/// for a `BOOL`-returning one-object-arg method.
pub fn add_method(cls: Class, s: Sel, imp: *const c_void, types: &str) -> bool {
    let t = CString::new(types).unwrap();
    let f: extern "C" fn(Class, Sel, *const c_void, *const i8) -> bool =
        unsafe { std::mem::transmute(sym("class_addMethod")) };
    f(cls, s, imp, t.as_ptr())
}

/// `objc_registerClassPair(cls)` — finalize a class begun with
/// [`allocate_class`].
pub fn register_class(cls: Class) {
    let f: extern "C" fn(Class) = unsafe { std::mem::transmute(sym("objc_registerClassPair")) };
    f(cls)
}

/// `[[cls alloc] init]`.
pub fn alloc_init(class_name: &str) -> Id {
    let cls = get_class(class_name);
    send0(send0(cls, sel("alloc")), sel("init"))
}

pub const NIL: Id = std::ptr::null_mut();
