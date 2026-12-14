//! Bind the same C ABI as engine/native_frame.py. No Python in the step loop.
use super::Counts;
use spire_native::{sim_create, sim_destroy, SimHandle};
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::MaybeUninit;
use std::ptr::{null, NonNull};
use std::sync::atomic::AtomicBool;

#[repr(C)]
struct Column {
    data: *const u32,
    bytes: usize,
}

#[repr(C)]
struct View {
    owner: *const c_void,
    act: u32,
    floor: u32,
    outcome: u32,
    advance_ns: u64,
    encode_ns: u64,
    columns: [Column; 13],
    native_steps: u64,
    forced_steps: u64,
    floors: [u32; 3],
    bosses: [u32; 3],
    battles: u32,
}

extern "C" {
    fn training_install(data: *const c_char) -> *mut c_void;
    fn training_error() -> *const c_char;
    fn training_release(v: *mut c_void);
    fn training_drop_frame(view: *mut View);
    fn training_reset(
        handle: *mut c_void,
        v: *const c_void,
        character: *const c_char,
        seed: *const c_char,
        ascension: u8,
        privileged: bool,
        settle: bool,
        cancel: *const AtomicBool,
        timeout_ms: u64,
        out: *mut View,
    ) -> bool;
    fn training_advance(
        handle: *mut c_void,
        v: *const c_void,
        before: *const View,
        route: usize,
        settle: bool,
        cancel: *const AtomicBool,
        timeout_ms: u64,
        out: *mut View,
    ) -> bool;
}

fn error() -> String {
    unsafe {
        CStr::from_ptr(training_error())
            .to_string_lossy()
            .into_owned()
    }
}

pub struct Vocabulary {
    ptr: NonNull<c_void>,
    select_one: u32,
}

// Training installs a read-only vocabulary. All workers join before release.
unsafe impl Sync for Vocabulary {}

impl Vocabulary {
    pub fn load(path: String) -> Self {
        let bytes = std::fs::read(path).unwrap();
        let plan: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let select_one = plan["verbs"]["SELECT_ONE"].as_u64().unwrap() as u32;
        let data = CString::new(bytes).unwrap();
        let ptr = NonNull::new(unsafe { training_install(data.as_ptr()) })
            .unwrap_or_else(|| panic!("{}", error()));
        Self { ptr, select_one }
    }
}

impl Drop for Vocabulary {
    fn drop(&mut self) {
        unsafe { training_release(self.ptr.as_ptr()) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        unsafe { training_drop_frame(self) }
    }
}

pub struct Session<'a> {
    vocab: &'a Vocabulary,
    handle: *mut SimHandle,
    view: Option<View>,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        sim_destroy(self.handle);
    }
}

impl<'a> Session<'a> {
    pub fn new(vocab: &'a Vocabulary) -> Self {
        Self {
            vocab,
            handle: sim_create(1),
            view: None,
        }
    }

    pub fn advance(
        &mut self,
        seed: u64,
        rng: &mut u64,
        counts: &mut Counts,
    ) -> Result<Option<&'static str>, String> {
        let mut out = MaybeUninit::<View>::uninit();
        let handle = self.handle.cast();
        let v = self.vocab.ptr.as_ptr();
        let mut substantive = false;
        // Each successful call initializes a fresh owned frame. The prior
        // frame and all borrowed columns stay live through the call.
        let ok = if let Some(before) = &self.view {
            let ops = &before.columns[5];
            let index = super::choose(rng, ops.bytes / size_of::<u32>())?;
            substantive = before.columns[8].bytes == 0
                || unsafe { *ops.data.add(index) } != self.vocab.select_one;
            unsafe { training_advance(handle, v, before, index, true, null(), 0, out.as_mut_ptr()) }
        } else {
            let name = CString::new(format!("P0-{seed}")).unwrap();
            unsafe {
                training_reset(
                    handle,
                    v,
                    c"IRONCLAD".as_ptr(),
                    name.as_ptr(),
                    0,
                    true,
                    true,
                    null(),
                    0,
                    out.as_mut_ptr(),
                )
            }
        };
        if !ok {
            return Err(error());
        }
        let view = unsafe { out.assume_init() };
        counts.steps += view.native_steps as usize;
        counts.substantive += usize::from(substantive);
        counts.actions += view.forced_steps as usize + usize::from(substantive);
        counts.encode_ns += view.encode_ns;
        counts.advance_ns += view.advance_ns;
        let status = match view.outcome {
            0 => None,
            1 => Some("victory"),
            2 => Some("death"),
            _ => return Err("unconfirmed terminal".into()),
        };
        self.view = Some(view);
        Ok(status)
    }
}
