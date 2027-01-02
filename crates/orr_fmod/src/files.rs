//! Sound files that FMOD reads from packs.

use std::ffi::{c_uint, c_void};
use std::io::Write;
use std::sync::{Arc, Weak};

use fmod::{Channel, FileBuffer, FileSystem, FileSystemSync, Mode, Sound, SoundBuilder, Utf8CStr};
use orr::pack::{Archive, AssetId, Blob, Class, sound};

use crate::Result;

/// A sound file in a pack. It is never freed, as FMOD may open a sound's file again for as long as
/// the sound lives, which only the application knows.
struct PackFile {
    archive: Weak<Archive>,
    id: AssetId,
    blob: Blob,
}

/// The files FMOD has been given.
#[derive(Default)]
pub(crate) struct Files {
    opened: Vec<&'static PackFile>,
    /// Sounds to release when their channels have ended.
    ending: Vec<(Channel, Sound)>,
}

impl Files {
    pub(crate) fn open(
        &mut self,
        system: &fmod::System,
        archive: &Arc<Archive>,
        id: AssetId,
        mode: Mode,
    ) -> Result<Sound> {
        let holds =
            |f: &&&PackFile| f.id == id && std::ptr::eq(f.archive.as_ptr(), Arc::as_ptr(archive));
        let file = if let Some(file) = self.opened.iter().find(holds) {
            *file
        } else {
            let entry = archive.expect(id, Class::Sound as u16, sound::SCHEMA)?;
            let blob = archive.blobs(entry)[0];
            let file = PackFile {
                archive: Arc::downgrade(archive),
                id,
                blob,
            };
            let file: &'static PackFile = Box::leak(Box::new(file));
            self.opened.push(file);
            file
        };
        let file = std::ptr::from_ref(file).cast_mut();
        let builder = SoundBuilder::open(fmod::c!("sound")).with_mode(mode);
        Ok(builder
            .with_filesystem_sync::<Reading>(file.cast())
            .build(*system)?)
    }

    pub(crate) fn release_after(&mut self, channel: Channel, sound: Sound) {
        self.ending.push((channel, sound));
    }

    pub(crate) fn release_ended(&mut self) {
        self.ending.retain(|(channel, sound)| {
            let plays = channel.is_playing().unwrap_or(false);
            if !plays {
                let _ = sound.release();
            }
            plays
        });
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        for (channel, sound) in &self.ending {
            let _ = channel.stop();
            let _ = sound.release();
        }
    }
}

/// A file FMOD has open, and how far it has read.
struct Reading {
    archive: Arc<Archive>,
    blob: Blob,
    at: u32,
    bytes: Vec<u8>,
}

impl FileSystem for Reading {
    fn open(_: &Utf8CStr, file: *mut c_void) -> fmod::Result<(*mut c_void, c_uint)> {
        // SAFETY: `Files::open` passes a `PackFile`, which is never freed.
        let file = unsafe { &*file.cast::<PackFile>() };
        let archive = file.archive.upgrade().ok_or(fmod::Error::FileNotFound)?;
        let reading = Self {
            archive,
            blob: file.blob,
            at: 0,
            bytes: Vec::new(),
        };
        Ok((
            Box::into_raw(Box::new(reading)).cast(),
            file.blob.stored_len,
        ))
    }

    fn close(reading: *mut c_void, _: *mut c_void) -> fmod::Result<()> {
        // SAFETY: `open` made it, and FMOD closes a file once.
        drop(unsafe { Box::from_raw(reading.cast::<Self>()) });
        Ok(())
    }
}

impl FileSystemSync for Reading {
    fn read(reading: *mut c_void, _: *mut c_void, mut out: FileBuffer<'_>) -> fmod::Result<()> {
        // SAFETY: `open` made it, and FMOD reads a file from one thread at a time.
        let reading = unsafe { &mut *reading.cast::<Self>() };
        let Self {
            archive,
            blob,
            at,
            bytes,
        } = reading;
        let count = ((blob.stored_len - *at) as usize).min(out.capacity());
        let read = if let Some(stored) = archive.stored(blob, None) {
            &stored[*at as usize..][..count]
        } else {
            bytes.resize(count, 0);
            (archive.read_stored_at(blob, *at, bytes)).map_err(|_| fmod::Error::FileBad)?;
            bytes
        };
        *at += count as u32;
        out.write_all(read).map_err(|_| fmod::Error::FileBad)
    }

    fn seek(reading: *mut c_void, _: *mut c_void, to: c_uint) -> fmod::Result<()> {
        // SAFETY: as in `read`.
        let reading = unsafe { &mut *reading.cast::<Self>() };
        if to > reading.blob.stored_len {
            return Err(fmod::Error::FileCouldNotSeek);
        }
        reading.at = to;
        Ok(())
    }
}
