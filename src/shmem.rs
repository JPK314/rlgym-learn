use std::fs::{self, OpenOptions};
use std::io;
use std::path::PathBuf;

use memmap2::MmapMut;

pub struct Shmem {
    mmap: Option<MmapMut>,
    flink: Option<PathBuf>,
}

impl Shmem {
    pub fn create(flink_path: &str, size: usize) -> io::Result<Self> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shared memory size must be greater than 0",
            ));
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(flink_path)?;
        let mmap = match file
            .set_len(size as u64)
            .and_then(|()| unsafe { MmapMut::map_mut(&file) })
        {
            Ok(mmap) => mmap,
            Err(err) => {
                drop(file);
                let _ = fs::remove_file(flink_path);
                return Err(err);
            }
        };

        Ok(Self {
            mmap: Some(mmap),
            flink: Some(PathBuf::from(flink_path)),
        })
    }

    pub fn open(flink_path: &str) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(flink_path)?;
        if file.metadata()?.len() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shared memory file is empty",
            ));
        }
        let mmap = unsafe { MmapMut::map_mut(&file)? };

        Ok(Self {
            mmap: Some(mmap),
            flink: None,
        })
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.mmap.as_mut().unwrap().as_mut_ptr()
    }

    pub unsafe fn as_slice(&self) -> &[u8] {
        self.mmap.as_ref().unwrap()
    }

    pub unsafe fn as_slice_mut(&mut self) -> &mut [u8] {
        self.mmap.as_mut().unwrap()
    }
}

impl Drop for Shmem {
    fn drop(&mut self) {
        // Unmap before removing the file (required on Windows).
        drop(self.mmap.take());
        if let Some(flink) = &self.flink {
            let _ = fs::remove_file(flink);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Shmem;
    use raw_sync::Timeout;
    use raw_sync::events::{Event, EventInit, EventState};
    use std::fs;
    use std::time::Duration;

    #[test]
    fn create_open_read_write_and_cleanup() {
        let dir = std::env::temp_dir().join(format!(
            "rlgym_learn_shmem_test_{:016x}",
            fastrand::u64(..)
        ));
        fs::create_dir_all(&dir).unwrap();
        let flink = dir.join("test_flink");
        let flink_str = flink.to_str().unwrap();

        {
            let mut owner = Shmem::create(flink_str, 4096).unwrap();
            let mut reader = Shmem::open(flink_str).unwrap();

            assert!(flink.exists());

            let (owner_evt, used_bytes) = unsafe { Event::new(owner.as_mut_ptr(), true).unwrap() };
            let (reader_evt, reader_used_bytes) =
                unsafe { Event::from_existing(reader.as_mut_ptr()).unwrap() };
            assert_eq!(used_bytes, reader_used_bytes);

            let owner_slice = unsafe { &mut owner.as_slice_mut()[used_bytes..] };
            let reader_slice = unsafe { &reader.as_slice()[used_bytes..] };

            let payload = b"hello shared memory";
            owner_slice[..payload.len()].copy_from_slice(payload);
            owner_evt.set(EventState::Signaled).unwrap();

            reader_evt.wait(Timeout::Val(Duration::from_secs(1))).unwrap();
            assert_eq!(&reader_slice[..payload.len()], payload);

            // Reverse direction write check
            let reader_mut = unsafe { &mut reader.as_slice_mut()[used_bytes..] };
            reader_mut[0] = b'H';
            let owner_ro = unsafe { &owner.as_slice()[used_bytes..] };
            assert_eq!(owner_ro[0], b'H');
        }

        assert!(!flink.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
