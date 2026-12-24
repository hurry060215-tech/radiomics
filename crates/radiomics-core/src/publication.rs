//! Publish complete files only, and stage command output until every writer has succeeded.
//! New result directories are published by a same-filesystem rename. For an existing
//! directory only generated basenames are replaced, with rollback on publication errors.
use crate::errors::{ErrorCode, RadResult, RadiomicsError};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};

fn invalid(message: impl Into<String>) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, message)
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn reserve<T>(
    directory: &Path,
    create: impl Fn(&Path) -> std::io::Result<T>,
) -> RadResult<(PathBuf, T)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = directory.join(format!(".radiomics-{}-{id}.tmp", std::process::id()));
        match create(&path) {
            Ok(value) => return Ok((path, value)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Refuse dangling symlinks, directories, devices and unapproved replacements.
pub fn validate_file(path: &Path, overwrite: bool) -> RadResult<()> {
    match fs::symlink_metadata(path) {
        Ok(m) if !overwrite || !m.is_file() => Err(invalid(format!(
            "Output '{}' exists or is not an ordinary file. Choose a new location or allow overwrite.",
            path.display()
        ))),
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Hard-link publication reserves a previously unused name without a check/rename race.
/// Existing files approved for replacement are atomically replaced by a rename.
fn publish_file(source: &Path, path: &Path, overwrite: bool) -> RadResult<()> {
    validate_file(path, overwrite)?;
    if overwrite {
        fs::rename(source, path)?;
    } else {
        fs::hard_link(source, path)?;
    }
    Ok(())
}

/// Write and sync a sibling, then publish it. Never truncate a previous artifact.
pub fn write_file(
    path: &Path,
    overwrite: bool,
    write: impl FnOnce(&mut File) -> RadResult<()>,
) -> RadResult<()> {
    validate_file(path, overwrite)?;
    let (temp, mut file) = reserve(parent(path), |p| {
        if p == path {
            return Err(ErrorKind::AlreadyExists.into());
        }
        OpenOptions::new().write(true).create_new(true).open(p)
    })?;
    let result = (|| {
        write(&mut file)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        publish_file(&temp, path, overwrite)
    })();
    if !overwrite || result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Directory owned by one operation. Only flat regular files may be published.
pub struct Staging {
    target: PathBuf,
    scratch: PathBuf,
    overwrite: bool,
    keep: bool,
    create_directory: bool,
}

impl Staging {
    /// Prepare a new command result directory, or replace its known files on request.
    pub fn directory(path: &Path, overwrite: bool) -> RadResult<Self> {
        let existing = match fs::symlink_metadata(path) {
            Ok(m) if !m.is_dir() || !overwrite => {
                return Err(invalid("Output directory exists or is not a directory. Choose a new location or allow overwrite."));
            }
            Ok(_) => true,
            Err(e) if e.kind() == ErrorKind::NotFound => false,
            Err(e) => return Err(e.into()),
        };
        let base = if existing { path } else { parent(path) };
        fs::create_dir_all(base)?;
        Self::new(path, base, overwrite, !existing)
    }

    /// Stage an associated group such as a feature table and its manifest.
    pub fn files(directory: &Path, overwrite: bool) -> RadResult<Self> {
        fs::create_dir_all(directory)?;
        Self::new(directory, directory, overwrite, false)
    }

    fn new(path: &Path, base: &Path, overwrite: bool, create_directory: bool) -> RadResult<Self> {
        let (scratch, ()) = reserve(base, |p| {
            if p == path {
                return Err(ErrorKind::AlreadyExists.into());
            }
            fs::create_dir(p)
        })?;
        Ok(Self {
            target: path.to_owned(),
            scratch,
            overwrite,
            keep: false,
            create_directory,
        })
    }

    pub fn path(&self) -> &Path {
        &self.scratch
    }

    pub fn publish(self) -> RadResult<()> {
        self.publish_replacing(BTreeSet::new())
    }

    /// Retire only names proven to have belonged to a previous generation.
    pub fn publish_replacing(mut self, obsolete: BTreeSet<PathBuf>) -> RadResult<()> {
        // Serialize publication within the process. Preparation remains parallel.
        static COMMIT: Mutex<()> = Mutex::new(());
        let _guard = COMMIT
            .lock()
            .map_err(|_| invalid("Previous publication was interrupted."))?;
        if self.create_directory {
            if self.target.try_exists()? {
                return Err(invalid(
                    "The result directory was created by another writer.",
                ));
            }
            fs::rename(&self.scratch, &self.target)?;
            self.keep = true;
            return Ok(());
        }
        if !fs::symlink_metadata(&self.target)?.is_dir() {
            return Err(invalid("Output directory changed during execution."));
        }
        let mut names: Vec<_> = fs::read_dir(&self.scratch)?
            .map(|entry| {
                let entry = entry?;
                if !entry.file_type()?.is_file() {
                    return Err(invalid("A staged output is not a regular file."));
                }
                Ok(PathBuf::from(entry.file_name()))
            })
            .collect::<RadResult<_>>()?;
        // Publish metadata after its payloads.
        names.sort_by_key(|name| {
            let s = name.to_string_lossy();
            match s.as_ref() {
                "manifest.json" | "extraction.json" | "summary.json" => 2,
                _ if s.ends_with(".manifest.json") || s == "blocks.jsonl" => 1,
                _ => 0,
            }
        });
        for name in &obsolete {
            if !self.overwrite
                || !matches!(name.components().next(), Some(Component::Normal(_)))
                || name.components().count() != 1
            {
                return Err(invalid(
                    "Invalid retired output filename or missing overwrite permission.",
                ));
            }
        }
        let retired: Vec<_> = obsolete
            .into_iter()
            .filter(|name| !self.scratch.join(name).exists())
            .collect();
        for name in names.iter().chain(&retired) {
            validate_file(&self.target.join(name), self.overwrite)?;
        }
        let backup = self.scratch.join(".previous");
        fs::create_dir(&backup)?;
        let mut applied = Vec::new();
        let result = (|| -> RadResult<()> {
            for name in names {
                let target = self.target.join(&name);
                let previous = if self.overwrite && target.try_exists()? {
                    let copy = backup.join(&name);
                    fs::hard_link(&target, &copy)
                        .or_else(|_| fs::copy(&target, &copy).map(|_| ()))?;
                    Some(copy)
                } else {
                    None
                };
                publish_file(&self.scratch.join(&name), &target, self.overwrite)?;
                applied.push((target, previous));
            }
            for name in retired {
                let target = self.target.join(&name);
                if target.try_exists()? {
                    let previous = backup.join(name);
                    fs::rename(&target, &previous)?;
                    applied.push((target, Some(previous)));
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            let mut failed = false;
            for (target, prior) in applied.into_iter().rev() {
                failed |= match prior {
                    Some(old) => fs::rename(old, target),
                    None => fs::remove_file(target),
                }
                .is_err();
            }
            if failed {
                self.keep = true;
                return Err(invalid(format!("Publication failed ({error}) and rollback was incomplete. Recover previous outputs in '{}'.",backup.display())));
            }
            return Err(error);
        }
        Ok(())
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.scratch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area() -> Staging {
        let root = std::env::temp_dir();
        Staging::files(&root, true).unwrap()
    }

    #[test]
    fn racing_creation_publishes_one_complete_payload_and_preserves_user_data() {
        let work = area();
        let path = work.path().join("model.rad");
        let attempts = std::thread::scope(|scope| {
            let mut handles = vec![];
            for i in 1..=12u8 {
                let path = &path;
                handles.push(scope.spawn(move || {
                    write_file(path, false, |file| {
                        file.write_all(&vec![i; 65536])?;
                        Ok(())
                    })
                }));
            }
            handles
                .into_iter()
                .map(|t| t.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(attempts.iter().filter(|s| s.is_ok()).count(), 1);
        let contents = fs::read(&path).unwrap();
        assert_eq!(contents.len(), 65536);
        assert!(contents.iter().all(|x| *x == contents[0]));
        let error = write_file(&path, true, |file| {
            file.write_all(b"part")?;
            Err(invalid("simulated failed operation"))
        });
        assert!(error.is_err());
        assert_eq!(fs::read(&path).unwrap(), contents);
        assert_eq!(fs::read_dir(work.path()).unwrap().count(), 1);
    }

    #[test]
    fn staging_rolls_back_rejected_sets_and_never_retires_unscoped_files() {
        let work = area();
        let dest = work.path().join("results");
        {
            let staged = Staging::directory(&dest, false).unwrap();
            fs::write(staged.path().join("partial.csv"), b"incomplete").unwrap();
        }
        assert!(!dest.exists());
        let staged = Staging::directory(&dest, false).unwrap();
        fs::write(staged.path().join("record.csv"), b"complete").unwrap();
        staged.publish().unwrap();
        let old = dest.join("record.csv");
        let blocked = dest.join("manifest.json");
        fs::create_dir(&blocked).unwrap();
        let staged = Staging::directory(&dest, true).unwrap();
        fs::write(staged.path().join("record.csv"), b"new").unwrap();
        fs::write(staged.path().join("manifest.json"), b"new").unwrap();
        assert!(staged.publish().is_err());
        assert_eq!(fs::read(&old).unwrap(), b"complete");
        let outsider = work.path().join("notes.txt");
        fs::write(&outsider, b"untouched").unwrap();
        let staged = Staging::directory(&dest, true).unwrap();
        assert!(staged
            .publish_replacing(BTreeSet::from([PathBuf::from("../notes.txt")]))
            .is_err());
        assert_eq!(fs::read(outsider).unwrap(), b"untouched");
        assert!(blocked.is_dir());
    }
}
