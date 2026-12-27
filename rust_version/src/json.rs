// Local JSON records use the original field names. Keep optional-field defaults together.
use crate::{Result, err};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
pub use serde_json::Value as J;
use std::{
    fs,
    io::{Read, Write},
    path::Path,
};
macro_rules! obj {
    ($($k:expr => $v:expr),* $(,)?) => {
        crate::json::J::Object([$(($k.to_string(),crate::json::J::from($v))),*].into_iter().collect())
    }
}
pub trait Fields {
    fn null(&self) -> bool;
    fn s(&self) -> &str;
    fn n(&self) -> f64;
    fn i(&self) -> i32;
    fn u(&self) -> usize;
    fn yes(&self) -> bool;
    fn list(&self) -> &[J];
    fn pairs(&self) -> impl Iterator<Item = (&String, &J)>;
    fn read(path: impl AsRef<Path>) -> Result<J>;
}
impl Fields for J {
    fn null(&self) -> bool {
        self.is_null()
    }
    fn s(&self) -> &str {
        self.as_str().unwrap_or_default()
    }
    fn n(&self) -> f64 {
        self.as_f64().unwrap_or_default()
    }
    fn i(&self) -> i32 {
        self.n() as i32
    }
    fn u(&self) -> usize {
        self.n() as usize
    }
    fn yes(&self) -> bool {
        self.as_bool().unwrap_or(false)
    }
    fn list(&self) -> &[J] {
        self.as_array().map(Vec::as_slice).unwrap_or_default()
    }
    fn pairs(&self) -> impl Iterator<Item = (&String, &J)> {
        self.as_object().into_iter().flatten()
    }
    fn read(path: impl AsRef<Path>) -> Result<J> {
        parse(&read_text(path.as_ref())?)
    }
}
pub fn parse(s: &str) -> Result<J> {
    serde_json::from_str(s).map_err(|e| e.to_string())
}
pub fn read_text(path: &Path) -> Result<String> {
    let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if data.starts_with(&[0x1f, 0x8b]) {
        let mut s = String::new();
        GzDecoder::new(data.as_slice())
            .read_to_string(&mut s)
            .map_err(err)?;
        Ok(s)
    } else {
        String::from_utf8(data).map_err(|e| e.to_string())
    }
}
pub fn gzip(path: &Path, j: &J) -> Result<()> {
    let mut zip = GzEncoder::new(Vec::new(), Compression::fast());
    zip.write_all(j.to_string().as_bytes()).map_err(err)?;
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, zip.finish().map_err(err)?).map_err(err)?;
    fs::rename(tmp, path).map_err(err)
}
