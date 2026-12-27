#[macro_use]
pub mod json;
pub mod game;
pub type Result<T> = std::result::Result<T, String>;
pub mod memory;
pub mod model;
pub const DEFAULT: &str = "PREDICTORS_MEMORY/_foundations/foundation-v4-october-calibrated";
pub fn safe(id: &str) -> Result<&str> {
    if id.is_empty()
        || id.starts_with('.')
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
    {
        Err(format!("Invalid identifier {id}"))
    } else {
        Ok(id)
    }
}
pub fn err(e: std::io::Error) -> String {
    e.to_string()
}
pub mod almm;
pub mod cli;
pub mod evaluation;
pub mod gui;
pub mod session;
pub mod simulation;
pub mod training;
pub mod tree;
pub fn locate_data() -> Result<()> {
    if !std::path::Path::new("PREDICTORS_MEMORY").exists() || std::env::args_os().len() == 1 {
        let path = std::env::current_exe().map_err(err)?;
        if let Some(dir) = path
            .parent()
            .filter(|p| p.join("PREDICTORS_MEMORY").exists())
        {
            std::env::set_current_dir(dir).map_err(err)?
        }
    }
    Ok(())
}
