use leduc::{cli::Args, gui::App};
use std::sync::{Arc, Mutex};

type Table = Arc<Mutex<App>>;
#[tauri::command]
async fn dispatch(request: String, table: tauri::State<'_, Table>) -> Result<String, String> {
    let table = table.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        table
            .lock()
            .map_err(|_| "Table unavailable".to_string())?
            .dispatch(&request)
    })
    .await
    .map_err(|e| e.to_string())?
}
fn main() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    leduc::locate_data()?;
    if !args.0.is_empty() && args.command() != "gui" {
        return leduc::cli::run(&args);
    }

    let table = Arc::new(Mutex::new(App::new(&args)?));
    tauri::Builder::default()
        .manage(table)
        .invoke_handler(tauri::generate_handler![dispatch])
        .run(tauri::generate_context!())
        .map_err(|e| e.to_string())
}
