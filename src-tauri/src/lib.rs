mod classifier;
mod engine;
mod history;
mod model_types;

use std::path::PathBuf;
use std::sync::Arc;

use base64::Engine as _;
use serde_json::Value;
use tauri::{AppHandle, Manager, State};

use crate::engine::InferenceEngine;
use crate::history::{HistoryEntry, HistoryStore};
use crate::model_types::{ClassificationOutput, ModelStatusInfo};

struct AppState {
    engine: Arc<InferenceEngine>,
    history: Arc<HistoryStore>,
}

fn resolve_default_model_dirs(app: &AppHandle) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(app_data) = app.path().app_local_data_dir() {
        candidates.push(app_data.join("models"));
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("models"));
        candidates.push(res_dir.join("_up_").join("models"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("models"));
        }
    }
    candidates
}

#[tauri::command]
fn get_model_status(state: State<'_, AppState>) -> ModelStatusInfo {
    state.engine.status()
}

#[tauri::command]
fn get_evaluation_report(state: State<'_, AppState>) -> Option<Value> {
    state.engine.evaluation_report()
}

#[tauri::command]
async fn classify_image_base64(
    image_base64: String,
    include_overlay: bool,
    ood_enabled: bool,
    state: State<'_, AppState>,
) -> Result<ClassificationOutput, String> {
    let engine = state.engine.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let b64_clean = match image_base64.split_once(",") {
            Some((_, payload)) => payload,
            None => image_base64.as_str(),
        };
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64_clean.trim())
            .map_err(|e| format!("Decode base64 gagal: {e}"))?;
        engine
            .classify_encoded_bytes(&bytes, include_overlay, ood_enabled)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Task gagal dijalankan: {e}"))?
}

#[tauri::command]
async fn classify_image_path(
    file_path: String,
    include_overlay: bool,
    ood_enabled: bool,
    state: State<'_, AppState>,
) -> Result<ClassificationOutput, String> {
    let engine = state.engine.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let bytes = std::fs::read(&file_path)
            .map_err(|e| format!("Gagal membaca file {file_path}: {e}"))?;
        engine
            .classify_encoded_bytes(&bytes, include_overlay, ood_enabled)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Task gagal dijalankan: {e}"))?
}

#[tauri::command]
async fn classify_rgba_frame(
    width: u32,
    height: u32,
    rgba_bytes: Vec<u8>,
    include_overlay: bool,
    ood_enabled: bool,
    state: State<'_, AppState>,
) -> Result<ClassificationOutput, String> {
    let engine = state.engine.clone();
    tauri::async_runtime::spawn_blocking(move || {
        engine
            .classify_rgba_frame(width, height, &rgba_bytes, include_overlay, ood_enabled)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Task gagal dijalankan: {e}"))?
}

#[tauri::command]
async fn import_bundle_zip(
    zip_path: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ModelStatusInfo, String> {
    let engine = state.engine.clone();
    let target_dir = app
        .path()
        .app_local_data_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("models");

    tauri::async_runtime::spawn_blocking(move || {
        engine
            .import_bundle_zip(&PathBuf::from(zip_path), &target_dir)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Gagal memproses bundle ZIP: {e}"))?
}

#[tauri::command]
fn list_history_entries(state: State<'_, AppState>) -> Vec<HistoryEntry> {
    state.history.list()
}

#[tauri::command]
fn save_history_entry(
    source_mode: String,
    source_name: String,
    timestamp_label: String,
    thumbnail_data_url: String,
    result: ClassificationOutput,
    state: State<'_, AppState>,
) -> Result<HistoryEntry, String> {
    state
        .history
        .add(
            source_mode,
            source_name,
            timestamp_label,
            thumbnail_data_url,
            result,
        )
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn delete_history_entry(
    id: String,
    state: State<'_, AppState>,
) -> Result<Vec<HistoryEntry>, String> {
    state.history.delete(&id).map_err(|e| e.to_string())
}

#[tauri::command]
fn clear_history(state: State<'_, AppState>) -> Result<(), String> {
    state.history.clear().map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let engine = Arc::new(InferenceEngine::new());
    let engine_setup = engine.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(move |app| {
            let history_dir = app
                .path()
                .app_local_data_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("history");
            let history = Arc::new(HistoryStore::new(history_dir));
            app.manage(AppState {
                engine: engine_setup.clone(),
                history,
            });

            let candidates = resolve_default_model_dirs(app.handle());
            let mut loaded_ok = false;
            for dir in candidates {
                if dir.join("mobilenetv2_features.onnx").exists()
                    && dir.join("naive_bayes_model.json").exists()
                {
                    match engine_setup.load_from_dir(&dir) {
                        Ok(info) => {
                            println!(
                                "[OryzaLab] Model berhasil dimuat dari {} ({}, {} kelas)",
                                dir.display(),
                                info.model_name,
                                info.classes.len()
                            );
                            loaded_ok = true;
                            break;
                        }
                        Err(err) => {
                            eprintln!("Peringatan gagal memuat model dari {}: {err}", dir.display());
                        }
                    }
                }
            }
            if !loaded_ok {
                eprintln!("[OryzaLab] Model belum ditemukan secara otomatis. Gunakan tombol 'Muat bundle ZIP' di aplikasi.");
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_model_status,
            get_evaluation_report,
            classify_image_base64,
            classify_image_path,
            classify_rgba_frame,
            import_bundle_zip,
            list_history_entries,
            save_history_entry,
            delete_history_entry,
            clear_history,
        ])
        .run(tauri::generate_context!())
        .expect("error while running OryzaLab Tauri application");
}
