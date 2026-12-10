mod classifier;
mod engine;
mod model_types;

use std::path::PathBuf;
use std::sync::Arc;

use base64::Engine as _;
use serde_json::Value;
use tauri::{AppHandle, Manager, State};

use crate::engine::InferenceEngine;
use crate::model_types::{ClassificationOutput, ModelStatusInfo};

struct AppState {
    engine: Arc<InferenceEngine>,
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let engine = Arc::new(InferenceEngine::new());
    let engine_setup = engine.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState { engine })
        .setup(move |app| {
            let candidates = resolve_default_model_dirs(app.handle());
            for dir in candidates {
                if dir.join("mobilenetv2_features.onnx").exists()
                    && dir.join("naive_bayes_model.json").exists()
                {
                    if let Err(err) = engine_setup.load_from_dir(&dir) {
                        eprintln!("Peringatan gagal memuat model dari {}: {err}", dir.display());
                    } else {
                        break;
                    }
                }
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
        ])
        .run(tauri::generate_context!())
        .expect("error while running OryzaLab Tauri application");
}
