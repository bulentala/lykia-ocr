use std::env;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Markdown,
    Json,
}

impl OutputFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Markdown => "Markdown",
            Self::Json => "JSON",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AppState {
    pub selected_path: Option<String>,
    pub output_dir: PathBuf,
    pub active_source_dir: Option<PathBuf>,
    pub saved_md_path: Option<String>,
    pub saved_json_path: Option<String>,
    pub saved_webp_count: usize,
    pub dpi: u32,
    pub page_offset: i32,
    pub target_pages: String,
    pub batch_size: u32,
    pub no_ocr: bool,
    pub tr_postprocess: bool,
    pub export_webp: bool,
    pub cite_key: String,
    pub topics_input: String,
    pub output_format: OutputFormat,
    pub status_message: String,
    pub output_text: String,
    pub is_processing: bool,
    pub progress_done: usize,
    pub progress_total: Option<usize>,
    pub started_at: Option<Instant>,
}

impl Default for AppState {
    fn default() -> Self {
        let default_output_dir = env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("output");

        Self {
            selected_path: None,
            output_dir: default_output_dir,
            active_source_dir: None,
            saved_md_path: None,
            saved_json_path: None,
            saved_webp_count: 0,
            dpi: 200,
            page_offset: 0,
            target_pages: "1-10".to_string(),
            batch_size: 10,
            no_ocr: false,
            tr_postprocess: true,
            export_webp: true,
            cite_key: String::new(),
            topics_input: "lykia".to_string(),
            output_format: OutputFormat::Markdown,
            status_message: "Hazır — Sayfa aralığı (boş = tümü), DPI ve ofseti ayarlayıp dosya seçin.".to_string(),
            output_text: "# Lykia OCR Çıktısı\n\nHenüz işlenmiş bir belge yok.".to_string(),
            is_processing: false,
            progress_done: 0,
            progress_total: None,
            started_at: None,
        }
    }
}
