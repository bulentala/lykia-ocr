mod ocr;
mod state;

use eframe::egui;
use ocr::{OcrCancelHandle, OcrJobConfig, OcrProgressUpdate, OcrRunOutput};
use state::{AppState, OutputFormat};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::{Duration, Instant};

enum OcrEvent {
    Progress(OcrProgressUpdate),
    Completed(Result<OcrRunOutput, String>),
}

struct LykiaOcrApp {
    state: AppState,
    tx: Sender<OcrEvent>,
    rx: Receiver<OcrEvent>,
    cancel_handle: Option<OcrCancelHandle>,
}

impl Default for LykiaOcrApp {
    fn default() -> Self {
        let (tx, rx) = channel();
        Self {
            state: AppState::default(),
            tx,
            rx,
            cancel_handle: None,
        }
    }
}

impl LykiaOcrApp {
    fn start_ocr(&mut self, path_str: String, ctx: &egui::Context) {
        let cancel_handle = OcrCancelHandle::new();
        self.cancel_handle = Some(cancel_handle.clone());

        let config = OcrJobConfig {
            file_path: path_str.clone(),
            output_dir: self.state.output_dir.clone(),
            dpi: self.state.dpi,
            page_offset: self.state.page_offset,
            target_pages: self.state.target_pages.clone(),
            batch_size: self.state.batch_size,
            no_ocr: self.state.no_ocr,
            raw_cite_key: self.state.cite_key.clone(),
            raw_topics: self.state.topics_input.clone(),
            selected_format: self.state.output_format,
        };

        self.state.selected_path = Some(path_str.clone());
        self.state.is_processing = true;
        self.state.progress_done = 0;
        self.state.progress_total = None;
        self.state.started_at = Some(Instant::now());
        self.state.status_message = format!("Başlatılıyor: {}", path_str);

        let tx = self.tx.clone();
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let tx_prog = tx.clone();
            let ctx_prog = ctx_clone.clone();
            let res = ocr::run_ocr_job_streaming(config, cancel_handle, move |update| {
                let _ = tx_prog.send(OcrEvent::Progress(update));
                ctx_prog.request_repaint();
            });
            let _ = tx.send(OcrEvent::Completed(res));
            ctx_clone.request_repaint();
        });
    }

    fn poll_events(&mut self) {
        while let Ok(event) = self.rx.try_recv() {
            match event {
                OcrEvent::Progress(upd) => {
                    self.state.status_message = upd.status;
                    self.state.progress_done = upd.done_pages;
                    self.state.progress_total = upd.total_pages;
                    self.state.output_text = upd.preview_text;
                    self.state.saved_md_path = Some(upd.md_path.display().to_string());
                    self.state.saved_json_path = Some(upd.json_path.display().to_string());
                }
                OcrEvent::Completed(Ok(run_out)) => {
                    let was_cancelled = self
                        .cancel_handle
                        .as_ref()
                        .map(|h| h.is_cancelled())
                        .unwrap_or(false);
                    let elapsed_secs = self
                        .state
                        .started_at
                        .map(|t| t.elapsed().as_secs())
                        .unwrap_or(0);

                    self.state.is_processing = false;
                    self.cancel_handle = None;
                    self.state.progress_done = run_out.processed_pages;
                    self.state.progress_total = Some(run_out.processed_pages);
                    self.state.output_text = run_out.display_text;
                    self.state.saved_md_path = Some(run_out.md_path.display().to_string());
                    self.state.saved_json_path = Some(run_out.json_path.display().to_string());

                    if was_cancelled {
                        self.state.status_message = format!(
                            "İptal edildi — {} sayfa kaydedildi ({} sn).",
                            run_out.processed_pages, elapsed_secs
                        );
                    } else {
                        self.state.status_message = format!(
                            "Tamamlandı — {} sayfa işlendi ve kaydedildi ({} sn, {} DPI, Ofset: {}).",
                            run_out.processed_pages,
                            elapsed_secs,
                            self.state.dpi,
                            self.state.page_offset
                        );
                    }
                }
                OcrEvent::Completed(Err(err)) => {
                    self.state.is_processing = false;
                    self.cancel_handle = None;
                    self.state.status_message = format!("Hata: {}", err);
                }
            }
        }
    }
}

impl eframe::App for LykiaOcrApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_events();

        if self.state.is_processing {
            ctx.request_repaint_after(Duration::from_millis(250));
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Lykia OCR");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.state.is_processing {
                        if ui.button("İptal Et").clicked() {
                            if let Some(ref handle) = self.cancel_handle {
                                handle.cancel();
                                self.state.status_message =
                                    "İptal ediliyor, mevcut paket durduruluyor...".to_string();
                            }
                        }
                    } else if ui.button("Dosya Seç").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter(
                                "Belgeler ve Görseller",
                                &["pdf", "png", "jpg", "jpeg", "webp"],
                            )
                            .pick_file()
                        {
                            self.state.cite_key = ocr::default_cite_key_from_path(&path);
                            self.start_ocr(path.display().to_string(), ctx);
                        }
                    }

                    if ui.button("Finder'da Aç").clicked() {
                        match ocr::open_folder_in_finder(&self.state.output_dir) {
                            Ok(()) => {
                                if !self.state.is_processing {
                                    self.state.status_message = format!(
                                        "Finder'da açıldı: {}",
                                        self.state.output_dir.display()
                                    );
                                }
                            }
                            Err(err) => {
                                if !self.state.is_processing {
                                    self.state.status_message = format!("Hata: {}", err);
                                }
                            }
                        }
                    }

                    let pick_dir_btn = ui.add_enabled(
                        !self.state.is_processing,
                        egui::Button::new("Çıktı Klasörü Seç"),
                    );
                    if pick_dir_btn.clicked() {
                        if let Some(folder) = rfd::FileDialog::new()
                            .set_directory(&self.state.output_dir)
                            .pick_folder()
                        {
                            self.state.output_dir = folder.clone();
                            self.state.status_message = format!(
                                "Hedef çıktı klasörü güncellendi: {}",
                                folder.display()
                            );
                        }
                    }

                    let rerun_btn = ui.add_enabled(
                        !self.state.is_processing && self.state.selected_path.is_some(),
                        egui::Button::new("Yeniden Çalıştır"),
                    );
                    if rerun_btn.clicked() {
                        if let Some(existing) = self.state.selected_path.clone() {
                            self.start_ocr(existing, ctx);
                        }
                    }
                });
            });

            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.add_enabled_ui(!self.state.is_processing, |ui| {
                    ui.label("Sayfa Aralığı:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.state.target_pages)
                            .desired_width(95.0)
                            .hint_text("1-10 veya boş=tümü"),
                    )
                    .on_hover_text("Örnek: 1-20 veya 1-5,140-150. Tüm kitap için boş bırakın.");

                    ui.separator();
                    ui.label("Paket:");
                    ui.add(
                        egui::DragValue::new(&mut self.state.batch_size)
                            .range(1..=100)
                            .speed(1.0),
                    )
                    .on_hover_text("Her adımda kaç sayfa işleneceği (ör. 10 sayfa)");

                    ui.separator();
                    ui.label("DPI:");
                    ui.add(
                        egui::DragValue::new(&mut self.state.dpi)
                            .range(72..=600)
                            .speed(5.0),
                    );

                    ui.separator();
                    ui.label("Sayfa Ofseti:");
                    ui.add(
                        egui::DragValue::new(&mut self.state.page_offset)
                            .range(-500..=500)
                            .speed(1.0),
                    )
                    .on_hover_text("Kitap sayfa numarası = Taranan PDF sayfa no + Sayfa Ofseti");

                    ui.separator();
                    ui.checkbox(&mut self.state.no_ocr, "OCR Kapalı")
                        .on_hover_text("Metin katmanı hazır dijital PDF'ler için hızlandırır");

                    ui.separator();
                    ui.label("Görünüm:");
                    ui.selectable_value(
                        &mut self.state.output_format,
                        OutputFormat::Markdown,
                        "Markdown",
                    );
                    ui.selectable_value(
                        &mut self.state.output_format,
                        OutputFormat::Json,
                        "JSON",
                    );
                });
            });

            ui.add_space(4.0);

            ui.horizontal(|ui| {
                ui.add_enabled_ui(!self.state.is_processing, |ui| {
                    ui.label("Cite Key:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.state.cite_key)
                            .desired_width(220.0)
                            .hint_text("ör. cevik-2021-lykia-kitabi"),
                    );

                    ui.separator();
                    ui.label("Topic Etiketleri:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.state.topics_input)
                            .desired_width(260.0)
                            .hint_text("virgülle ayırın: lykia, strabon, ksanthos"),
                    );
                });

                if let Some(ref p) = self.state.selected_path {
                    ui.separator();
                    ui.label(format!("Kaynak: {}", p));
                }
            });

            ui.add_space(4.0);
            ui.label(format!("Hedef Klasör: {}", self.state.output_dir.display()));

            if let Some(ref md_p) = self.state.saved_md_path {
                ui.add_space(2.0);
                ui.label(format!("MD Çıktısı: {}", md_p));
            }
            if let Some(ref json_p) = self.state.saved_json_path {
                ui.add_space(2.0);
                ui.label(format!("JSON Çıktısı: {}", json_p));
            }

            ui.separator();
            ui.horizontal(|ui| {
                if self.state.is_processing {
                    ui.spinner();
                    if let Some(started) = self.state.started_at {
                        ui.label(format!("[{} sn]", started.elapsed().as_secs()));
                    }
                }
                ui.label(&self.state.status_message);
            });

            if let Some(total) = self.state.progress_total {
                if total > 0 {
                    let fraction = (self.state.progress_done as f32 / total as f32).clamp(0.0, 1.0);
                    ui.add(
                        egui::ProgressBar::new(fraction)
                            .text(format!("{} / {} sayfa", self.state.progress_done, total)),
                    );
                }
            }

            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.monospace(&self.state.output_text);
            });
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1040.0, 680.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Lykia OCR",
        options,
        Box::new(|_cc| Ok(Box::new(LykiaOcrApp::default()))),
    )
}
