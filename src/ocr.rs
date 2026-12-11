use crate::state::OutputFormat;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
pub struct OcrRunOutput {
    pub display_text: String,
    pub source_dir: PathBuf,
    pub md_path: PathBuf,
    pub json_path: PathBuf,
    pub processed_pages: usize,
    pub webp_pages: usize,
    pub webp_warning: Option<String>,
}

#[derive(Clone, Debug)]
pub struct OcrProgressUpdate {
    pub status: String,
    pub done_pages: usize,
    pub total_pages: Option<usize>,
    pub preview_text: String,
    pub source_dir: PathBuf,
    pub md_path: PathBuf,
    pub json_path: PathBuf,
    pub webp_pages: usize,
}

#[derive(Clone)]
pub struct OcrCancelHandle {
    cancelled: Arc<AtomicBool>,
    active_child: Arc<Mutex<Option<Child>>>,
}

impl OcrCancelHandle {
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            active_child: Arc::new(Mutex::new(None)),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.active_child.lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.kill();
            }
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn set_child(&self, child: Child) {
        if let Ok(mut guard) = self.active_child.lock() {
            *guard = Some(child);
        }
    }

    fn take_child(&self) -> Option<Child> {
        if let Ok(mut guard) = self.active_child.lock() {
            guard.take()
        } else {
            None
        }
    }
}

pub struct OcrJobConfig {
    pub file_path: String,
    pub output_dir: PathBuf,
    pub dpi: u32,
    pub page_offset: i32,
    pub target_pages: String,
    pub batch_size: u32,
    pub no_ocr: bool,
    pub tr_postprocess: bool,
    pub export_webp: bool,
    pub raw_cite_key: String,
    pub raw_topics: String,
    pub selected_format: OutputFormat,
}

#[derive(Clone, Debug)]
struct ParsedPageRecord {
    pdf_page: usize,
    book_page: String,
    page_stem: String,
    rel_md_path: String,
    rel_json_path: String,
    rel_webp_path: Option<String>,
    section_hint: String,
    has_table: bool,
    char_count: usize,
    text: String,
    page_dimensions: Option<Value>,
}

pub fn open_folder_in_finder(folder: &Path) -> Result<(), String> {
    if !folder.exists() {
        fs::create_dir_all(folder)
            .map_err(|e| format!("Klasör oluşturulamadı ({}): {}", folder.display(), e))?;
    }

    #[cfg(target_os = "macos")]
    {
        let status = Command::new("open")
            .arg(folder)
            .status()
            .map_err(|e| format!("Finder açılamadı: {}", e))?;

        if !status.success() {
            return Err(format!(
                "`open` komutu başarısız oldu (çıkış kodu: {:?})",
                status.code()
            ));
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    {
        Err("Finder'da aç özelliği yalnızca macOS üzerinde destekleniyor.".to_string())
    }
}

fn resolve_binary(bin_name: &str) -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(home) = env::var_os("HOME") {
        let home_path = PathBuf::from(home);
        candidates.push(home_path.join(".cargo/bin").join(bin_name));
        candidates.push(home_path.join(".local/bin").join(bin_name));
    }

    candidates.push(PathBuf::from("/opt/homebrew/bin").join(bin_name));
    candidates.push(PathBuf::from("/usr/local/bin").join(bin_name));
    candidates.push(PathBuf::from(bin_name));

    for candidate in candidates {
        if candidate.is_file() {
            return candidate;
        }
    }

    PathBuf::from(bin_name)
}

fn resolve_lit_binary() -> PathBuf {
    resolve_binary("lit")
}

fn resolve_pdftoppm_binary() -> PathBuf {
    resolve_binary("pdftoppm")
}

fn transliterate_turkish(ch: char) -> Option<char> {
    match ch {
        'ç' | 'Ç' => Some('c'),
        'ğ' | 'Ğ' => Some('g'),
        'ı' | 'İ' => Some('i'),
        'ö' | 'Ö' => Some('o'),
        'ş' | 'Ş' => Some('s'),
        'ü' | 'Ü' => Some('u'),
        _ => None,
    }
}

pub fn sanitize_stem(stem: &str) -> String {
    let cleaned: String = stem
        .chars()
        .map(|c| {
            if let Some(mapped) = transliterate_turkish(c) {
                mapped
            } else if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();

    let collapsed = cleaned
        .split('-')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");

    if collapsed.is_empty() {
        "belge".to_string()
    } else {
        collapsed
    }
}

pub fn default_cite_key_from_path(source_file: &Path) -> String {
    let stem = source_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("belge");
    sanitize_stem(stem)
}

fn resolve_cite_key(raw_cite_key: &str, source_file: &Path) -> String {
    let trimmed = raw_cite_key.trim();
    if trimmed.is_empty() {
        default_cite_key_from_path(source_file)
    } else {
        sanitize_stem(trimmed)
    }
}

fn build_page_stem(cite_key: &str, pdf_page: usize, book_page: &str) -> String {
    let book_tag = match book_page.trim().parse::<usize>() {
        Ok(num) => format!("s{:04}", num),
        Err(_) => format!("s-{}", sanitize_stem(book_page)),
    };
    format!("{}-p{:04}-{}", cite_key, pdf_page, book_tag)
}

fn parse_topics(raw_topics: &str) -> Vec<String> {
    let mut result: Vec<String> = Vec::new();
    for item in raw_topics.split(',') {
        let cleaned = item.trim();
        if !cleaned.is_empty() && !result.iter().any(|existing| existing == cleaned) {
            result.push(cleaned.to_string());
        }
    }
    result
}

fn current_utc_date_and_timestamp() -> (String, String) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let days_since_epoch = (secs / 86_400) as i64;
    let time_of_day = secs % 86_400;
    let hour = time_of_day / 3_600;
    let minute = (time_of_day % 3_600) / 60;
    let second = time_of_day % 60;

    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    let date_str = format!("{:04}-{:02}-{:02}", year, m, d);
    let iso_utc = format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, m, d, hour, minute, second
    );
    (date_str, iso_utc)
}

fn yaml_quote(val: &str) -> String {
    let escaped = val
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "");
    format!("\"{}\"", escaped)
}

fn format_yaml_topics(topics: &[String]) -> String {
    if topics.is_empty() {
        return "topics: []".to_string();
    }

    let mut lines = Vec::with_capacity(topics.len() + 1);
    lines.push("topics:".to_string());
    for topic in topics {
        lines.push(format!("  - {}", yaml_quote(topic)));
    }
    lines.join("\n")
}

fn extract_roman_hint(page_text: &str) -> Option<String> {
    let lines: Vec<&str> = page_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    for line in lines.iter().take(3).chain(lines.iter().rev().take(2)) {
        let lower_clean = line
            .trim_matches(|c: char| !c.is_ascii_alphabetic())
            .to_lowercase();
        if !lower_clean.is_empty()
            && lower_clean.len() <= 6
            && lower_clean
                .chars()
                .all(|c| matches!(c, 'i' | 'v' | 'x' | 'l' | 'c'))
        {
            return Some(lower_clean);
        }
    }
    None
}

fn compute_book_page(pdf_page: usize, page_offset: i32, page_text: &str) -> String {
    let calculated = (pdf_page as i64) + (page_offset as i64);
    if calculated > 0 {
        calculated.to_string()
    } else if let Some(roman) = extract_roman_hint(page_text) {
        roman
    } else {
        "frontmatter".to_string()
    }
}

fn extract_section_hint(page_text: &str) -> String {
    for line in page_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(8)
    {
        let stripped = line.trim_start_matches('#').trim();
        if !stripped.is_empty() && stripped.chars().count() <= 90 {
            return stripped.to_string();
        }
    }
    "unlabeled_section".to_string()
}

fn is_markdown_table_line(trimmed: &str) -> bool {
    trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.matches('|').count() >= 2
}

fn is_roman_token(trimmed: &str) -> bool {
    let clean = trimmed
        .trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase();
    !clean.is_empty()
        && clean.len() <= 7
        && clean
            .chars()
            .all(|c| matches!(c, 'i' | 'v' | 'x' | 'l' | 'c' | 'd' | 'm'))
}

fn is_engraving_noise_line(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return false;
    }

    if is_markdown_table_line(trimmed) {
        return false;
    }

    if trimmed.starts_with('#') {
        let heading_body = trimmed.trim_start_matches('#').trim();
        return heading_body.chars().filter(|c| c.is_alphanumeric()).count() < 2;
    }

    let has_replacement_char = trimmed.contains('\u{FFFD}');
    let non_ws: Vec<char> = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if non_ws.is_empty() {
        return true;
    }

    let total_non_ws = non_ws.len();
    let alnum_count = non_ws.iter().filter(|c| c.is_alphanumeric()).count();

    if alnum_count == 0 {
        return true;
    }

    if has_replacement_char {
        return true;
    }

    if total_non_ws == 1 {
        let ch = non_ws[0];
        if ch.is_ascii_digit() || is_roman_token(trimmed) {
            return false;
        }
        return true;
    }

    if total_non_ws <= 4 && trimmed.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }

    if is_roman_token(trimmed) {
        return false;
    }

    let alnum_ratio = (alnum_count as f32) / (total_non_ws as f32);
    if total_non_ws >= 3 && alnum_ratio < 0.50 {
        return true;
    }

    let weird_punct_count = non_ws
        .iter()
        .filter(|c| matches!(c, '>' | '<' | '\\' | '|' | '~' | '^' | '`' | '_' | '='))
        .count();
    if weird_punct_count >= 2 && alnum_ratio < 0.75 {
        return true;
    }

    false
}

fn collapse_internal_spaces(line: &str) -> String {
    if is_markdown_table_line(line) {
        return line.to_string();
    }

    let mut out = String::with_capacity(line.len());
    let mut prev_was_space = false;

    for ch in line.chars() {
        if ch == ' ' || ch == '\t' {
            if !prev_was_space {
                out.push(' ');
                prev_was_space = true;
            }
        } else {
            out.push(ch);
            prev_was_space = false;
        }
    }

    out
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let chars: Vec<char> = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    chars.len() >= 3 && chars.iter().all(|c| matches!(c, '-' | '*' | '_'))
}

fn extract_hyphen_prefix(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim_end();
    let without_hyphen = trimmed.strip_suffix('-')?;
    if without_hyphen.ends_with('-') || without_hyphen.ends_with(char::is_whitespace) {
        return None;
    }

    let mut prefix_start = without_hyphen.len();
    for (idx, ch) in without_hyphen.char_indices().rev() {
        if ch.is_alphabetic() {
            prefix_start = idx;
        } else {
            if ch.is_ascii_digit() {
                return None;
            }
            break;
        }
    }

    let prefix_letters = &without_hyphen[prefix_start..];
    if prefix_letters.chars().count() < 2 {
        return None;
    }

    Some((without_hyphen, prefix_letters))
}

fn extract_leading_word(next_line: &str) -> Option<&str> {
    let mut alpha_end = 0;
    let mut alpha_count = 0;
    for (idx, ch) in next_line.char_indices() {
        if ch.is_alphabetic() {
            alpha_end = idx + ch.len_utf8();
            alpha_count += 1;
        } else {
            break;
        }
    }

    if alpha_count < 2 {
        return None;
    }

    Some(&next_line[..alpha_end])
}

fn merge_hyphenated_lines(mut lines: Vec<String>) -> Vec<String> {
    let mut merged: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;

    while i < lines.len() {
        let mut current = lines[i].clone();

        while i + 1 < lines.len() {
            let cur_trimmed = current.trim();
            if cur_trimmed.is_empty()
                || is_markdown_table_line(cur_trimmed)
                || cur_trimmed.starts_with('#')
                || is_horizontal_rule(cur_trimmed)
            {
                break;
            }

            let Some((without_hyphen, prefix_letters)) = extract_hyphen_prefix(cur_trimmed) else {
                break;
            };

            let next_trimmed = lines[i + 1].trim();
            if next_trimmed.is_empty()
                || is_markdown_table_line(next_trimmed)
                || next_trimmed.starts_with('#')
                || is_horizontal_rule(next_trimmed)
                || next_trimmed.starts_with("- ")
                || next_trimmed.starts_with("* ")
            {
                break;
            }

            let Some(suffix_letters) = extract_leading_word(next_trimmed) else {
                break;
            };

            let next_starts_lower = suffix_letters
                .chars()
                .next()
                .map(|c| c.is_lowercase())
                .unwrap_or(false);
            let both_all_caps = prefix_letters.chars().all(|c| c.is_uppercase())
                && suffix_letters.chars().all(|c| c.is_uppercase());

            if !next_starts_lower && !both_all_caps {
                break;
            }

            match next_trimmed.split_once(char::is_whitespace) {
                Some((first_tok, rest)) => {
                    current = format!("{}{}", without_hyphen, first_tok);
                    let rest_clean = rest.trim_start();
                    if rest_clean.is_empty() {
                        lines.remove(i + 1);
                    } else {
                        lines[i + 1] = rest_clean.to_string();
                    }
                }
                None => {
                    current = format!("{}{}", without_hyphen, next_trimmed);
                    lines.remove(i + 1);
                }
            }
        }

        merged.push(current);
        i += 1;
    }

    merged
}

fn turkish_to_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'İ' => out.push('i'),
            'I' => out.push('ı'),
            'Ç' => out.push('ç'),
            'Ğ' => out.push('ğ'),
            'Ö' => out.push('ö'),
            'Ş' => out.push('ş'),
            'Ü' => out.push('ü'),
            _ => {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

fn turkish_char_to_upper(ch: char) -> char {
    match ch {
        'i' => 'İ',
        'ı' => 'I',
        'ç' => 'Ç',
        'ğ' => 'Ğ',
        'ö' => 'Ö',
        'ş' => 'Ş',
        'ü' => 'Ü',
        _ => ch.to_ascii_uppercase(),
    }
}

fn apply_source_casing(orig: &str, replacement_lower: &str) -> String {
    let alpha_chars: Vec<char> = orig.chars().filter(|c| c.is_alphabetic()).collect();
    let alpha_count = alpha_chars.len();
    let upper_count = alpha_chars.iter().filter(|c| c.is_uppercase()).count();

    if alpha_count >= 2 && upper_count * 2 > alpha_count {
        replacement_lower
            .chars()
            .map(turkish_char_to_upper)
            .collect()
    } else if alpha_chars.first().map(|c| c.is_uppercase()).unwrap_or(false) {
        let mut out = String::with_capacity(replacement_lower.len());
        let mut capitalized = false;
        for ch in replacement_lower.chars() {
            if !capitalized && ch.is_alphabetic() {
                out.push(turkish_char_to_upper(ch));
                capitalized = true;
            } else {
                out.push(ch);
            }
        }
        out
    } else {
        replacement_lower.to_string()
    }
}

fn has_turkish_diacritic(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, 'ç' | 'Ç' | 'ğ' | 'Ğ' | 'ı' | 'İ' | 'ö' | 'Ö' | 'ş' | 'Ş' | 'ü' | 'Ü'))
}

fn is_front_vowel(ch: char) -> bool {
    matches!(ch, 'e' | 'E' | 'i' | 'İ' | 'ö' | 'Ö' | 'ü' | 'Ü')
}

fn is_back_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'A' | 'ı' | 'I' | 'o' | 'O' | 'u' | 'U')
}

fn is_any_vowel(ch: char) -> bool {
    is_front_vowel(ch) || is_back_vowel(ch)
}

fn four_way_vowel_harmony(stem: &str) -> char {
    for ch in stem.chars().rev() {
        if is_any_vowel(ch) {
            return match ch {
                'a' | 'A' | 'ı' | 'I' => 'ı',
                'e' | 'E' | 'i' | 'İ' => 'i',
                'o' | 'O' | 'u' | 'U' => 'u',
                'ö' | 'Ö' | 'ü' | 'Ü' => 'ü',
                _ => 'ı',
            };
        }
    }
    'ı'
}

fn turkish_ocr_lexicon() -> &'static HashMap<&'static str, &'static str> {
    static LEXICON: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    LEXICON.get_or_init(|| {
        let pairs: &[(&str, &str)] = &[
            ("yerıne", "yerine"),
            ("getirmelıydım", "getirmeliydim"),
            ("getirmelı", "getirmeli"),
            ("şehircilıği", "şehirciliği"),
            ("ekonomı", "ekonomi"),
            ("ekonomıye", "ekonomiye"),
            ("ekonomısi", "ekonomisi"),
            ("ekonomık", "ekonomik"),
            ("tarihı", "tarihi"),
            ("tarihıne", "tarihine"),
            ("tarihınde", "tarihinde"),
            ("tasarımi", "tasarımı"),
            ("iktihas", "iktibas"),
            ("kitahı", "kitabı"),
            ("kitahın", "kitabın"),
            ("kitahında", "kitabında"),
            ("çalmarak", "çalınarak"),
            ("yapılmasma", "yapılmasına"),
            ("olmasma", "olmasına"),
            ("bulunmasma", "bulunmasına"),
            ("kurulmasma", "kurulmasına"),
            ("açılmasma", "açılmasına"),
            ("kapsammda", "kapsamında"),
            ("arasmda", "arasında"),
            ("yanmda", "yanında"),
            ("hakkmda", "hakkında"),
            ("altmda", "altında"),
            ("yakınmda", "yakınında"),
            ("batısmda", "batısında"),
            ("doğusmda", "doğusunda"),
            ("kuzeyınde", "kuzeyinde"),
            ("güneyınde", "güneyinde"),
            ("dönemınde", "döneminde"),
            ("dönemınden", "döneminden"),
            ("kentlerın", "kentlerin"),
            ("kentlerı", "kentleri"),
            ("kentlerıne", "kentlerine"),
            ("kentlerınde", "kentlerinde"),
            ("yerleşimın", "yerleşimin"),
            ("yerleşimı", "yerleşimi"),
            ("yerleşimlerın", "yerleşimlerin"),
            ("yerleşimlerı", "yerleşimleri"),
            ("bölgenın", "bölgenin"),
            ("bölgeyİ", "bölgeyi"),
            ("bölgeyı", "bölgeyi"),
            ("yüzyılm", "yüzyılın"),
            ("yüzyılda", "yüzyılda"),
            ("yüzyilda", "yüzyılda"),
            ("yuzyil", "yüzyıl"),
            ("yuzyilda", "yüzyılda"),
            ("yuzyılda", "yüzyılda"),
            ("yuzyilin", "yüzyılın"),
            ("yüzyilin", "yüzyılın"),
            ("yuzyılın", "yüzyılın"),
            ("kazılarm", "kazıların"),
            ("yapılarm", "yapıların"),
            ("mezarlarm", "mezarların"),
            ("yazıtlarm", "yazıtların"),
            ("sikkelerın", "sikkelerin"),
            ("sikkelerı", "sikkeleri"),
            ("tanrılarm", "tanrıların"),
            ("insanlarm", "insanların"),
            ("araştırmalarm", "araştırmaların"),
            ("kalıntılarm", "kalıntıların"),
            ("buluntularm", "buluntuların"),
            ("kaynaklarm", "kaynakların"),
            ("sütunlarm", "sütunların"),
            ("duvarlarm", "duvarların"),
            ("tapınaklarm", "tapınakların"),
            ("tiyatrolarm", "tiyatroların"),
            ("lahitlerın", "lahitlerin"),
            ("heykellerın", "heykellerin"),
            ("kiliselerın", "kiliselerin"),
            ("kalmtı", "kalıntı"),
            ("kalmtılar", "kalıntılar"),
            ("kalmtıları", "kalıntıları"),
            ("tapmağı", "tapınağı"),
            ("tapmağın", "tapınağın"),
            ("tapmağında", "tapınağında"),
            ("cografya", "coğrafya"),
            ("cografı", "coğrafi"),
            ("cografi", "coğrafi"),
            ("arkeolojık", "arkeolojik"),
            ("epigrafık", "epigrafik"),
            ("topografık", "topografik"),
            ("cagdas", "çağdaş"),
            ("cağdaş", "çağdaş"),
            ("çağdas", "çağdaş"),
            ("dagi", "dağı"),
            ("bogaz", "boğaz"),
            ("bogazı", "boğazı"),
            ("doga", "doğa"),
            ("dogal", "doğal"),
            ("dogu", "doğu"),
            ("dogusunda", "doğusunda"),
            ("batisinda", "batısında"),
            ("guney", "güney"),
            ("guneyinde", "güneyinde"),
            ("bolge", "bölge"),
            ("bolgesi", "bölgesi"),
            ("bolgesinde", "bölgesinde"),
            ("yerlesim", "yerleşim"),
            ("yerlesimi", "yerleşimi"),
            ("yerlesimler", "yerleşimler"),
            ("yerlesimleri", "yerleşimleri"),
            ("sehir", "şehir"),
            ("sehri", "şehri"),
            ("sehrin", "şehrin"),
            ("kultur", "kültür"),
            ("kulturu", "kültürü"),
            ("kulturuyle", "kültürüyle"),
            ("arastirma", "araştırma"),
            ("arastirmalari", "araştırmaları"),
            ("arastırmaları", "araştırmaları"),
            ("araştirmaları", "araştırmaları"),
            ("kazilari", "kazıları"),
            ("kalintilari", "kalıntıları"),
            ("yazitlari", "yazıtları"),
            ("mezarlari", "mezarları"),
            ("tapinagi", "tapınağı"),
            ("agorasi", "agorası"),
            ("akropolu", "akropolü"),
            ("nekropolu", "nekropolü"),
            ("limani", "limanı"),
            ("surlari", "surları"),
            ("donemi", "dönemi"),
            ("doneminde", "döneminde"),
            ("cagi", "çağı"),
            ("caginda", "çağında"),
            ("imparatorlugu", "imparatorluğu"),
            ("birligi", "birliği"),
            ("birliginin", "birliğinin"),
            ("ozgun", "özgün"),
            ("ozel", "özel"),
            ("onemli", "önemli"),
            ("buyuk", "büyük"),
            ("kucuk", "küçük"),
            ("gunumuz", "günümüz"),
            ("gunumuzde", "günümüzde"),
            ("cevresi", "çevresi"),
            ("cevresinde", "çevresinde"),
            ("icinde", "içinde"),
            ("disinda", "dışında"),
            ("uzerinde", "üzerinde"),
            ("altinda", "altında"),
            ("arasinda", "arasında"),
            ("yaninda", "yanında"),
            ("hakkinda", "hakkında"),
            ("sonuc", "sonuç"),
            ("ornegin", "örneğin"),
            ("ayrica", "ayrıca"),
            ("ozellikle", "özellikle"),
            ("yaklasik", "yaklaşık"),
            ("bircok", "birçok"),
            ("hicbir", "hiçbir"),
            ("oldugu", "olduğu"),
            ("oldugunu", "olduğunu"),
            ("bulundugu", "bulunduğu"),
            ("bulundugunu", "bulunduğunu"),
            ("gorulmektedir", "görülmektedir"),
            ("anlasilmaktadir", "anlaşılmaktadır"),
        ];

        let mut map = HashMap::with_capacity(pairs.len());
        for &(bad, good) in pairs {
            map.insert(bad, good);
        }
        map
    })
}

fn looks_like_url_or_email(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    lower.contains("://")
        || lower.starts_with("www.")
        || lower.contains('@')
        || lower.ends_with(".tr")
        || lower.ends_with(".com")
        || lower.ends_with(".org")
        || lower.ends_with(".net")
        || lower.ends_with(".edu")
}

fn repair_digit_and_slash_in_word(token: &str) -> String {
    let chars: Vec<char> = token.chars().collect();
    let alpha_count = chars.iter().filter(|c| c.is_alphabetic()).count();
    let digit_count = chars.iter().filter(|c| c.is_ascii_digit()).count();
    let upper_count = chars.iter().filter(|c| c.is_uppercase()).count();

    let mut out = String::with_capacity(token.len());

    for (idx, &ch) in chars.iter().enumerate() {
        let prev_alpha = idx > 0 && chars[idx - 1].is_alphabetic();
        let next_alpha = idx + 1 < chars.len() && chars[idx + 1].is_alphabetic();

        if ch == '/' && prev_alpha && next_alpha {
            let replacement_l = if alpha_count >= 2 && upper_count * 2 > alpha_count {
                'L'
            } else {
                'l'
            };
            out.push(replacement_l);
            continue;
        }

        if ch == '1'
            && digit_count == 1
            && alpha_count >= 2
            && ((prev_alpha && next_alpha) || (prev_alpha && idx + 1 == chars.len()))
        {
            let nearest_vowel = chars[..idx]
                .iter()
                .rev()
                .chain(chars[idx + 1..].iter())
                .copied()
                .find(|&c| is_any_vowel(c));

            let is_all_caps = upper_count * 2 > alpha_count;
            let is_front = nearest_vowel.map(is_front_vowel).unwrap_or(false);

            let rep = match (is_all_caps, is_front) {
                (true, true) => 'İ',
                (true, false) => 'I',
                (false, true) => 'i',
                (false, false) => 'ı',
            };
            out.push(rep);
            continue;
        }

        if ch == 'l'
            && alpha_count >= 4
            && upper_count >= alpha_count - 1
            && prev_alpha
            && next_alpha
            && chars[idx - 1].is_uppercase()
            && chars[idx + 1].is_uppercase()
        {
            let nearest_vowel = chars[..idx]
                .iter()
                .rev()
                .chain(chars[idx + 1..].iter())
                .copied()
                .find(|&c| is_any_vowel(c));

            let rep = if nearest_vowel.map(is_front_vowel).unwrap_or(false) {
                'İ'
            } else {
                'I'
            };
            out.push(rep);
            continue;
        }

        out.push(ch);
    }

    out
}

fn repair_apostrophe_genitive(token: &str) -> Option<String> {
    let (stem, suffix) = token.split_once('\'')?;
    let stem_alpha: Vec<char> = stem.chars().filter(|c| c.is_alphabetic()).collect();
    if stem_alpha.len() < 2
        || !stem_alpha.first().map(|c| c.is_uppercase()).unwrap_or(false)
    {
        return None;
    }

    let suffix_lower = turkish_to_lower(suffix);
    if suffix_lower == "nm" {
        let v = four_way_vowel_harmony(stem);
        let fixed_suffix = if suffix.chars().all(|c| c.is_uppercase()) {
            format!("N{}N", turkish_char_to_upper(v))
        } else {
            format!("n{}n", v)
        };
        return Some(format!("{}'{}", stem, fixed_suffix));
    }

    if suffix_lower == "m" {
        let v = four_way_vowel_harmony(stem);
        let fixed_suffix = if suffix.chars().all(|c| c.is_uppercase()) {
            format!("{}N", turkish_char_to_upper(v))
        } else {
            format!("{}n", v)
        };
        return Some(format!("{}'{}", stem, fixed_suffix));
    }

    None
}

fn apply_turkish_phonotactic_rules(lower_word: &str) -> String {
    if !has_turkish_diacritic(lower_word) {
        return lower_word.to_string();
    }

    let mut w = lower_word
        .replace("ıye", "iye")
        .replace("ıyi", "iyi")
        .replace("elıyd", "eliyd")
        .replace("melıy", "meliy")
        .replace("ebilır", "ebilir")
        .replace("abilır", "abilir")
        .replace("cilıği", "ciliği")
        .replace("ciliğı", "ciliği");

    for (bad_end, good_end) in [
        ("rımi", "rımı"),
        ("lımi", "lımı"),
        ("sımi", "sımı"),
        ("tımi", "tımı"),
        ("nımi", "nımı"),
    ] {
        if let Some(stem) = w.strip_suffix(bad_end) {
            w = format!("{}{}", stem, good_end);
            break;
        }
    }

    w
}

fn fix_turkish_core_token(core: &str) -> String {
    if core.is_empty() || looks_like_url_or_email(core) || is_roman_token(core) {
        return core.to_string();
    }

    let step1 = repair_digit_and_slash_in_word(core);

    if let Some(fixed_genitive) = repair_apostrophe_genitive(&step1) {
        return fixed_genitive;
    }

    let lower = turkish_to_lower(&step1);
    if let Some(&lex_fixed) = turkish_ocr_lexicon().get(lower.as_str()) {
        return apply_source_casing(&step1, lex_fixed);
    }

    let phonotactic_fixed = apply_turkish_phonotactic_rules(&lower);
    if phonotactic_fixed != lower {
        return apply_source_casing(&step1, &phonotactic_fixed);
    }

    step1
}

fn attach_detached_apostrophes(line: &str) -> String {
    const SUFFIXES: &[&str] = &[
        "nın", "nin", "nun", "nün", "dan", "den", "tan", "ten", "yla", "yle", "da", "de", "ta",
        "te", "ın", "in", "un", "ün", "ya", "ye", "yı", "yi", "yu", "yü", "la", "le", "a", "e",
        "ı", "i", "u", "ü",
    ];

    let mut result = line.to_string();
    for &suf in SUFFIXES {
        let pattern = format!(" '{}", suf);
        let mut search_from = 0;
        while let Some(rel_idx) = result[search_from..].find(&pattern) {
            let abs_idx = search_from + rel_idx;
            let after_idx = abs_idx + pattern.len();
            let prev_is_alpha = result[..abs_idx]
                .chars()
                .next_back()
                .map(|c| c.is_alphabetic())
                .unwrap_or(false);
            let next_is_boundary = result[after_idx..]
                .chars()
                .next()
                .map(|c| !c.is_alphabetic())
                .unwrap_or(true);

            if prev_is_alpha && next_is_boundary {
                result.replace_range(abs_idx..abs_idx + 1, "");
                search_from = after_idx.saturating_sub(1);
            } else {
                search_from = after_idx;
            }
        }
    }
    result
}

fn fix_turkish_ocr_line(line: &str) -> String {
    if is_markdown_table_line(line) && line.contains("---") {
        return line.to_string();
    }

    let line_fixed_apostrophe = attach_detached_apostrophes(line);
    let mut out = String::with_capacity(line_fixed_apostrophe.len());
    let mut current_word = String::new();

    for ch in line_fixed_apostrophe.chars() {
        if ch.is_whitespace() {
            if !current_word.is_empty() {
                out.push_str(&fix_wrapped_word(&current_word));
                current_word.clear();
            }
            out.push(ch);
        } else {
            current_word.push(ch);
        }
    }

    if !current_word.is_empty() {
        out.push_str(&fix_wrapped_word(&current_word));
    }

    out
}

fn fix_wrapped_word(word: &str) -> String {
    if looks_like_url_or_email(word) {
        return word.to_string();
    }

    let mut start_byte = 0;
    for (idx, ch) in word.char_indices() {
        if ch.is_alphanumeric() {
            start_byte = idx;
            break;
        }
        start_byte = idx + ch.len_utf8();
    }

    if start_byte >= word.len() {
        return word.to_string();
    }

    let mut end_byte = start_byte;
    for (idx, ch) in word[start_byte..].char_indices() {
        if ch.is_alphanumeric() || ch == '\'' || ch == '/' {
            end_byte = start_byte + idx + ch.len_utf8();
        }
    }

    let leading = &word[..start_byte];
    let core = &word[start_byte..end_byte];
    let trailing = &word[end_byte..];

    let fixed_core = fix_turkish_core_token(core);
    format!("{}{}{}", leading, fixed_core, trailing)
}

fn clean_ocr_page_text(raw: &str, tr_postprocess: bool) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut cleaned_lines: Vec<String> = Vec::new();
    let mut prev_blank = true;

    for raw_line in normalized.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !prev_blank {
                cleaned_lines.push(String::new());
                prev_blank = true;
            }
            continue;
        }

        if is_engraving_noise_line(trimmed) {
            continue;
        }

        let no_ctrl: String = trimmed
            .chars()
            .filter(|&c| c != '\u{FFFD}' && (!c.is_control() || c == '\t'))
            .collect();
        let line_clean = collapse_internal_spaces(no_ctrl.trim());

        if line_clean.is_empty() || is_engraving_noise_line(&line_clean) {
            continue;
        }

        cleaned_lines.push(line_clean);
        prev_blank = false;
    }

    while cleaned_lines.last().map(|s| s.is_empty()).unwrap_or(false) {
        cleaned_lines.pop();
    }

    if !tr_postprocess {
        return cleaned_lines.join("\n");
    }

    let dehyphenated = merge_hyphenated_lines(cleaned_lines);
    let corrected: Vec<String> = dehyphenated
        .into_iter()
        .map(|line| fix_turkish_ocr_line(&line))
        .collect();

    corrected.join("\n")
}

fn is_pdf_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("pdf"))
        .unwrap_or(false)
}

pub fn detect_total_pdf_pages(path: &Path) -> Option<usize> {
    if !is_pdf_file(path) {
        return Some(1);
    }

    if let Ok(out) = Command::new("pdfinfo").arg(path).output() {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            for line in stdout.lines() {
                if let Some(rest) = line.strip_prefix("Pages:") {
                    if let Ok(n) = rest.trim().parse::<usize>() {
                        if n > 0 {
                            return Some(n);
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("mdls")
            .arg("-raw")
            .arg("-name")
            .arg("kMDItemNumberOfPages")
            .arg(path)
            .output()
        {
            if out.status.success() {
                let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if let Ok(n) = raw.parse::<usize>() {
                    if n > 0 {
                        return Some(n);
                    }
                }
            }
        }
    }

    None
}

fn render_page_to_webp(
    source_file: &Path,
    is_pdf: bool,
    pdf_page: usize,
    dpi: u32,
    dest_webp: &Path,
) -> Result<(), String> {
    if let Some(parent) = dest_webp.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("WebP klasörü oluşturulamadı ({}): {}", parent.display(), e))?;
    }

    if !is_pdf {
        let img = image::open(source_file)
            .map_err(|e| format!("Görsel açılamadı ({}): {}", source_file.display(), e))?;
        img.save_with_format(dest_webp, image::ImageFormat::WebP)
            .map_err(|e| format!("WebP kaydedilemedi ({}): {}", dest_webp.display(), e))?;
        return Ok(());
    }

    let pdftoppm_bin = resolve_pdftoppm_binary();
    let pid = std::process::id();
    let tmp_prefix = env::temp_dir().join(format!("lykia_ocr_{}_p{}", pid, pdf_page));
    let tmp_png = env::temp_dir().join(format!("lykia_ocr_{}_p{}.png", pid, pdf_page));
    let _ = fs::remove_file(&tmp_png);

    let dpi_str = dpi.to_string();
    let page_str = pdf_page.to_string();

    let output = Command::new(&pdftoppm_bin)
        .arg("-png")
        .arg("-singlefile")
        .arg("-r")
        .arg(&dpi_str)
        .arg("-f")
        .arg(&page_str)
        .arg("-l")
        .arg(&page_str)
        .arg(source_file)
        .arg(&tmp_prefix)
        .output()
        .map_err(|e| {
            format!(
                "`pdftoppm` çalıştırılamadı ({}): {}",
                pdftoppm_bin.display(),
                e
            )
        })?;

    if !output.status.success() {
        let _ = fs::remove_file(&tmp_png);
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "`pdftoppm` sayfa {} hatası: {}",
            pdf_page, stderr
        ));
    }

    let conv_res = (|| -> Result<(), String> {
        let img = image::open(&tmp_png)
            .map_err(|e| format!("Geçici PNG okunamadı ({}): {}", tmp_png.display(), e))?;
        img.save_with_format(dest_webp, image::ImageFormat::WebP)
            .map_err(|e| format!("WebP kaydedilemedi ({}): {}", dest_webp.display(), e))?;
        Ok(())
    })();

    let _ = fs::remove_file(&tmp_png);
    conv_res
}

fn parse_target_page_list(spec: &str, total_pages: Option<usize>) -> Result<Vec<usize>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
        return match total_pages {
            Some(total) => Ok((1..=total).collect()),
            None => Ok((1..=1000).collect()),
        };
    }

    let mut pages: Vec<usize> = Vec::new();
    for token in trimmed.split(',') {
        let part = token.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = part.split_once('-') {
            let start = start_s
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("Geçersiz sayfa başlangıcı: '{}'", part))?;
            if start == 0 {
                return Err("Sayfa numaraları 1'den başlamalıdır.".to_string());
            }
            let end = if end_s.trim().is_empty() {
                total_pages.ok_or_else(|| {
                    format!(
                        "Toplam sayfa sayısı otomatik okunamadı; '{}' yerine bitiş sayfasını da yazın (ör. {}-50).",
                        part, start
                    )
                })?
            } else {
                end_s
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("Geçersiz sayfa bitişi: '{}'", part))?
            };

            if end < start {
                return Err(format!("Bitiş sayfası başlangıçtan küçük olamaz: '{}'", part));
            }
            let capped_end = match total_pages {
                Some(t) if end > t => t,
                _ => end,
            };
            for p in start..=capped_end {
                if !pages.contains(&p) {
                    pages.push(p);
                }
            }
        } else {
            let p = part
                .parse::<usize>()
                .map_err(|_| format!("Geçersiz sayfa numarası: '{}'", part))?;
            if p == 0 {
                return Err("Sayfa numaraları 1'den başlamalıdır.".to_string());
            }
            if let Some(t) = total_pages {
                if p > t {
                    continue;
                }
            }
            if !pages.contains(&p) {
                pages.push(p);
            }
        }
    }

    if pages.is_empty() {
        return Err("İşlenecek geçerli sayfa bulunamadı.".to_string());
    }

    pages.sort_unstable();
    Ok(pages)
}

fn format_page_ranges(pages: &[usize]) -> String {
    if pages.is_empty() {
        return String::new();
    }
    let mut parts: Vec<String> = Vec::new();
    let mut start = pages[0];
    let mut prev = pages[0];

    for &p in &pages[1..] {
        if p == prev + 1 {
            prev = p;
        } else {
            if start == prev {
                parts.push(start.to_string());
            } else {
                parts.push(format!("{}-{}", start, prev));
            }
            start = p;
            prev = p;
        }
    }

    if start == prev {
        parts.push(start.to_string());
    } else {
        parts.push(format!("{}-{}", start, prev));
    }

    parts.join(",")
}

fn reconstruct_text_from_items(items: &[Value]) -> String {
    #[derive(Clone)]
    struct ItemBox {
        x: f64,
        y: f64,
        text: String,
    }

    let mut boxes: Vec<ItemBox> = Vec::new();
    for item in items {
        let text = item
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if text.is_empty() {
            continue;
        }
        let x = item.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let y = item.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
        boxes.push(ItemBox {
            x,
            y,
            text: text.to_string(),
        });
    }

    if boxes.is_empty() {
        return String::new();
    }

    boxes.sort_by(|a, b| {
        if (a.y - b.y).abs() <= 5.0 {
            a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal)
        } else {
            a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal)
        }
    });

    let mut lines: Vec<String> = Vec::new();
    let mut current_line = String::new();
    let mut current_y = boxes[0].y;

    for b in boxes {
        if (b.y - current_y).abs() <= 5.0 {
            if !current_line.is_empty() {
                current_line.push(' ');
            }
            current_line.push_str(&b.text);
        } else {
            lines.push(current_line);
            current_line = b.text;
            current_y = b.y;
        }
    }

    if !current_line.is_empty() {
        lines.push(current_line);
    }

    lines.join("\n")
}

fn extract_text_from_page_json(page_val: &Value) -> String {
    for key in ["markdown", "text", "content"] {
        if let Some(s) = page_val.get(key).and_then(|v| v.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }

    for key in ["textItems", "text_items", "items", "blocks"] {
        if let Some(arr) = page_val.get(key).and_then(|v| v.as_array()) {
            let reconstructed = reconstruct_text_from_items(arr);
            if !reconstructed.trim().is_empty() {
                return reconstructed;
            }
        }
    }

    String::new()
}

fn extract_page_dimensions(page_val: &Value) -> Option<Value> {
    let width = page_val.get("width").cloned();
    let height = page_val.get("height").cloned();
    if width.is_some() || height.is_some() {
        let mut dims = Map::new();
        if let Some(w) = width {
            dims.insert("width".to_string(), w);
        }
        if let Some(h) = height {
            dims.insert("height".to_string(), h);
        }
        Some(Value::Object(dims))
    } else {
        None
    }
}

fn extract_page_number_from_json(page_val: &Value, fallback_page: usize) -> usize {
    for key in ["pageNum", "page_num", "pageNumber", "page_number", "page"] {
        if let Some(n) = page_val.get(key).and_then(|v| v.as_u64()) {
            if n > 0 {
                return n as usize;
            }
        }
    }
    if let Some(idx) = page_val.get("index").and_then(|v| v.as_u64()) {
        return (idx as usize) + 1;
    }
    fallback_page
}

fn build_record_from_text(
    cite_key: &str,
    pdf_page: usize,
    raw_text: &str,
    page_offset: i32,
    tr_postprocess: bool,
    page_dimensions: Option<Value>,
) -> ParsedPageRecord {
    let text = clean_ocr_page_text(raw_text, tr_postprocess);
    let book_page = compute_book_page(pdf_page, page_offset, &text);
    let page_stem = build_page_stem(cite_key, pdf_page, &book_page);
    let rel_md_path = format!("md/{}.md", page_stem);
    let rel_json_path = format!("json/{}.json", page_stem);
    let section_hint = extract_section_hint(&text);
    let has_table = text.contains('|') && text.contains("---");
    let char_count = text.chars().count();

    ParsedPageRecord {
        pdf_page,
        book_page,
        page_stem,
        rel_md_path,
        rel_json_path,
        rel_webp_path: None,
        section_hint,
        has_table,
        char_count,
        text,
        page_dimensions,
    }
}

fn parse_lit_json_batch(
    raw_stdout: &str,
    cite_key: &str,
    expected_pages: &[usize],
    page_offset: i32,
    tr_postprocess: bool,
) -> Vec<ParsedPageRecord> {
    let trimmed = raw_stdout.trim().trim_start_matches('\u{feff}');
    if let Ok(root) = serde_json::from_str::<Value>(trimmed) {
        if let Some(pages_arr) = root.get("pages").and_then(|v| v.as_array()) {
            let mut records = Vec::with_capacity(pages_arr.len());
            for (idx, page_val) in pages_arr.iter().enumerate() {
                let fallback_num = expected_pages.get(idx).copied().unwrap_or(idx + 1);
                let pdf_page = extract_page_number_from_json(page_val, fallback_num);
                let raw_text = extract_text_from_page_json(page_val);
                let page_dimensions = extract_page_dimensions(page_val);

                records.push(build_record_from_text(
                    cite_key,
                    pdf_page,
                    &raw_text,
                    page_offset,
                    tr_postprocess,
                    page_dimensions,
                ));
            }
            if !records.is_empty() {
                return records;
            }
        }
    }

    let fallback_page = expected_pages.first().copied().unwrap_or(1);
    vec![build_record_from_text(
        cite_key,
        fallback_page,
        trimmed,
        page_offset,
        tr_postprocess,
        None,
    )]
}

fn run_lit_batch_cancellable(
    lit_bin: &Path,
    file_path: &str,
    dpi: u32,
    no_ocr: bool,
    target_pages_arg: Option<&str>,
    cancel_handle: &OcrCancelHandle,
) -> Result<String, String> {
    if cancel_handle.is_cancelled() {
        return Err("İşlem kullanıcı tarafından iptal edildi.".to_string());
    }

    let dpi_str = dpi.to_string();
    let mut cmd = Command::new(lit_bin);
    cmd.arg("parse")
        .arg(file_path)
        .arg("--dpi")
        .arg(&dpi_str)
        .arg("--format")
        .arg("json")
        .arg("--max-pages")
        .arg("2000");

    if no_ocr {
        cmd.arg("--no-ocr");
    }
    if let Some(tp) = target_pages_arg {
        if !tp.is_empty() {
            cmd.arg("--target-pages").arg(tp);
        }
    }

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "`lit` çalıştırılamadı ({}): {}. `lit` CLI'ın kurulu ve `ocria-nano` modelinin indirilmiş olduğundan emin olun.",
            lit_bin.display(),
            e
        )
    })?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let stdout_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut out) = stdout_pipe {
            let _ = out.read_to_end(&mut buf);
        }
        buf
    });

    let stderr_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut err) = stderr_pipe {
            let _ = err.read_to_end(&mut buf);
        }
        buf
    });

    cancel_handle.set_child(child);

    let status = loop {
        if cancel_handle.is_cancelled() {
            if let Some(mut ch) = cancel_handle.take_child() {
                let _ = ch.kill();
                let _ = ch.wait();
            }
            return Err("İşlem kullanıcı tarafından iptal edildi.".to_string());
        }

        let maybe_status = {
            if let Ok(mut guard) = cancel_handle.active_child.lock() {
                if let Some(ch) = guard.as_mut() {
                    ch.try_wait()
                        .map_err(|e| format!("`lit` süreç durumu okunamadı: {}", e))?
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some(st) = maybe_status {
            let _ = cancel_handle.take_child();
            break st;
        }

        thread::sleep(Duration::from_millis(80));
    };

    let stdout_bytes = stdout_thread.join().unwrap_or_default();
    let stderr_bytes = stderr_thread.join().unwrap_or_default();

    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        let stdout = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
        let detail = if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("Çıkış kodu: {:?}", status.code())
        };
        return Err(format!("`lit parse` başarısız: {}", detail));
    }

    Ok(String::from_utf8_lossy(&stdout_bytes).to_string())
}

fn render_single_page_markdown(
    source_file: &Path,
    dpi: u32,
    page_offset: i32,
    cite_key: &str,
    topics: &[String],
    date_str: &str,
    timestamp_utc: &str,
    rec: &ParsedPageRecord,
) -> String {
    let file_name = source_file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("belge");
    let source_id = default_cite_key_from_path(source_file);
    let yaml_topics_block = format_yaml_topics(topics);
    let webp_yaml_line = match &rec.rel_webp_path {
        Some(rel_w) => format!("image_ref: {}\n", yaml_quote(&format!("../{}", rel_w))),
        None => String::new(),
    };

    let mut out = String::new();
    out.push_str(&format!(
        "---\ncite_key: {}\nsource_id: {}\nsource_file: {}\n{}\npdf_page: {}\nbook_page: {}\npage_offset: {}\ndpi: {}\nsection_hint: {}\nhas_table: {}\nchar_count: {}\n{}date: {}\ntimestamp_utc: {}\nengine: \"ocria-nano\"\n---\n\n",
        yaml_quote(cite_key),
        yaml_quote(&source_id),
        yaml_quote(file_name),
        yaml_topics_block,
        rec.pdf_page,
        yaml_quote(&rec.book_page),
        page_offset,
        dpi,
        yaml_quote(&rec.section_hint),
        rec.has_table,
        rec.char_count,
        webp_yaml_line,
        yaml_quote(date_str),
        yaml_quote(timestamp_utc),
    ));

    out.push_str(&format!(
        "**Cite Key:** `{}` | **Taranan Sayfa (PDF):** `{}` | **Kitap Sayfası:** `{}` (Ofset: `{}`)\n\n",
        cite_key, rec.pdf_page, rec.book_page, page_offset
    ));

    if rec.text.trim().is_empty() {
        out.push_str("*(Bu taranan sayfada metin bulunamadı veya boş sayfa.)*\n");
    } else {
        out.push_str(rec.text.trim());
        out.push('\n');
    }

    out
}

fn build_page_json_object(
    source_file: &Path,
    dpi: u32,
    page_offset: i32,
    cite_key: &str,
    topics: &[String],
    date_str: &str,
    timestamp_utc: &str,
    rec: &ParsedPageRecord,
) -> Value {
    let file_name = source_file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("belge");
    let source_id = default_cite_key_from_path(source_file);

    let mut page_obj = Map::new();
    page_obj.insert("cite_key".to_string(), json!(cite_key));
    page_obj.insert("source_id".to_string(), json!(source_id));
    page_obj.insert("source_file".to_string(), json!(file_name));
    page_obj.insert("pdf_page".to_string(), json!(rec.pdf_page));
    page_obj.insert("book_page".to_string(), json!(rec.book_page));
    page_obj.insert("page_offset".to_string(), json!(page_offset));
    page_obj.insert("dpi".to_string(), json!(dpi));
    page_obj.insert("topics".to_string(), json!(topics));
    page_obj.insert("section_hint".to_string(), json!(rec.section_hint));
    page_obj.insert("has_table".to_string(), json!(rec.has_table));
    page_obj.insert("char_count".to_string(), json!(rec.char_count));
    if let Some(ref dims) = rec.page_dimensions {
        page_obj.insert("page_dimensions".to_string(), dims.clone());
    }
    page_obj.insert(
        "files".to_string(),
        json!({
            "md": rec.rel_md_path,
            "json": rec.rel_json_path,
            "webp": rec.rel_webp_path,
        }),
    );
    page_obj.insert("date".to_string(), json!(date_str));
    page_obj.insert("timestamp_utc".to_string(), json!(timestamp_utc));
    page_obj.insert("engine".to_string(), json!("ocria-nano"));
    page_obj.insert("text".to_string(), json!(rec.text));

    Value::Object(page_obj)
}

fn write_single_page_artifacts(
    source_dir: &Path,
    source_file: &Path,
    dpi: u32,
    page_offset: i32,
    cite_key: &str,
    topics: &[String],
    rec: &ParsedPageRecord,
) -> Result<(), String> {
    let (date_str, timestamp_utc) = current_utc_date_and_timestamp();

    let single_md_path = source_dir.join(&rec.rel_md_path);
    if let Some(parent) = single_md_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Sayfa MD klasörü oluşturulamadı ({}): {}", parent.display(), e))?;
    }
    let single_md = render_single_page_markdown(
        source_file,
        dpi,
        page_offset,
        cite_key,
        topics,
        &date_str,
        &timestamp_utc,
        rec,
    );
    fs::write(&single_md_path, &single_md)
        .map_err(|e| format!("Sayfa MD yazılamadı ({}): {}", single_md_path.display(), e))?;

    let single_json_path = source_dir.join(&rec.rel_json_path);
    if let Some(parent) = single_json_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Sayfa JSON klasörü oluşturulamadı ({}): {}",
                parent.display(),
                e
            )
        })?;
    }
    let single_json_val = build_page_json_object(
        source_file,
        dpi,
        page_offset,
        cite_key,
        topics,
        &date_str,
        &timestamp_utc,
        rec,
    );
    let single_json_str =
        serde_json::to_string_pretty(&single_json_val).unwrap_or_else(|_| "{}".to_string());
    fs::write(&single_json_path, &single_json_str).map_err(|e| {
        format!(
            "Sayfa JSON yazılamadı ({}): {}",
            single_json_path.display(),
            e
        )
    })?;

    Ok(())
}

fn render_notebooklm_markdown(
    source_file: &Path,
    dpi: u32,
    page_offset: i32,
    cite_key: &str,
    topics: &[String],
    total_doc_pages: Option<usize>,
    records: &[ParsedPageRecord],
) -> String {
    let file_name = source_file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("belge");
    let source_id = default_cite_key_from_path(source_file);
    let source_path_str = source_file.display().to_string();
    let (date_str, timestamp_utc) = current_utc_date_and_timestamp();
    let yaml_topics_block = format_yaml_topics(topics);
    let topics_inline = if topics.is_empty() {
        "none".to_string()
    } else {
        topics.join(", ")
    };
    let total_pages_val = total_doc_pages.unwrap_or(records.len());

    let mut out = String::new();
    out.push_str(&format!(
        "---\ncite_key: {}\nsource_id: {}\nsource_file: {}\nsource_path: {}\n{}\ndpi: {}\npage_offset: {}\ndate: {}\ntimestamp_utc: {}\nengine: \"ocria-nano\"\ntotal_pdf_pages: {}\nprocessed_pages: {}\nnotebooklm_ready: true\n---\n\n",
        yaml_quote(cite_key),
        yaml_quote(&source_id),
        yaml_quote(file_name),
        yaml_quote(&source_path_str),
        yaml_topics_block,
        dpi,
        page_offset,
        yaml_quote(&date_str),
        yaml_quote(&timestamp_utc),
        total_pages_val,
        records.len()
    ));

    for rec in records {
        let webp_attr = rec
            .rel_webp_path
            .as_deref()
            .unwrap_or("none")
            .replace('"', "'");

        out.push_str(&format!(
            "<<<PAGE_START cite_key=\"{}\" source_id=\"{}\" pdf_page=\"{}\" book_page=\"{}\" page_offset=\"{}\" topics=\"{}\" section_hint=\"{}\" has_table=\"{}\" char_count=\"{}\" webp=\"{}\" >>>\n",
            cite_key.replace('"', "'"),
            source_id,
            rec.pdf_page,
            rec.book_page,
            page_offset,
            topics_inline.replace('"', "'"),
            rec.section_hint.replace('"', "'"),
            rec.has_table,
            rec.char_count,
            webp_attr
        ));
        out.push_str(&format!(
            "**Cite Key:** `{}` | **Kaynak:** `{}` | **Taranan Sayfa (PDF):** `{}` | **Kitap Sayfası:** `{}` (Ofset: `{}`)\n\n",
            cite_key, source_id, rec.pdf_page, rec.book_page, page_offset
        ));

        if rec.text.trim().is_empty() {
            out.push_str("*(Bu taranan sayfada metin bulunamadı veya boş sayfa.)*\n");
        } else {
            out.push_str(rec.text.trim());
            out.push('\n');
        }

        out.push_str(&format!(
            "\n<<<PAGE_END cite_key=\"{}\" source_id=\"{}\" pdf_page=\"{}\" book_page=\"{}\" >>>\n\n",
            cite_key.replace('"', "'"),
            source_id,
            rec.pdf_page,
            rec.book_page
        ));
    }

    out
}

fn render_enriched_json(
    source_file: &Path,
    dpi: u32,
    page_offset: i32,
    cite_key: &str,
    topics: &[String],
    total_doc_pages: Option<usize>,
    records: &[ParsedPageRecord],
    marked_markdown: &str,
) -> String {
    let file_name = source_file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("belge");
    let source_id = default_cite_key_from_path(source_file);
    let source_path_str = source_file.display().to_string();
    let (date_str, timestamp_utc) = current_utc_date_and_timestamp();
    let total_pages_val = total_doc_pages.unwrap_or(records.len());

    let mut page_entries: Vec<Value> = Vec::with_capacity(records.len());
    for rec in records {
        let mut page_obj = Map::new();
        page_obj.insert("cite_key".to_string(), json!(cite_key));
        page_obj.insert("source_id".to_string(), json!(source_id));
        page_obj.insert("pdf_page".to_string(), json!(rec.pdf_page));
        page_obj.insert("book_page".to_string(), json!(rec.book_page));
        page_obj.insert("page_offset".to_string(), json!(page_offset));
        page_obj.insert("section_hint".to_string(), json!(rec.section_hint));
        page_obj.insert("has_table".to_string(), json!(rec.has_table));
        page_obj.insert("char_count".to_string(), json!(rec.char_count));
        if let Some(ref dims) = rec.page_dimensions {
            page_obj.insert("page_dimensions".to_string(), dims.clone());
        }
        page_obj.insert(
            "files".to_string(),
            json!({
                "md": rec.rel_md_path,
                "json": rec.rel_json_path,
                "webp": rec.rel_webp_path,
            }),
        );
        page_obj.insert("text".to_string(), json!(rec.text));
        page_entries.push(Value::Object(page_obj));
    }

    let root = json!({
        "cite_key": cite_key,
        "source_id": source_id,
        "source_file": file_name,
        "source_path": source_path_str,
        "topics": topics,
        "dpi": dpi,
        "page_offset": page_offset,
        "date": date_str,
        "timestamp_utc": timestamp_utc,
        "engine": "ocria-nano",
        "total_pdf_pages": total_pages_val,
        "processed_pages": records.len(),
        "subdirectories": {
            "md": "md",
            "json": "json",
            "webp": "webp"
        },
        "notebooklm_marked_markdown": marked_markdown,
        "pages": page_entries,
    });

    serde_json::to_string_pretty(&root).unwrap_or_else(|_| "{}".to_string())
}

pub fn build_output_paths(
    cite_key: &str,
    output_dir: &Path,
    dpi: u32,
    target_pages: &str,
) -> (PathBuf, PathBuf, PathBuf) {
    let source_dir = output_dir.join(cite_key);
    let range_suffix = {
        let trimmed = target_pages.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
            String::new()
        } else {
            format!("-p{}", sanitize_stem(trimmed))
        }
    };

    let md_path = source_dir.join(format!("{}-{}dpi{}.md", cite_key, dpi, range_suffix));
    let json_path = source_dir.join(format!("{}-{}dpi{}.json", cite_key, dpi, range_suffix));
    (source_dir, md_path, json_path)
}

pub fn run_ocr_job_streaming<F>(
    config: OcrJobConfig,
    cancel_handle: OcrCancelHandle,
    mut on_progress: F,
) -> Result<OcrRunOutput, String>
where
    F: FnMut(OcrProgressUpdate),
{
    let path = Path::new(&config.file_path);
    if !path.exists() {
        return Err(format!("Dosya bulunamadı: {}", config.file_path));
    }

    let cite_key = resolve_cite_key(&config.raw_cite_key, path);
    let topics = parse_topics(&config.raw_topics);
    let lit_bin = resolve_lit_binary();
    let (source_dir, md_path, json_path) = build_output_paths(
        &cite_key,
        &config.output_dir,
        config.dpi,
        &config.target_pages,
    );

    fs::create_dir_all(source_dir.join("md"))
        .map_err(|e| format!("Klasör oluşturulamadı: {}", e))?;
    fs::create_dir_all(source_dir.join("json"))
        .map_err(|e| format!("Klasör oluşturulamadı: {}", e))?;
    if config.export_webp {
        fs::create_dir_all(source_dir.join("webp"))
            .map_err(|e| format!("Klasör oluşturulamadı: {}", e))?;
    }

    let is_pdf = is_pdf_file(path);
    let total_doc_pages = detect_total_pdf_pages(path);
    let batch_size = config.batch_size.max(1) as usize;

    let mut all_records: Vec<ParsedPageRecord> = Vec::new();
    let mut webp_count: usize = 0;
    let mut first_webp_warning: Option<String> = None;

    if !is_pdf {
        on_progress(OcrProgressUpdate {
            status: format!("Görsel işleniyor: {}", path.display()),
            done_pages: 0,
            total_pages: Some(1),
            preview_text: "Görsel ayrıştırılıyor ve WebP/MD/JSON üretiliyor...".to_string(),
            source_dir: source_dir.clone(),
            md_path: md_path.clone(),
            json_path: json_path.clone(),
            webp_pages: 0,
        });

        let raw_stdout = run_lit_batch_cancellable(
            &lit_bin,
            &config.file_path,
            config.dpi,
            config.no_ocr,
            None,
            &cancel_handle,
        )?;

        let mut parsed = parse_lit_json_batch(
            &raw_stdout,
            &cite_key,
            &[1],
            config.page_offset,
            config.tr_postprocess,
        );

        for rec in &mut parsed {
            if config.export_webp {
                let rel_w = format!("webp/{}.webp", rec.page_stem);
                let abs_w = source_dir.join(&rel_w);
                match render_page_to_webp(path, false, rec.pdf_page, config.dpi, &abs_w) {
                    Ok(()) => {
                        rec.rel_webp_path = Some(rel_w);
                        webp_count += 1;
                    }
                    Err(e) => {
                        if first_webp_warning.is_none() {
                            first_webp_warning = Some(e);
                        }
                    }
                }
            }
            write_single_page_artifacts(
                &source_dir,
                path,
                config.dpi,
                config.page_offset,
                &cite_key,
                &topics,
                rec,
            )?;
        }

        all_records.extend(parsed);
    } else {
        let target_list = parse_target_page_list(&config.target_pages, total_doc_pages)?;
        let total_target = target_list.len();
        let batches: Vec<&[usize]> = target_list.chunks(batch_size).collect();
        let total_batches = batches.len();

        for (batch_idx, batch_pages) in batches.iter().enumerate() {
            if cancel_handle.is_cancelled() {
                break;
            }

            let range_arg = format_page_ranges(batch_pages);
            let done_before = batch_idx * batch_size;

            on_progress(OcrProgressUpdate {
                status: format!(
                    "Paket {}/{} işleniyor (Sayfa: {}) — Tamamlanan: {}/{} (WebP: {})",
                    batch_idx + 1,
                    total_batches,
                    range_arg,
                    done_before,
                    total_target,
                    webp_count
                ),
                done_pages: done_before,
                total_pages: Some(total_target),
                preview_text: if all_records.is_empty() {
                    format!(
                        "İlk paket (Sayfa {}) işleniyor, lütfen bekleyin...",
                        range_arg
                    )
                } else {
                    let md_so_far = render_notebooklm_markdown(
                        path,
                        config.dpi,
                        config.page_offset,
                        &cite_key,
                        &topics,
                        total_doc_pages,
                        &all_records,
                    );
                    match config.selected_format {
                        OutputFormat::Markdown => md_so_far,
                        OutputFormat::Json => render_enriched_json(
                            path,
                            config.dpi,
                            config.page_offset,
                            &cite_key,
                            &topics,
                            total_doc_pages,
                            &all_records,
                            &md_so_far,
                        ),
                    }
                },
                source_dir: source_dir.clone(),
                md_path: md_path.clone(),
                json_path: json_path.clone(),
                webp_pages: webp_count,
            });

            match run_lit_batch_cancellable(
                &lit_bin,
                &config.file_path,
                config.dpi,
                config.no_ocr,
                Some(&range_arg),
                &cancel_handle,
            ) {
                Ok(raw_stdout) => {
                    let mut parsed = parse_lit_json_batch(
                        &raw_stdout,
                        &cite_key,
                        batch_pages,
                        config.page_offset,
                        config.tr_postprocess,
                    );
                    if parsed.is_empty() {
                        break;
                    }

                    for rec in &mut parsed {
                        if cancel_handle.is_cancelled() {
                            break;
                        }
                        if config.export_webp {
                            let rel_w = format!("webp/{}.webp", rec.page_stem);
                            let abs_w = source_dir.join(&rel_w);
                            match render_page_to_webp(path, true, rec.pdf_page, config.dpi, &abs_w)
                            {
                                Ok(()) => {
                                    rec.rel_webp_path = Some(rel_w);
                                    webp_count += 1;
                                }
                                Err(e) => {
                                    if first_webp_warning.is_none() {
                                        first_webp_warning = Some(e);
                                    }
                                }
                            }
                        }

                        write_single_page_artifacts(
                            &source_dir,
                            path,
                            config.dpi,
                            config.page_offset,
                            &cite_key,
                            &topics,
                            rec,
                        )?;
                    }

                    all_records.extend(parsed);

                    let partial_md = render_notebooklm_markdown(
                        path,
                        config.dpi,
                        config.page_offset,
                        &cite_key,
                        &topics,
                        total_doc_pages,
                        &all_records,
                    );
                    let partial_json = render_enriched_json(
                        path,
                        config.dpi,
                        config.page_offset,
                        &cite_key,
                        &topics,
                        total_doc_pages,
                        &all_records,
                        &partial_md,
                    );
                    let _ = fs::write(&md_path, &partial_md);
                    let _ = fs::write(&json_path, &partial_json);
                }
                Err(err) => {
                    if cancel_handle.is_cancelled() && !all_records.is_empty() {
                        break;
                    }
                    return Err(err);
                }
            }
        }
    }

    let final_md = render_notebooklm_markdown(
        path,
        config.dpi,
        config.page_offset,
        &cite_key,
        &topics,
        total_doc_pages,
        &all_records,
    );
    let final_json = render_enriched_json(
        path,
        config.dpi,
        config.page_offset,
        &cite_key,
        &topics,
        total_doc_pages,
        &all_records,
        &final_md,
    );

    fs::write(&md_path, &final_md)
        .map_err(|e| format!("Birleşik MD dosyası yazılamadı ({}): {}", md_path.display(), e))?;

    fs::write(&json_path, &final_json).map_err(|e| {
        format!(
            "Birleşik JSON dosyası yazılamadı ({}): {}",
            json_path.display(),
            e
        )
    })?;

    let display_text = match config.selected_format {
        OutputFormat::Markdown => final_md,
        OutputFormat::Json => final_json,
    };

    Ok(OcrRunOutput {
        display_text,
        source_dir,
        md_path,
        json_path,
        processed_pages: all_records.len(),
        webp_pages: webp_count,
        webp_warning: first_webp_warning,
    })
}
