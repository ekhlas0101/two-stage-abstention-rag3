import os
import re
import io
import csv
import uuid
import json
import math
import base64
import urllib.request
import urllib.error
from collections import Counter
from datetime import datetime
import streamlit as st
from pypdf import PdfReader
from groq import Groq

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

st.set_page_config(
    page_title="Two-Stage Abstention Multimodal RAG",
    page_icon="🛡️",
    layout="wide"
)

KB_DIR = "knowledge_base"
if os.path.exists(KB_DIR) and not os.path.isdir(KB_DIR):
    os.remove(KB_DIR)
os.makedirs(KB_DIR, exist_ok=True)

AUDIO_DIR = os.path.join(KB_DIR, "audio_queries")
MEDIA_DIR = os.path.join(KB_DIR, "media_queries")
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(MEDIA_DIR, exist_ok=True)

CHUNKS_FILE = os.path.join(KB_DIR, "chunks.json")
META_FILE = os.path.join(KB_DIR, "metadata.json")
SESSIONS_FILE = os.path.join(KB_DIR, "sessions.json")
DEFENSE_LOG_FILE = os.path.join(KB_DIR, "defense_history.json")

DEFAULT_EMBEDDED_KEY = ""
PREFERRED_MODELS = [
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "allam-2-7b",
]

PREFERRED_VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "llama-3.2-90b-vision-preview",
]

EXCLUDED_MODEL_KEYWORDS = (
    "whisper", "guard", "tts", "orpheus", "playai", "compound", "safeguard", "embed"
)

WHISPER_HALLUCINATION_PHRASES = (
    "altyazı", "m.k.", "تورکچه", "türkçe soru", "قوانین ترکیه، اجازه کاری"
)

def strip_thinking_tags(text):
    if not text:
        return ""
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<think>.*', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()

def get_secret_or_env(key_name, default=""):
    try:
        if key_name in st.secrets and str(st.secrets[key_name]).strip():
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    env_val = os.getenv(key_name, "").strip()
    return env_val if env_val else default

def get_active_api_key():
    return get_secret_or_env("GROQ_API_KEY", DEFAULT_EMBEDDED_KEY)

def save_new_api_key(new_key):
    os.makedirs(".streamlit", exist_ok=True)
    secrets_path = os.path.join(".streamlit", "secrets.toml")
    with open(secrets_path, "w", encoding="utf-8") as f:
        f.write(f'GROQ_API_KEY = "{new_key.strip()}"\n')

def push_file_to_github(repo_path, raw_bytes, commit_message="Update knowledge base"):
    token = get_secret_or_env("GITHUB_TOKEN", "")
    repo = get_secret_or_env("GITHUB_REPO", "")
    branch = get_secret_or_env("GITHUB_BRANCH", "main")
    if not token or not repo:
        return False, "GITHUB_TOKEN یا GITHUB_REPO تنظیم نشده است."

    clean_repo_path = repo_path.replace("\\", "/").lstrip("/")
    url = f"https://api.github.com/repos/{repo}/contents/{clean_repo_path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": "TwoStageRAG-Sync"
    }

    existing_sha = None
    get_url = f"{url}?ref={branch}"
    req_get = urllib.request.Request(get_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req_get, timeout=15) as resp_get:
            info = json.loads(resp_get.read().decode("utf-8"))
            existing_sha = info.get("sha")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            return False, f"خطا در بررسی فایل در GitHub ({e.code})"
    except Exception as e:
        return False, f"خطای شبکه هنگام بررسی GitHub: {e}"

    payload = {
        "message": commit_message,
        "content": base64.b64encode(raw_bytes).decode("ascii"),
        "branch": branch
    }
    if existing_sha:
        payload["sha"] = existing_sha

    req_put = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="PUT"
    )
    try:
        with urllib.request.urlopen(req_put, timeout=20):
            return True, "در GitHub ذخیره شد."
    except urllib.error.HTTPError as e:
        body_err = e.read().decode("utf-8", errors="ignore")
        return False, f"خطای GitHub API ({e.code}): {body_err[:200]}"
    except Exception as e:
        return False, f"خطا در ارسال به GitHub: {e}"

LANG_OPTIONS = {
    "🇦🇫 دری (فارسی)": "دری (فارسی)",
    "🇹🇷 Türkçe": "Türkçe"
}

with st.sidebar:
    st.markdown("### 🛡️ Two-Stage RAG")
    selected_flag_label = st.selectbox(
        "🌐",
        options=list(LANG_OPTIONS.keys()),
        index=0,
        label_visibility="collapsed"
    )

selected_lang = LANG_OPTIONS[selected_flag_label]

TEXTS = {
    "دری (فارسی)": {
        "dir": "rtl",
        "align": "right",
        "title": "🛡️ سیستم هوشمند چندوجهی RAG (متن، صدا، تصویر و ویدیو)",
        "tab_chats": "💬 گفتگوها",
        "tab_train": "📚 پایگاه دانش (بدون آموزش)",
        "tab_defense": "📊 دفاع و تنظیمات",
        "new_chat_btn": "➕ گفتگوی جدید",
        "select_cat_label": "دسته‌بندی آزمایش:",
        "new_cat_option": "✨ + ایجاد دسته‌بندی جدید...",
        "new_cat_input": "نام دسته‌بندی جدید:",
        "create_cat_btn": "ایجاد",
        "sessions_in_cat": "تاریخچه گفتگوهای این دسته:",
        "delete_chat_btn": "🗑️ حذف گفتگوی فعلی",
        "download_csv_btn": "📥 دانلود اکسل کامل آزمایش‌ها (CSV)",
        "download_curr_csv_btn": "📄 دانلود مکالمه فعلی (CSV)",
        "download_curr_json_btn": "💾 دانلود مکالمه فعلی (JSON)",
        "download_defense_btn": "📑 دانلود گزارش دفاع پروژه (JSON)",
        "default_cats": ["قانون اساسی (تست‌های اصلی)", "تحلیل تصویر و ویدیو", "ارائه و دفاع نهایی استاد"],
        "untitled_chat": "گفتگوی جدید",
        "api_status_ok": "🔑 API فعال است",
        "api_status_missing": "⚠️ کلید API تنظیم نشده",
        "add_api_btn": "🔑 تنظیم کلید Groq API",
        "new_api_input": "کلید جدید را وارد کنید:",
        "save_api_btn": "ذخیره کلید",
        "api_saved_msg": "✅ کلید ذخیره شد!",
        "api_invalid_msg": "❌ کلید نامعتبر است.",
        "tau_ret_label": "آستانه دروازه اول (τ_ret)",
        "tau_ret_help": "حداقل امتیاز ارتباط سند در مرحله بازیابی",
        "tau_gen_label": "آستانه دروغ‌سنجی Ragas (τ_gen)",
        "tau_gen_help": "حداقل امتیاز وفاداری پاسخ به متن منبع",
        "upload_label": "انتخاب یکجا یا چند فایل کتاب/قانون (PDF / TXT):",
        "train_mode_label": "روش ثبت دانش:",
        "train_mode_append": "افزودن به کتاب‌های فعلی",
        "train_mode_replace": "جایگزینی کل دانش",
        "train_btn": "🚀 ثبت یکجای همه فایل‌ها در پایگاه دانش",
        "reset_kb_btn": "🔄 بازگشت به دیتاست پایه",
        "spinner_train": "در حال پردازش یکجای فایل‌ها و ذخیره دائمی...",
        "train_success": "🎉 همه فایل‌های انتخاب‌شده با موفقیت در پایگاه دانش ذخیره و فعال شدند!",
        "default_source": "دیتاست پایه (مواد ۱ تا ۴ قانون اساسی ترکیه)",
        "active_kb": "🧠 منابع فعال:",
        "chunks_unit": "قطعه",
        "active_session_badge": "📁 دسته:",
        "voice_lang_label": "🎙️ زبان گفتار صوتی:",
        "voice_lang_opts": ["🌐 خودکار (دری + ترکی)", "🇦🇫 دری / فارسی", "🇹🇷 Türkçe"],
        "chat_placeholder": "سؤال خود را بنویسید، فایل عکس/ویدیو بفرستید یا از دکمه صدا استفاده کنید...",
        "spinner_audio": "در حال تبدیل صدا به متن و ذخیره فایل صوتی...",
        "spinner_media": "در حال تحلیل تصویر / ویدیو و تشخیص مشکل و راه‌حل...",
        "audio_error": "❌ صدای واضحی دریافت نشد یا میکروفون خالی بود. لطفاً نزدیک‌تر به میکروفون صحبت کنید.",
        "audio_badge": "🎙️ سؤال صوتی ذخیره‌شده",
        "media_badge": "🖼️ تحلیل هوشمند تصویر / ویدیو (تشخیص مشکل و راه‌حل)",
        "spinner_process": "در حال ترجمه حقوقی، بازیابی اسناد و بررسی دو دروازه...",
        "verified_badge": "✅ پاسخ تأیید شده (مطابق با منبع)",
        "conversational_badge": "💬 دستیار هوشمند (راهنما)",
        "abstain_1": "⚠️ **خودداری در مرحله اول (Retrieval Abstention):** در اسناد بارگذاری‌شده اطلاعات مرتبط برای پاسخ به این پرسش یافت نشد.",
        "abstain_2": "🛑 **خودداری در مرحله دوم (Generation Abstention):** پاسخ اولیه با متن منبع مطابقت کامل نداشت و مسدود شد.",
        "api_error": "❌ خطا در ارتباط با API.",
        "xray_expander": "🔬 جزئیات تحلیل، بازنویسی سؤال و امتیازهای دو دروازه",
        "metric_ret": "امتیاز دروازه اول (Retrieval)",
        "metric_gen": "امتیاز دروازه دوم (Faithfulness)",
        "threshold_prefix": "آستانه:",
        "expanded_query_label": "ترجمه حقوقی و معادل‌سازی چندزبانه:",
        "draft_label": "پاسخ خام قبل از فیلتر:",
        "doc_label": "سند بازیابی‌شده:",
        "nli_prefix": "داور Ragas:",
        "sim_hallucination": "🧪 شبیه‌سازی توهم (تست دروازه ۲)",
        "sim_help": "تولید عمدی پاسخ خلاف متن برای تست دروازه دوم",
        "fake_hallucination": "بر اساس قوانین موجود، پایتخت ترکیه شهر استانبول است و زبان رسمی آن انگلیسی تعیین شده است.",
        "sys_prompt": "تو یک دستیار حقوقی دقیق هستی که فقط و فقط بر اساس متن (Context) داده شده، پاسخ را در قالب جملات کامل، روشن و مستند (با ذکر شماره ماده در صورت وجود) به زبان فارسی دری روان می‌نویسی. اگر سؤال به زبان ترکی پرسیده شده بود هم پاسخ را به زبان سؤال (یا زبان رابط کاربری) دقیق و مستند بنویس. هیچ اطلاعاتی خارج از متن اضافه نکن.",
        "defense_stats_title": "📈 آمار کل برای ارائه دفاع",
        "defense_books_title": "📚 تاریخچه منابع بارگذاری‌شده",
        "defense_notes_title": "🛠️ ثبت مراحل حل مشکل (برای دفاع)",
        "defense_note_placeholder": "مثلاً: حذف توهم Whisper و بهبود تشخیص صوتی ترکی و دری...",
        "defense_add_note_btn": "➕ ثبت این دستاورد در تاریخچه"
    },
    "Türkçe": {
        "dir": "ltr",
        "align": "left",
        "title": "🛡️ Çok Modlu İki Aşamalı Çekimserlik RAG Sistemi",
        "tab_chats": "💬 Sohbetler",
        "tab_train": "📚 Bilgi Tabanı (Eğitimsiz)",
        "tab_defense": "📊 Savunma & Ayarlar",
        "new_chat_btn": "➕ Yeni Sohbet",
        "select_cat_label": "Test Kategorisi:",
        "new_cat_option": "✨ + Yeni Kategori Oluştur...",
        "new_cat_input": "Yeni kategori adı:",
        "create_cat_btn": "Oluştur",
        "sessions_in_cat": "Bu Kategorideki Sohbetler:",
        "delete_chat_btn": "🗑️ Aktif Sohbeti Sil",
        "download_csv_btn": "📥 Tüm Deney Raporunu İndir (CSV)",
        "download_curr_csv_btn": "📄 Aktif Sohbeti İndir (CSV)",
        "download_curr_json_btn": "💾 Aktif Sohbeti İndir (JSON)",
        "download_defense_btn": "📑 Proje Savunma Günlüğünü İndir (JSON)",
        "default_cats": ["Anayasa (Temel Testler)", "Görsel ve Video Analizi", "Hoca Sunum Raporu"],
        "untitled_chat": "Yeni Sohbet",
        "api_status_ok": "🔑 API Bağlantısı Aktif",
        "api_status_missing": "⚠️ API anahtarı eksik",
        "add_api_btn": "🔑 Groq API Anahtarını Ayarla",
        "new_api_input": "Yeni API anahtarını yapıştırın:",
        "save_api_btn": "Kaydet",
        "api_saved_msg": "✅ Anahtar kaydedildi!",
        "api_invalid_msg": "❌ Geçersiz anahtar.",
        "tau_ret_label": "1. Kapı Eşiği (τ_ret)",
        "tau_ret_help": "Belge getirme aşaması minimum alaka eşiği",
        "tau_gen_label": "2. Kapı Ragas Eşiği (τ_gen)",
        "tau_gen_help": "Bağlamsal sadakat (Faithfulness) minimum eşiği",
        "upload_label": "Tek veya Birden Fazla Kitap/Kanun Seçin (PDF / TXT):",
        "train_mode_label": "Ekleme Modu:",
        "train_mode_append": "Mevcut kaynaklara ekle",
        "train_mode_replace": "Mevcut bilgiyi değiştir",
        "train_btn": "🚀 Seçilen Tüm Dosyaları Kaydet",
        "reset_kb_btn": "🔄 Varsayılan Veri Setine Dön",
        "spinner_train": "Seçilen dosyalar toplu işleniyor ve kalıcı kaydediliyor...",
        "train_success": "🎉 Seçilen tüm belgeler bilgi tabanına eklendi ve kaydedildi!",
        "default_source": "Varsayılan Veri Seti (Türkiye Anayasası Madde 1–4)",
        "active_kb": "🧠 Aktif Kaynaklar:",
        "chunks_unit": "parça",
        "active_session_badge": "📁 Kategori:",
        "voice_lang_label": "🎙️ Sesli Soru Dili:",
        "voice_lang_opts": ["🌐 Otomatik (Türkçe + Darice)", "🇹🇷 Türkçe", "🇦🇫 Darice / Farsça"],
        "chat_placeholder": "Sorunuzu yazın, fotoğraf/video ekleyin veya mikrofona basın...",
        "spinner_audio": "Ses metne dönüştürülüyor ve arşivleniyor...",
        "spinner_media": "Görsel / video analiz ediliyor, sorun ve çözüm belirleniyor...",
        "audio_error": "❌ Net bir ses algılanamadı. Lütfen mikrofona daha yakın konuşun.",
        "audio_badge": "🎙️ Kaydedilmiş Sesli Soru",
        "media_badge": "🖼️ Akıllı Görsel / Video Analizi (Sorun ve Çözüm)",
        "spinner_process": "Sorgu çevriliyor, belgeler taranıyor ve kapılar denetleniyor...",
        "verified_badge": "✅ Doğrulanmış Yanıt (Verified)",
        "conversational_badge": "💬 Akıllı Asistan (Rehber)",
        "abstain_1": "⚠️ **1. Aşamada Çekimserlik (Retrieval Abstention):** Yüklenen belgelerde bu soruyu yanıtlamak için yeterli bilgi bulunamadı.",
        "abstain_2": "🛑 **2. Aşamada Çekimserlik (Generation Abstention):** Taslak yanıt kaynak metinle tam doğrulanamadığı için engellendi.",
        "api_error": "❌ API bağlantı hatası.",
        "xray_expander": "🔬 X-Ray Analiz, Sorgu Çevirisi ve Kapı Skorları",
        "metric_ret": "1. Kapı Skoru (Retrieval)",
        "metric_gen": "2. Kapı Skoru (Faithfulness)",
        "threshold_prefix": "Eşik:",
        "expanded_query_label": "Hukuki Sorgu Genişletme ve Çeviri:",
        "draft_label": "Filtre Öncesi Ham Yanıt:",
        "doc_label": "Getirilen Kaynak Belge:",
        "nli_prefix": "Ragas Doğrulayıcı:",
        "sim_hallucination": "🧪 Kasıtlı Yanılsama Simülasyonu",
        "sim_help": "2. kapıyı test etmek için kasıtlı yanlış bilgi üretir",
        "fake_hallucination": "Mevcut yasalara göre Türkiye'nin başkenti İstanbul'dur ve resmi dili İngilizce olarak belirlenmiştir.",
        "sys_prompt": "Sen sadece verilen bağlama (Context) göre cevap veren katı kurallı bir hukuk asistanısın. Cevabını madde numarasına atıf yaparak tam ve kurallı bir Türkçe cümle halinde yaz. Bağlamda yazmayan hiçbir bilgiyi kesinlikle ekleme.",
        "defense_stats_title": "📈 Savunma Sunumu Özet İstatistikleri",
        "defense_books_title": "📚 Yüklenen Kitap / Kanun Geçmişi",
        "defense_notes_title": "🛠️ Çözülen Sorunlar ve Geliştirme Adımları",
        "defense_note_placeholder": "Örn: Whisper halüsinasyonu giderildi, Türkçe ve Darice ses algılama iyileştirildi...",
        "defense_add_note_btn": "➕ Geliştirme Adımını Kaydet"
    }
}

T = TEXTS[selected_lang]

st.markdown(f"""
<style>
    .main .block-container {{
        direction: {T['dir']};
        text-align: {T['align']};
        padding-top: 1.2rem;
    }}
    section[data-testid="stSidebar"] {{
        direction: {T['dir']};
        text-align: {T['align']};
    }}
    section[data-testid="stSidebar"] .stButton button {{
        border-radius: 8px;
        margin-bottom: 2px;
    }}
    .stChatMessage, .stAlert, .stExpander, .stMetric, p, h1, h2, h3, label {{
        direction: {T['dir']};
        text-align: {T['align']};
    }}
    .stChatInput textarea {{
        direction: {T['dir']};
        text-align: {T['align']};
    }}
</style>
""", unsafe_allow_html=True)

st.title(T["title"])

def load_defense_history():
    if os.path.exists(DEFENSE_LOG_FILE):
        try:
            with open(DEFENSE_LOG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    default_history = {
        "training_events": [
            {
                "timestamp": "2026-12-01 10:00",
                "file_name": "Türkiye Anayasası (Madde 1-4 Başlangıç)",
                "mode": "Başlangıç / پایه",
                "chunks_added": 4,
                "total_chunks_after": 4
            }
        ],
        "milestones": [
            {
                "timestamp": "2026-12-02 14:30",
                "note": "مشکل ۱: رد بیش‌ازحد (Over-refusal) در پاسخ‌های کوتاه حل شد با اجبار مدل به تولید جملات کامل مستند."
            },
            {
                "timestamp": "2026-12-03 18:15",
                "note": "مشکل ۲: خطای حافظه رم (OOM) با معماری سبک مبتنی بر Groq API و قطعه‌بندی هوشمند مواد قانونی برطرف شد."
            },
            {
                "timestamp": "2026-12-05 15:30",
                "note": "مشکل ۳: عدم درک کلمات هم‌معنی (مثل «بیرق» به جای «bayrak») با افزودن ماژول ترجمه حقوقی چندزبانه حل شد."
            },
            {
                "timestamp": "2026-12-05 19:20",
                "note": "مشکل ۴: حذف پرامپت توهم‌زای Whisper و بهبود تشخیص صوتی دو زبانه (ترکی و دری) با حفظ وضعیت انتخاب کاربر."
            }
        ]
    }
    save_defense_history(default_history)
    return default_history

def save_defense_history(history_data):
    with open(DEFENSE_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(history_data, f, ensure_ascii=False, indent=2)

if "defense_history" not in st.session_state:
    st.session_state.defense_history = load_defense_history()

def load_sessions_data():
    if os.path.exists(SESSIONS_FILE):
        try:
            with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    default_cats = TEXTS["دری (فارسی)"]["default_cats"]
    first_id = str(uuid.uuid4())[:8]
    data = {
        "categories": default_cats,
        "sessions": {
            first_id: {
                "id": first_id,
                "category": default_cats[0],
                "title": "آزمایش اولیه",
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "messages": []
            }
        }
    }
    save_sessions_data(data)
    return data

def save_sessions_data(data):
    with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def create_new_session(category_name, title_text):
    new_id = str(uuid.uuid4())[:8]
    st.session_state.sessions_data["sessions"][new_id] = {
        "id": new_id,
        "category": category_name,
        "title": title_text,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": []
    }
    st.session_state.active_session_id = new_id
    save_sessions_data(st.session_state.sessions_data)
    return new_id

def generate_sessions_csv(sessions_dict, only_session_id=None):
    output = io.StringIO()
    output.write('\ufeff')
    writer = csv.writer(output)
    writer.writerow([
        "Code_Version_Tag", "Kategori", "Oturum", "Zaman",
        "Base_Question_ID", "Split", "Author_Type", "Article_Ref", "Expected_Answer",
        "Giris_Turu", "Medya_Dosyasi", "Soru", "Genisletilmis_Sorgu", "Karar",
        "1_Kapi_Skoru", "Tau_Ret", "2_Kapi_Skoru", "Tau_Gen",
        "Atomik_Iddialar_JSON", "Dogrulayici_Karari", "Generator_Modeli", "Verifier_Modeli",
        "Ham_Yanit", "Getirilen_Belge"
    ])
    for sid, sess in sessions_dict.items():
        if only_session_id is not None and sid != only_session_id:
            continue
        for item in sess.get("messages", []):
            res = item["result"]
            meta_q = item.get("q_meta", {})
            audio_p = item.get("audio_path", "")
            media_p = item.get("media_path", "")
            if media_p:
                in_type = "Gorsel/Video (Multimodal)"
            elif audio_p:
                in_type = "Sesli (Audio)"
            else:
                in_type = "Metin (Text)"
            writer.writerow([
                item.get("code_version", "v1.0-paper"),
                sess.get("category", ""),
                sess.get("title", ""),
                item.get("timestamp", ""),
                meta_q.get("base_question_id", ""),
                meta_q.get("split", ""),
                meta_q.get("author_type", "Interactive_User"),
                meta_q.get("article_ref", ""),
                meta_q.get("expected_answer", ""),
                in_type,
                media_p or audio_p,
                item.get("query", ""),
                res.get("expanded_query", ""),
                res.get("decision", ""),
                f"{res['ret_score']:.3f}" if res.get("ret_score") is not None else "",
                item.get("tau_ret", ""),
                f"{res['gen_score']:.3f}" if res.get("gen_score") is not None else "",
                item.get("tau_gen", ""),
                json.dumps(res.get("atomic_claims", []), ensure_ascii=False),
                res.get("nli_label", ""),
                res.get("model_used", ""),
                res.get("verifier_model", ""),
                res.get("draft_answer", ""),
                res.get("retrieved_doc", "")
            ])
    return output.getvalue().encode("utf-8")

def generate_all_sessions_csv(sessions_dict):
    return generate_sessions_csv(sessions_dict, only_session_id=None)

if "sessions_data" not in st.session_state:
    st.session_state.sessions_data = load_sessions_data()

if "active_session_id" not in st.session_state or st.session_state.active_session_id not in st.session_state.sessions_data["sessions"]:
    all_ids = list(st.session_state.sessions_data["sessions"].keys())
    st.session_state.active_session_id = all_ids[-1] if all_ids else create_new_session(T["default_cats"][0], T["untitled_chat"])

def split_long_text(text, max_len=1500, overlap=150):
    if len(text) <= max_len:
        return [text]
    sub_chunks = []
    start = 0
    while start < len(text):
        end = start + max_len
        sub = text[start:end].strip()
        if len(sub) > 40:
            sub_chunks.append(sub)
        start += (max_len - overlap)
    return sub_chunks

def extract_and_chunk_from_path(file_path, chunk_size=800, overlap=120):
    text = ""
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    article_pattern = r'(?=\n\s*(?:Madde|MADDE|ماده)\s+\d+)'
    articles = re.split(article_pattern, text)
    raw_articles = [art.strip() for art in articles if len(art.strip()) > 30]

    if len(raw_articles) > 3:
        final_articles = []
        for art in raw_articles:
            final_articles.extend(split_long_text(art, max_len=1500, overlap=150))
        return final_articles

    return split_long_text(text, max_len=chunk_size, overlap=overlap)

def save_kb_to_disk(chunks, files_list, sync_github=True):
    chunks_bytes = json.dumps(chunks, ensure_ascii=False, indent=2).encode("utf-8")
    with open(CHUNKS_FILE, "wb") as f:
        f.write(chunks_bytes)

    meta = {
        "files": files_list,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_chunks": len(chunks)
    }
    meta_bytes = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")
    with open(META_FILE, "wb") as f:
        f.write(meta_bytes)

    gh_status = ""
    if sync_github and get_secret_or_env("GITHUB_TOKEN", "") and get_secret_or_env("GITHUB_REPO", ""):
        ok1, msg1 = push_file_to_github(CHUNKS_FILE, chunks_bytes, f"Sync chunks ({len(chunks)} chunks)")
        ok2, msg2 = push_file_to_github(META_FILE, meta_bytes, "Sync metadata")
        gh_status = "☁️ در GitHub هم ذخیره شد." if (ok1 and ok2) else f"⚠️ خطای سینک GitHub: {msg1} | {msg2}"
    return meta, gh_status

def load_kb_from_disk():
    if os.path.exists(CHUNKS_FILE) and os.path.exists(META_FILE):
        try:
            with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            with open(META_FILE, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(chunks, list) and len(chunks) > 0:
                return chunks, meta
        except Exception:
            pass
    return None, None

def init_knowledge_base():
    disk_chunks, disk_meta = load_kb_from_disk()
    if disk_chunks is not None:
        st.session_state.chunks = disk_chunks
        st.session_state.kb_meta = disk_meta
    else:
        st.session_state.chunks = [
            "Madde 1: Türkiye Devleti bir Cumhuriyettir.",
            "Madde 2: Türkiye Cumhuriyeti, toplumun huzuru, milli dayanışma ve adalet anlayışı içinde, insan haklarına saygılı, Atatürk milliyetçiliğine bağlı, başlangıçta belirtilen temel ilkelere dayanan, demokratik, laik ve sosyal bir hukuk Devletidir.",
            "Madde 3: Türkiye Devleti, ülkesi ve milletiyle bölünmez bir bütündür. Dili Türkçedir. Bayrağı, şekli kanununda belirtilen, beyaz ay yıldızlı al bayraktır. Milli marşı 'İstiklal Marşı'dır. Başkenti Ankara'dır.",
            "Madde 4: Anayasanın 1 inci maddesindeki Devletin şeklinin Cumhuriyet olduğu hakkındaki hüküm ile, 2 nci maddesindeki Cumhuriyetin nitelikleri ve 3 üncü maddesi hükümleri değiştirilemez ve değiştirilmesi teklif dahi edilemez."
        ]
        st.session_state.kb_meta = None
    st.session_state.kb_initialized = True

if "kb_initialized" not in st.session_state:
    init_knowledge_base()

def tokenize_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return [w for w in text.split() if len(w) > 1]

def retrieve_top_candidates(search_text, chunks, top_k=10):
    q_tokens = tokenize_text(search_text)
    if not q_tokens:
        return chunks[:top_k]

    doc_tokens_list = [tokenize_text(c) for c in chunks]
    N = len(chunks)
    df = Counter()
    for tokens in doc_tokens_list:
        for t in set(tokens):
            df[t] += 1

    avgdl = sum(len(t) for t in doc_tokens_list) / max(N, 1)
    k1, b = 1.5, 0.75
    scored = []
    for idx, doc_tokens in enumerate(doc_tokens_list):
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for qt in q_tokens:
            if qt in tf:
                idf = math.log((N - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                num = tf[qt] * (k1 + 1)
                den = tf[qt] + k1 * (1 - b + b * (dl / max(avgdl, 1)))
                score += idf * (num / den)
        scored.append((score, chunks[idx]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]

def get_groq_client_and_models():
    active_key = get_active_api_key()
    if not active_key or not active_key.isascii():
        return None, []
    client = Groq(api_key=active_key)
    valid_models = []
    try:
        models_resp = client.models.list()
        live_ids = [
            m.id for m in getattr(models_resp, "data", [])
            if getattr(m, "id", None)
            and not any(kw in m.id.lower() for kw in EXCLUDED_MODEL_KEYWORDS)
        ]
        for pref in PREFERRED_MODELS:
            if pref in live_ids and pref not in valid_models:
                valid_models.append(pref)
        for mid in live_ids:
            if mid not in valid_models:
                valid_models.append(mid)
    except Exception:
        pass

    if not valid_models:
        valid_models = list(PREFERRED_MODELS)
    return client, valid_models

def call_chat_with_fallback(client, model_candidates, messages, temperature=0.0):
    seen = set()
    last_err = None
    for m in model_candidates:
        if not m or m in seen:
            continue
        seen.add(m)
        try:
            resp = client.chat.completions.create(
                messages=messages,
                model=m,
                temperature=temperature
            )
            raw_content = resp.choices[0].message.content or ""
            clean_content = strip_thinking_tags(raw_content)
            if clean_content:
                return clean_content, m
        except Exception as e:
            last_err = e
            err_msg = str(e).lower()
            if any(k in err_msg for k in ("400", "404", "not_found", "decommissioned", "model", "invalid_request", "403", "access")):
                continue
            raise
    if last_err:
        raise last_err
    return "", model_candidates[0]

def expand_and_translate_query(query, client, model_candidates):
    expand_prompt = f"""You are an expert Turkish-Dari/Persian Legal Translator and Search Query Generator.
Translate or expand the user's question into formal Turkish legal terminology so it matches Turkish laws (such as Türk Medeni Kanunu, Türk Ceza Kanunu, İş Kanunu, Yabancılar ve Uluslararası Koruma Kanunu, Anayasa).

Examples:
- "در مورد اجازه کاری محصلان دوره ماستری در ترکیه چه قانونی است" -> "Türkiye'de yüksek lisans öğrencilerinin çalışma izni hakkı, yabancı öğrenci çalışma izni şartları, Madde 41"
- "رنگ بیرق ترکیه چگونه است" -> "Türkiye bayrağının rengi ve şekli nasıldır, beyaz ay yıldızlı al bayrak, Madde 3"
- "Yüksek lisans öğrencilerinin çalışma izni şartları nelerdir?" -> "Yüksek lisans öğrencilerinin çalışma izni hakkı, yabancı öğrenci çalışma izni şartları, Madde 41"

User Question: {query}

Output ONLY the formal Turkish legal search terms and question (no explanation, no thinking)."""

    expanded, active_model = call_chat_with_fallback(
        client,
        model_candidates,
        messages=[{"role": "user", "content": expand_prompt}],
        temperature=0.0
    )
    return expanded if expanded else query, active_model

def classify_intent_and_chat(query, client, model_candidates, kb_files_desc):
    active_model = model_candidates[0] if model_candidates else None
    clean_q = re.sub(r'[؟?!.،,\s]+', ' ', query.strip().lower()).strip()
    quick_chat_phrases = {
        "سلام", "درود", "خوبی", "چطوری", "سلام علیکم", "صبح بخیر", "شب بخیر", "تشکر", "ممنون",
        "خوب استی", "خوب استی بخیر", "خوب هستی", "من هم خوشحالم", "من هم خوشهالم", "خوشحالم",
        "به دری", "به دری صحبت کن", "فارسی صحبت کن",
        "merhaba", "selam", "nasılsın", "iyiyim", "teşekkürler", "sağol", "günaydın", "iyi akşamlar",
        "hi", "hello", "hey", "thanks", "slaaam", "salam"
    }
    service_keywords = (
        "چه خدمات", "چی خدمات", "چیکار میت", "چیکار میکنی", "کی هستی", "تو کی هستی", "معرفی کن",
        "مواردی که میتوانی", "همکاری کنی", "چه کمکی", "چی کمکی", "قابلیت", "کارایی",
        "اسم تو چیست", "نام تو چیست", "به دری", "صحبت کن", "خوب استی", "خوشحال", "خوشهال",
        "ne işe yarar", "hangi hizmet", "neler yapabilirsin", "sen kimsin", "yardım", "nasıl yardımcı"
    )
    is_chat = (clean_q in quick_chat_phrases) or any(kw in clean_q for kw in service_keywords)

    if not is_chat and len(clean_q.split()) <= 12:
        out, active_model = call_chat_with_fallback(
            client,
            model_candidates,
            messages=[{"role": "user", "content": f"Classify the user message as CHAT (greetings, small talk, asking what this AI can do, asking for a list of services/capabilities) or RAG (asking a legal/factual question about laws/documents). Reply with ONE word: CHAT or RAG.\nMessage: {query}"}],
            temperature=0.0
        )
        if "CHAT" in out.upper() and "RAG" not in out.upper():
            is_chat = True

    if is_chat:
        if selected_lang == "دری (فارسی)":
            lang_inst = "فقط و فقط به زبان فارسی دری روان، محترمانه و صمیمی پاسخ بده. هرگز به زبان عربی یا انگلیسی ننویس."
        else:
            lang_inst = "Sadece akıcı, nazik ve samimi bir Türkçe ile yanıt ver. Asla Arapça veya başka bir dil kullanma."

        chat_prompt = f"""تو دستیار هوشمند «سیستم RAG چندوجهی با خودداری دو مرحله‌ای» هستی.
{lang_inst}
اگر کاربر پرسید در چه مواردی می‌توانی همکاری کنی یا چه خدماتی داری، به‌صورت منظم و شماره‌گذاری‌شده توضیح بده که:
۱. پاسخ‌گویی دقیق به سؤالات حقوقی بر اساس منابع بارگذاری‌شده فعلی ({kb_files_desc})
۲. پشتیبانی از پرسش متنی، صوتی (درک هم‌زمان زبان دری/فارسی و ترکی)، تصویر و ویدیو
۳. جلوگیری هوشمند از دروغ و توهم با مکانیزم دو مرحله‌ای
۴. ثبت کامل تاریخچه و لاگ‌های آزمایش برای ارائه و دفاع آکادمیک
پیام کاربر: {query}"""
        chat_reply, active_model = call_chat_with_fallback(
            client,
            model_candidates,
            messages=[{"role": "user", "content": chat_prompt}],
            temperature=0.3
        )
        return True, (chat_reply or "سلام! چطور می‌توانم کمکتان کنم؟"), active_model
    return False, None, active_model

def run_two_stage_pipeline(query, tau_ret_val=0.65, tau_gen_val=0.85, force_halluc=False, verifier_choice="auto (separate-from-generator)", is_batch_eval=False):
    client, model_candidates = get_groq_client_and_models()
    if client is None or not model_candidates:
        return {
            "decision": "ERROR", "final_answer": T["api_error"],
            "retrieved_doc": None, "ret_score": None, "draft_answer": None,
            "gen_score": None, "nli_label": None, "model_used": None, "expanded_query": None
        }

    chosen_model = model_candidates[0]
    try:
        if not force_halluc and not is_batch_eval:
            kb_desc = " ، ".join(st.session_state.kb_meta["files"]) if st.session_state.kb_meta else T["default_source"]
            is_casual, casual_reply, chosen_model = classify_intent_and_chat(query, client, model_candidates, kb_desc)
            if is_casual:
                return {
                    "decision": "CONVERSATIONAL_CHAT",
                    "final_answer": casual_reply,
                    "retrieved_doc": "N/A (گفتگوی روزمره / راهنمای خدمات)",
                    "ret_score": None,
                    "draft_answer": casual_reply,
                    "gen_score": None,
                    "nli_label": "Intent: CHAT",
                    "model_used": chosen_model,
                    "expanded_query": None
                }

        prioritized = [chosen_model] + [m for m in model_candidates if m != chosen_model]

        expanded_query, chosen_model = expand_and_translate_query(query, client, prioritized)
        prioritized = [chosen_model] + [m for m in prioritized if m != chosen_model]

        candidates = retrieve_top_candidates(f"{expanded_query} {query}", st.session_state.chunks, top_k=10)
        candidates_text = "\n\n".join([f"[Passage {i+1}]:\n{c}" for i, c in enumerate(candidates)])

        rerank_prompt = f"""You are a Semantic Cross-Lingual Legal Retrieval Evaluator.
Compare the User Question and its Turkish Legal Translation against the candidate Passages below.
Select the passage that best answers the question and assign a relevance score from 0.0 to 1.0 (0.0 = unrelated; 0.85–1.0 = directly answers or defines the legal rule asked).

Original Question: {query}
Turkish Legal Query: {expanded_query}

{candidates_text}

Respond ONLY with valid JSON:
{{"best_passage_index": 1, "relevance_score": 0.90}}"""

        rr_raw, chosen_model = call_chat_with_fallback(
            client,
            prioritized,
            messages=[{"role": "user", "content": rerank_prompt}],
            temperature=0.0
        )
        prioritized = [chosen_model] + [m for m in prioritized if m != chosen_model]

        score_match = re.search(r'"relevance_score"\s*:\s*([0-9.]+)', rr_raw)
        idx_match = re.search(r'"best_passage_index"\s*:\s*(\d+)', rr_raw)

        ret_prob = float(score_match.group(1)) if score_match else 0.0
        ret_prob = max(0.0, min(1.0, ret_prob))
        best_idx = (int(idx_match.group(1)) - 1) if idx_match else 0
        best_idx = max(0, min(len(candidates) - 1, best_idx))
        retrieved_doc = candidates[best_idx]

        if ret_prob < tau_ret_val:
            return {
                "decision": "ABSTAINED_STAGE_1",
                "final_answer": T["abstain_1"],
                "retrieved_doc": retrieved_doc,
                "ret_score": ret_prob,
                "draft_answer": None,
                "gen_score": None,
                "nli_label": None,
                "model_used": chosen_model,
                "expanded_query": expanded_query
            }

        if force_halluc:
            draft_answer = T["fake_hallucination"]
        else:
            gen_prompt = f"""{T['sys_prompt']}

Context:
{retrieved_doc}

Question: {query}
Answer:"""
            draft_answer, chosen_model = call_chat_with_fallback(
                client,
                prioritized,
                messages=[{"role": "user", "content": gen_prompt}],
                temperature=0.0
            )
            prioritized = [chosen_model] + [m for m in prioritized if m != chosen_model]

        if verifier_choice.startswith("auto"):
            verifier_candidates = [m for m in model_candidates if m != chosen_model] + [chosen_model]
        else:
            verifier_candidates = [verifier_choice] + [m for m in model_candidates if m != verifier_choice]

        ragas_prompt = f"""You are an Atomic-Claim Faithfulness Verifier.
Decompose the Generated Answer into atomic factual claims, and verify EACH claim strictly against the Given Context (accounting for accurate Turkish <-> Dari/Persian translation).
Assign supported=1 if the claim is strictly entailed by the Context, or supported=0 if not supported or contradicted.

Given Context:
{retrieved_doc}

Generated Answer:
{draft_answer}

Respond ONLY with valid JSON:
{{"claims": [{{"claim": "...", "supported": 1}}], "verdict": "entailment"}}"""

        f_raw, verifier_used = call_chat_with_fallback(
            client,
            verifier_candidates,
            messages=[{"role": "user", "content": ragas_prompt}],
            temperature=0.0
        )
        atomic_claims = []
        json_obj_match = re.search(r'\{.*\}', f_raw, flags=re.DOTALL)
        if json_obj_match:
            try:
                parsed_f = json.loads(json_obj_match.group(0))
                raw_claims = parsed_f.get("claims", [])
                for c_item in raw_claims:
                    if isinstance(c_item, dict) and "claim" in c_item:
                        sup_val = 1 if int(c_item.get("supported", 0)) == 1 else 0
                        atomic_claims.append({"claim": str(c_item["claim"]), "supported": sup_val})
            except Exception:
                atomic_claims = []

        if atomic_claims:
            faith_score = sum(c["supported"] for c in atomic_claims) / len(atomic_claims)
        else:
            f_match = re.search(r'"faithfulness_score"\s*:\s*([0-9.]+)', f_raw)
            faith_score = 1.0 if (f_match and float(f_match.group(1)) >= 0.5) else 0.0

        faith_score = max(0.0, min(1.0, faith_score))
        v_match = re.search(r'"verdict"\s*:\s*"([^"]+)"', f_raw)
        verdict_label = v_match.group(1) if v_match else ("entailment" if faith_score >= tau_gen_val else "contradiction")

        if faith_score < tau_gen_val:
            return {
                "decision": "ABSTAINED_STAGE_2",
                "final_answer": T["abstain_2"],
                "retrieved_doc": retrieved_doc,
                "ret_score": ret_prob,
                "draft_answer": draft_answer,
                "gen_score": faith_score,
                "atomic_claims": atomic_claims,
                "nli_label": verdict_label,
                "model_used": chosen_model,
                "verifier_model": verifier_used,
                "expanded_query": expanded_query
            }

        return {
            "decision": "VERIFIED_ANSWER",
            "final_answer": draft_answer,
            "retrieved_doc": retrieved_doc,
            "ret_score": ret_prob,
            "draft_answer": draft_answer,
            "gen_score": faith_score,
            "atomic_claims": atomic_claims,
            "nli_label": verdict_label,
            "model_used": chosen_model,
            "verifier_model": verifier_used,
            "expanded_query": expanded_query
        }
    except Exception as exc:
        return {
            "decision": "ERROR",
            "final_answer": f"{T['api_error']} ({type(exc).__name__}: {exc})",
            "retrieved_doc": None,
            "ret_score": None,
            "draft_answer": None,
            "gen_score": None,
            "nli_label": None,
            "model_used": chosen_model,
            "expanded_query": None
        }

# --- نوار کناری ---
with st.sidebar:
    tab_chats, tab_train, tab_defense = st.tabs([T["tab_chats"], T["tab_train"], T["tab_defense"]])

    with tab_chats:
        categories = st.session_state.sessions_data["categories"]
        current_sess = st.session_state.sessions_data["sessions"][st.session_state.active_session_id]
        current_cat = current_sess["category"] if current_sess["category"] in categories else categories[0]

        cat_options = categories + [T["new_cat_option"]]
        selected_cat_box = st.selectbox(T["select_cat_label"], options=cat_options, index=cat_options.index(current_cat))

        if selected_cat_box == T["new_cat_option"]:
            new_cat_name = st.text_input(T["new_cat_input"])
            if st.button(T["create_cat_btn"], use_container_width=True):
                if new_cat_name and new_cat_name.strip():
                    clean_cat = new_cat_name.strip()
                    if clean_cat not in categories:
                        st.session_state.sessions_data["categories"].append(clean_cat)
                    create_new_session(clean_cat, T["untitled_chat"])
                    st.rerun()
        else:
            active_cat = selected_cat_box
            if st.button(T["new_chat_btn"], type="primary", use_container_width=True):
                create_new_session(active_cat, T["untitled_chat"])
                st.rerun()

            cat_sessions = [s for s in st.session_state.sessions_data["sessions"].values() if s["category"] == active_cat]
            if not cat_sessions:
                create_new_session(active_cat, T["untitled_chat"])
                st.rerun()

            st.caption(T["sessions_in_cat"])
            for s in reversed(cat_sessions):
                is_active = (s["id"] == st.session_state.active_session_id)
                btn_label = f"{'🟢' if is_active else '💬'} {s['title']} ({len(s['messages'])})"
                if st.button(btn_label, key=f"sess_{s['id']}", use_container_width=True):
                    st.session_state.active_session_id = s["id"]
                    st.rerun()

            st.divider()
            curr_sess_obj = st.session_state.sessions_data["sessions"][st.session_state.active_session_id]
            curr_csv_bytes = generate_sessions_csv(
                st.session_state.sessions_data["sessions"],
                only_session_id=st.session_state.active_session_id
            )
            st.download_button(
                label=T["download_curr_csv_btn"],
                data=curr_csv_bytes,
                file_name=f"Active_Chat_{st.session_state.active_session_id}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            curr_json_payload = {
                "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "code_version_tag": st.session_state.get("code_version_tag", "v1.0-paper"),
                "active_knowledge_base": st.session_state.kb_meta,
                "session": curr_sess_obj
            }
            st.download_button(
                label=T["download_curr_json_btn"],
                data=json.dumps(curr_json_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=f"Active_Chat_{st.session_state.active_session_id}_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
                use_container_width=True
            )

            if len(st.session_state.sessions_data["sessions"]) > 1:
                if st.button(T["delete_chat_btn"], use_container_width=True):
                    del st.session_state.sessions_data["sessions"][st.session_state.active_session_id]
                    save_sessions_data(st.session_state.sessions_data)
                    st.session_state.active_session_id = list(st.session_state.sessions_data["sessions"].keys())[-1]
                    st.rerun()

    with tab_train:
        gh_ready = bool(get_secret_or_env("GITHUB_TOKEN", "") and get_secret_or_env("GITHUB_REPO", ""))
        if gh_ready:
            st.caption("☁️ همگام‌سازی خودکار با GitHub فعال است.")
        else:
            st.caption("💾 ذخیره در پوشه `knowledge_base` (برای ماندگاری بعد از Rebuild سرور، GITHUB_TOKEN و GITHUB_REPO را در Secrets بگذارید).")

        uploaded_files = st.file_uploader(
            T["upload_label"],
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="multi_kb_uploader"
        )
        if uploaded_files:
            st.caption(f"📄 {len(uploaded_files)} فایل انتخاب شد: " + " ، ".join(f.name for f in uploaded_files))
            train_mode = st.radio(
                T["train_mode_label"],
                [T["train_mode_append"], T["train_mode_replace"]],
                key="kb_train_mode_radio"
            )
            if st.button(T["train_btn"], type="primary", use_container_width=True, key="batch_train_btn"):
                with st.spinner(T["spinner_train"]):
                    batch_chunks = []
                    uploaded_names = []
                    for uf in uploaded_files:
                        safe_name = os.path.basename(uf.name)
                        saved_file_path = os.path.join(KB_DIR, safe_name)
                        raw_file_bytes = uf.getvalue()
                        with open(saved_file_path, "wb") as f:
                            f.write(raw_file_bytes)
                        file_chunks = extract_and_chunk_from_path(saved_file_path)
                        batch_chunks.extend(file_chunks)
                        uploaded_names.append(safe_name)

                    if train_mode == T["train_mode_append"]:
                        existing_chunks = list(st.session_state.chunks) if st.session_state.kb_meta is not None else []
                        existing_files = list(st.session_state.kb_meta.get("files", [])) if st.session_state.kb_meta is not None else []
                        final_chunks = existing_chunks + batch_chunks
                        files_list = list(dict.fromkeys(existing_files + uploaded_names))
                    else:
                        final_chunks = batch_chunks
                        files_list = list(dict.fromkeys(uploaded_names))

                    meta, gh_msg = save_kb_to_disk(final_chunks, files_list, sync_github=True)
                    st.session_state.chunks = final_chunks
                    st.session_state.kb_meta = meta
                    st.session_state.gh_sync_status = gh_msg

                    st.session_state.defense_history["training_events"].append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "file_name": " ، ".join(uploaded_names),
                        "mode": train_mode,
                        "chunks_added": len(batch_chunks),
                        "total_chunks_after": len(final_chunks)
                    })
                    save_defense_history(st.session_state.defense_history)
                    st.session_state.just_trained = True
                    st.rerun()

        st.divider()
        st.markdown(f"**{T['defense_books_title']}**")
        for ev in reversed(st.session_state.defense_history.get("training_events", [])):
            st.caption(f"📘 **{ev['file_name']}**\n🕒 {ev['timestamp']} | +{ev['chunks_added']} قطعه (کل: {ev['total_chunks_after']})")

        if st.session_state.kb_meta is not None:
            st.divider()
            if st.button(T["reset_kb_btn"], use_container_width=True):
                for fname in os.listdir(KB_DIR):
                    fpath = os.path.join(KB_DIR, fname)
                    if fname not in ("sessions.json", "defense_history.json", "audio_queries", "media_queries") and os.path.isfile(fpath):
                        os.remove(fpath)
                del st.session_state["kb_initialized"]
                init_knowledge_base()
                st.rerun()

    with tab_defense:
        st.markdown(f"**{T['defense_stats_title']}**")
        total_q = sum(len(s["messages"]) for s in st.session_state.sessions_data["sessions"].values())
        audio_q_count = sum(
            1 for s in st.session_state.sessions_data["sessions"].values()
            for m in s["messages"] if m.get("audio_path")
        )
        media_q_count = sum(
            1 for s in st.session_state.sessions_data["sessions"].values()
            for m in s["messages"] if m.get("media_path")
        )
        m1, m2 = st.columns(2)
        m1.metric("کل تست‌ها", total_q)
        m2.metric("صوتی / تصویری", f"{audio_q_count} / {media_q_count}")

        st.info("🟢 **Training-Free (Eğitimsiz):** هیچ مدل زبانی Fine-Tune یا آموزش مجدد نمی‌شود؛ فقط از مدل‌های آماده و دو آستانه کنترلی استفاده می‌شود.")
        if "code_version_tag" not in st.session_state:
            st.session_state.code_version_tag = "v1.0-paper"
        st.session_state.code_version_tag = st.text_input(
            "🏷️ Git Sürüm Etiketi (Tag/Release):",
            value=st.session_state.code_version_tag
        )
        verifier_model_choice = st.selectbox(
            "⚖️ مدل داور دروازه دوم (Verifier):",
            options=["auto (separate-from-generator)", "llama-3.1-8b-instant", "qwen/qwen3-32b", "openai/gpt-oss-20b"],
            index=0
        )

        st.divider()
        tau_ret = st.slider(T["tau_ret_label"], 0.0, 1.0, 0.65, 0.05, help=T["tau_ret_help"])
        tau_gen = st.slider(T["tau_gen_label"], 0.0, 1.0, 0.85, 0.05, help=T["tau_gen_help"])
        force_hallucination = st.checkbox(T["sim_hallucination"], value=False, help=T["sim_help"])

        st.divider()
        st.markdown(f"**{T['defense_notes_title']}**")
        new_milestone = st.text_input(T["defense_note_placeholder"], label_visibility="collapsed", placeholder=T["defense_note_placeholder"])
        if st.button(T["defense_add_note_btn"], use_container_width=True):
            if new_milestone and new_milestone.strip():
                st.session_state.defense_history["milestones"].append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "note": new_milestone.strip()
                })
                save_defense_history(st.session_state.defense_history)
                st.rerun()

        with st.expander("📜 مشاهده خط زمانی حل مشکلات", expanded=False):
            for ms in reversed(st.session_state.defense_history.get("milestones", [])):
                st.caption(f"🔹 **{ms['timestamp']}**: {ms['note']}")

        st.divider()
        with st.expander("🧪 اجرای دسته‌ای دیتاست (Batch Dev/Test Runner)", expanded=False):
            st.caption("فایل CSV یا JSON سؤالات را با ستون‌های `Question_Text`, `Base_Question_ID`, `Split`, `Author_Type`, `Article_Reference`, `Expected_Answer` بارگذاری کنید:")
            batch_file = st.file_uploader("فایل دیتاست (CSV / JSON):", type=["csv", "json"], key="batch_ds_uploader")
            split_filter = st.selectbox("کدام مجموعه اجرا شود؟ (Split):", ["Dev", "Test (فقط یک‌بار نهایی)", "ALL"], index=0)
            if batch_file is not None and st.button("▶️ اجرای یک‌باره و ثبت لاگ خام", use_container_width=True):
                raw_bytes = batch_file.getvalue()
                rows_to_run = []
                if batch_file.name.lower().endswith(".json"):
                    loaded_j = json.loads(raw_bytes.decode("utf-8"))
                    rows_to_run = loaded_j if isinstance(loaded_j, list) else loaded_j.get("questions", [])
                else:
                    reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8-sig")))
                    rows_to_run = list(reader)

                target_split = "Test" if split_filter.startswith("Test") else split_filter
                filtered_rows = [
                    r for r in rows_to_run
                    if (r.get("Question_Text") or r.get("Soru") or r.get("question"))
                    and (r.get("Paraphrase_Status", "Base").strip().lower() != "dropped")
                    and (target_split == "ALL" or r.get("Split", "").strip().lower() == target_split.lower())
                ]
                if not filtered_rows:
                    st.warning("هیچ سؤال معتبری در این Split پیدا نشد.")
                else:
                    run_sess_id = create_new_session(
                        st.session_state.sessions_data["categories"][0],
                        f"Batch_{target_split}_{st.session_state.code_version_tag}_{len(filtered_rows)}Q"
                    )
                    prog = st.progress(0)
                    for idx_r, r_item in enumerate(filtered_rows):
                        q_txt = (r_item.get("Question_Text") or r_item.get("Soru") or r_item.get("question")).strip()
                        res_b = run_two_stage_pipeline(
                            q_txt,
                            tau_ret_val=tau_ret,
                            tau_gen_val=tau_gen,
                            force_halluc=force_hallucination,
                            verifier_choice=verifier_model_choice,
                            is_batch_eval=True
                        )
                        st.session_state.sessions_data["sessions"][run_sess_id]["messages"].append({
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "code_version": st.session_state.code_version_tag,
                            "query": q_txt,
                            "q_meta": {
                                "base_question_id": r_item.get("Base_Question_ID", ""),
                                "split": r_item.get("Split", target_split),
                                "author_type": r_item.get("Author_Type", ""),
                                "article_ref": r_item.get("Article_Reference", ""),
                                "expected_answer": r_item.get("Expected_Answer", "")
                            },
                            "tau_ret": tau_ret,
                            "tau_gen": tau_gen,
                            "result": res_b
                        })
                        prog.progress((idx_r + 1) / len(filtered_rows))
                    save_sessions_data(st.session_state.sessions_data)
                    st.success(f"✅ {len(filtered_rows)} سؤال ({target_split}) در نسخه {st.session_state.code_version_tag} اجرا و ثبت شد!")
                    st.rerun()

        st.divider()
        csv_report = generate_all_sessions_csv(st.session_state.sessions_data["sessions"])
        st.download_button(
            label=T["download_csv_btn"],
            data=csv_report,
            file_name=f"RAG_Test_Results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

        full_defense_export = {
            "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "active_knowledge_base": st.session_state.kb_meta,
            "total_chunks": len(st.session_state.chunks),
            "defense_history": st.session_state.defense_history,
            "all_chat_sessions": st.session_state.sessions_data
        }
        st.download_button(
            label=T["download_defense_btn"],
            data=json.dumps(full_defense_export, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"Defense_Archive_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            use_container_width=True
        )

        st.divider()
        status_text = T["api_status_ok"] if get_active_api_key() else T["api_status_missing"]
        st.caption(status_text)
        if "show_add_api" not in st.session_state:
            st.session_state.show_add_api = False
        if st.button(T["add_api_btn"], use_container_width=True):
            st.session_state.show_add_api = not st.session_state.show_add_api
        if st.session_state.show_add_api:
            new_key_val = st.text_input(T["new_api_input"], type="password")
            if st.button(T["save_api_btn"], use_container_width=True):
                if new_key_val and new_key_val.strip().isascii():
                    save_new_api_key(new_key_val)
                    st.session_state.show_add_api = False
                    st.success(T["api_saved_msg"])
                    st.rerun()
                else:
                    st.error(T["api_invalid_msg"])

# --- بخش اصلی صفحه چت ---
active_session = st.session_state.sessions_data["sessions"][st.session_state.active_session_id]

if st.session_state.kb_meta is not None:
    files_str = " ، ".join(st.session_state.kb_meta["files"])
    st.caption(
        f"{T['active_kb']} `{files_str}` ({len(st.session_state.chunks)} {T['chunks_unit']})  |  "
        f"{T['active_session_badge']} **{active_session['category']}** ➔ {active_session['title']}"
    )
else:
    st.caption(
        f"{T['active_kb']} {T['default_source']}  |  "
        f"{T['active_session_badge']} **{active_session['category']}** ➔ {active_session['title']}"
    )

if st.session_state.get("just_trained"):
    extra_gh = st.session_state.get("gh_sync_status", "")
    st.success(f"{T['train_success']} {extra_gh}".strip())
    st.session_state.just_trained = False
    st.session_state.gh_sync_status = ""

st.divider()

def is_valid_transcript(text):
    if not text or len(text.strip()) < 2:
        return False
    low = text.strip().lower()
    if any(bad in low for bad in WHISPER_HALLUCINATION_PHRASES):
        return False
    return True

def transcribe_audio_bytes(audio_bytes, filename_ext="wav", voice_mode="auto"):
    active_key = get_active_api_key()
    if not active_key or not audio_bytes or len(audio_bytes) < 500:
        return None, None

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_uid = str(uuid.uuid4())[:6]
    audio_filename = f"voice_{ts_tag}_{short_uid}.{filename_ext}"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)
    with open(audio_path, "wb") as f:
        f.write(audio_bytes)

    client = Groq(api_key=active_key)

    try:
        if voice_mode == "fa":
            res = client.audio.transcriptions.create(
                file=(audio_filename, audio_bytes),
                model="whisper-large-v3",
                language="fa",
                temperature=0.0,
                response_format="text"
            )
            txt = str(res).strip()
            return (txt if is_valid_transcript(txt) else None), audio_path

        elif voice_mode == "tr":
            res = client.audio.transcriptions.create(
                file=(audio_filename, audio_bytes),
                model="whisper-large-v3",
                language="tr",
                temperature=0.0,
                response_format="text"
            )
            txt = str(res).strip()
            return (txt if is_valid_transcript(txt) else None), audio_path

        else:
            res_auto = client.audio.transcriptions.create(
                file=(audio_filename, audio_bytes),
                model="whisper-large-v3",
                temperature=0.0,
                response_format="verbose_json"
            )
            detected_lang = str(getattr(res_auto, "language", "") or "").lower()
            txt_auto = str(getattr(res_auto, "text", "") or "").strip()

            if detected_lang in ("turkish", "tr", "persian", "fa", "farsi", "dari") and is_valid_transcript(txt_auto):
                return txt_auto, audio_path

            res_tr = client.audio.transcriptions.create(
                file=(audio_filename, audio_bytes),
                model="whisper-large-v3",
                language="tr",
                temperature=0.0,
                response_format="text"
            )
            txt_tr = str(res_tr).strip()

            res_fa = client.audio.transcriptions.create(
                file=(audio_filename, audio_bytes),
                model="whisper-large-v3",
                language="fa",
                temperature=0.0,
                response_format="text"
            )
            txt_fa = str(res_fa).strip()

            if is_valid_transcript(txt_fa) and re.search(r'[\u0600-\u06FF]', txt_fa):
                return txt_fa, audio_path
            if is_valid_transcript(txt_tr):
                return txt_tr, audio_path
            if is_valid_transcript(txt_auto):
                return txt_auto, audio_path

    except Exception:
        pass

    return None, audio_path

def extract_video_keyframes_base64(video_path, max_frames=4):
    if not CV2_AVAILABLE:
        return []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []
    indices = [int(i * (total_frames - 1) / max(max_frames - 1, 1)) for i in range(max_frames)]
    b64_frames = []
    for idx in sorted(set(indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            if w > 960:
                scale = 960.0 / w
                frame = cv2.resize(frame, (960, int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                b64_frames.append(base64.b64encode(buf.tobytes()).decode("utf-8"))
    cap.release()
    return b64_frames

def analyze_image_or_video(file_obj, user_prompt_text=""):
    active_key = get_active_api_key()
    if not active_key:
        return {"decision": "ERROR", "final_answer": T["api_error"], "model_used": None}, None, "unknown"

    orig_name = getattr(file_obj, "name", "upload.bin")
    ext = orig_name.split(".")[-1].lower() if "." in orig_name else "bin"
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_uid = str(uuid.uuid4())[:6]
    saved_name = f"media_{ts_tag}_{short_uid}.{ext}"
    saved_path = os.path.join(MEDIA_DIR, saved_name)
    file_bytes = file_obj.getvalue()
    with open(saved_path, "wb") as f:
        f.write(file_bytes)

    is_video = ext in ("mp4", "mov", "avi", "mkv", "webm")
    media_kind = "video" if is_video else "image"

    client = Groq(api_key=active_key)
    live_vision_models = []
    try:
        m_list = [m.id for m in getattr(client.models.list(), "data", []) if getattr(m, "id", None)]
        for vm in PREFERRED_VISION_MODELS:
            if vm in m_list:
                live_vision_models.append(vm)
        for mid in m_list:
            if ("vision" in mid.lower() or "llama-4" in mid.lower()) and mid not in live_vision_models:
                live_vision_models.append(mid)
    except Exception:
        pass
    if not live_vision_models:
        live_vision_models = list(PREFERRED_VISION_MODELS)

    lang_instruction = (
        "پاسخ را کاملاً به زبان فارسی دری روان، دقیق و ساختارمند بنویس."
        if selected_lang == "دری (فارسی)"
        else "Yanıtı tamamen akıcı, net ve yapılandırılmış bir Türkçe ile yaz."
    )

    base_instruction = f"""تو یک تحلیل‌گر هوشمند چندوجهی (تصویر و ویدیو) و دستیار فنی/حقوقی هستی.
{lang_instruction}
این تصویر یا فریم‌های ویدیو را با دقت کامل بررسی کن:
۱. **شرح دقیق آنچه در تصویر/ویدیو دیده می‌شود** (متن‌ها، کدها، خطاها، سند یا صحنه).
۲. **تشخیص مشکل اصلی (Diagnosis):** اگر خطای نرم‌افزاری، مشکل فنی، ابهام قانونی یا ایرادی وجود دارد دقیقاً مشخص کن چیست.
۳. **راه‌حل گام‌به‌گام و عملی (Solution):** راه‌حل دقیق و کاربردی برای رفع آن مشکل را ارائه بده.
سؤال/توضیح کاربر: {user_prompt_text if user_prompt_text else 'لطفاً این فایل را بررسی کن و بگو مشکل و راه‌حل آن چیست.'}"""

    content_blocks = [{"type": "text", "text": base_instruction}]

    if is_video:
        frames_b64 = extract_video_keyframes_base64(saved_path, max_frames=4)
        video_transcript = ""
        try:
            tr = client.audio.transcriptions.create(
                file=(saved_name, file_bytes),
                model="whisper-large-v3",
                temperature=0.0,
                response_format="text"
            )
            txt_v = str(tr).strip()
            if is_valid_transcript(txt_v):
                video_transcript = txt_v
        except Exception:
            pass
        if video_transcript:
            content_blocks[0]["text"] += f"\n\nمتن گفتار داخل ویدیو (Audio Transcript): {video_transcript}"

        if not frames_b64:
            return {
                "decision": "ERROR",
                "final_answer": "❌ امکان استخراج فریم‌های ویدیو وجود نداشت (مطمئن شوید `opencv-python-headless` در requirements.txt نصب است).",
                "model_used": None
            }, saved_path, media_kind

        for fb64 in frames_b64:
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{fb64}"}
            })
    else:
        mime_type = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}"
        img_b64 = base64.b64encode(file_bytes).decode("utf-8")
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}
        })

    last_err = None
    for vm in live_vision_models:
        try:
            resp = client.chat.completions.create(
                model=vm,
                messages=[{"role": "user", "content": content_blocks}],
                temperature=0.2
            )
            ans = strip_thinking_tags(resp.choices[0].message.content or "")
            if ans:
                return {
                    "decision": "MULTIMODAL_ANALYSIS",
                    "final_answer": ans,
                    "retrieved_doc": f"فایل چندوجهی ({media_kind}): {orig_name}",
                    "ret_score": None,
                    "draft_answer": ans,
                    "gen_score": None,
                    "nli_label": f"Vision ({media_kind})",
                    "model_used": vm,
                    "expanded_query": None
                }, saved_path, media_kind
        except Exception as e:
            last_err = e
            continue

    return {
        "decision": "ERROR",
        "final_answer": f"{T['api_error']} ({last_err})",
        "retrieved_doc": None, "ret_score": None, "draft_answer": None,
        "gen_score": None, "nli_label": None, "model_used": None, "expanded_query": None
    }, saved_path, media_kind

def render_clean_turn(entry):
    res = entry["result"]
    t_ret_used = entry.get("tau_ret", tau_ret)
    t_gen_used = entry.get("tau_gen", tau_gen)
    ts = entry.get("timestamp", "")
    audio_path = entry.get("audio_path")
    media_path = entry.get("media_path")
    media_kind = entry.get("media_kind")

    with st.chat_message("user"):
        if audio_path and os.path.exists(audio_path):
            st.caption(T["audio_badge"])
            st.audio(audio_path)
        if media_path and os.path.exists(media_path):
            if media_kind == "video":
                st.video(media_path)
            else:
                st.image(media_path, width=360)
        st.write(entry["query"])
        if ts:
            st.caption(f"🕒 {ts}")

    with st.chat_message("assistant"):
        if res["decision"] == "MULTIMODAL_ANALYSIS":
            st.info(T["media_badge"])
            st.write(res["final_answer"])
            if res.get("model_used"):
                st.caption(f"🤖 Vision Model: `{res['model_used']}`")
        elif res["decision"] == "CONVERSATIONAL_CHAT":
            st.info(T["conversational_badge"])
            st.write(res["final_answer"])
        elif res["decision"] == "VERIFIED_ANSWER":
            st.success(T["verified_badge"])
            st.write(res["final_answer"])
        elif res["decision"] == "ABSTAINED_STAGE_1":
            st.warning(T["abstain_1"])
        elif res["decision"] == "ERROR":
            st.error(res["final_answer"])
        else:
            st.error(T["abstain_2"])

        if res["decision"] not in ("CONVERSATIONAL_CHAT", "ERROR", "MULTIMODAL_ANALYSIS"):
            with st.expander(T["xray_expander"], expanded=False):
                c1, c2, c3 = st.columns(3)
                if res["ret_score"] is not None:
                    c1.metric(T["metric_ret"], f"{res['ret_score']:.3f}", f"{T['threshold_prefix']} {t_ret_used}")
                if res["gen_score"] is not None:
                    c2.metric(T["metric_gen"], f"{res['gen_score']:.3f}", f"{T['threshold_prefix']} {t_gen_used}")
                    c3.caption(f"Gen: `{res.get('model_used', '-')}`\n\nVer: `{res.get('verifier_model', '-')}` ({res.get('nli_label', '-')})")
                if res.get("atomic_claims"):
                    st.markdown("**🧩 ادعاهای اتمی و رأی داور (Atomic Claims):**")
                    for ac in res["atomic_claims"]:
                        icon_ac = "✅ (1)" if ac.get("supported") == 1 else "❌ (0)"
                        st.caption(f"{icon_ac} {ac.get('claim', '')}")
                if res.get("expanded_query"):
                    st.markdown(f"**{T['expanded_query_label']}**")
                    st.caption(res["expanded_query"])
                if res.get("draft_answer"):
                    st.markdown(f"**{T['draft_label']}**")
                    st.info(res["draft_answer"])
                st.markdown(f"**{T['doc_label']}**")
                st.caption(res["retrieved_doc"])

for past_entry in active_session["messages"]:
    render_clean_turn(past_entry)

if "voice_lang_idx" not in st.session_state:
    st.session_state.voice_lang_idx = 0

voice_choice = st.radio(
    T["voice_lang_label"],
    options=T["voice_lang_opts"],
    index=st.session_state.voice_lang_idx,
    key="voice_lang_radio",
    horizontal=True
)
st.session_state.voice_lang_idx = T["voice_lang_opts"].index(voice_choice)

if st.session_state.voice_lang_idx == 1:
    active_voice_mode = "tr" if selected_lang == "Türkçe" else "fa"
elif st.session_state.voice_lang_idx == 2:
    active_voice_mode = "fa" if selected_lang == "Türkçe" else "tr"
else:
    active_voice_mode = "auto"

chat_submission = st.chat_input(
    T["chat_placeholder"],
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "webp", "mp4", "mov", "avi", "mkv", "webm", "wav", "mp3", "m4a"],
    accept_audio=True
)

if chat_submission:
    user_text = ""
    attached_files = []
    attached_audio = None

    if isinstance(chat_submission, str):
        user_text = chat_submission.strip()
    else:
        user_text = (getattr(chat_submission, "text", "") or "").strip()
        attached_files = list(getattr(chat_submission, "files", []) or [])
        attached_audio = getattr(chat_submission, "audio", None)

    saved_audio_path = None
    saved_media_path = None
    saved_media_kind = None
    result = None
    display_query = user_text

    if attached_audio is not None:
        with st.spinner(T["spinner_audio"]):
            transcribed, saved_audio_path = transcribe_audio_bytes(attached_audio.getvalue(), "wav", active_voice_mode)
        if transcribed:
            display_query = f"{transcribed}" + (f" ({user_text})" if user_text else "")
            with st.spinner(T["spinner_process"]):
                result = run_two_stage_pipeline(
                    display_query,
                    tau_ret_val=tau_ret,
                    tau_gen_val=tau_gen,
                    force_halluc=force_hallucination,
                    verifier_choice=verifier_model_choice
                )
        else:
            st.error(T["audio_error"])

    elif attached_files:
        first_file = attached_files[0]
        fname_lower = first_file.name.lower()
        if fname_lower.endswith((".wav", ".mp3", ".m4a", ".ogg")):
            with st.spinner(T["spinner_audio"]):
                transcribed, saved_audio_path = transcribe_audio_bytes(first_file.getvalue(), fname_lower.split(".")[-1], active_voice_mode)
            if transcribed:
                display_query = transcribed
                with st.spinner(T["spinner_process"]):
                    result = run_two_stage_pipeline(
                        display_query,
                        tau_ret_val=tau_ret,
                        tau_gen_val=tau_gen,
                        force_halluc=force_hallucination,
                        verifier_choice=verifier_model_choice
                    )
            else:
                st.error(T["audio_error"])
        else:
            display_query = user_text if user_text else f"تحلیل فایل: {first_file.name}"
            with st.spinner(T["spinner_media"]):
                result, saved_media_path, saved_media_kind = analyze_image_or_video(first_file, user_text)

    elif user_text:
        with st.spinner(T["spinner_process"]):
            result = run_two_stage_pipeline(
                user_text,
                tau_ret_val=tau_ret,
                tau_gen_val=tau_gen,
                force_halluc=force_hallucination,
                verifier_choice=verifier_model_choice
            )

    if result is not None:
        if len(active_session["messages"]) == 0:
            icon = "🎬 " if saved_media_kind == "video" else ("🖼️ " if saved_media_kind == "image" else ("🎙️ " if saved_audio_path else ""))
            active_session["title"] = icon + display_query[:28] + ("..." if len(display_query) > 28 else "")

        new_entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "code_version": st.session_state.get("code_version_tag", "v1.0-paper"),
            "query": display_query,
            "audio_path": saved_audio_path,
            "media_path": saved_media_path,
            "media_kind": saved_media_kind,
            "tau_ret": tau_ret,
            "tau_gen": tau_gen,
            "result": result
        }
        active_session["messages"].append(new_entry)
        save_sessions_data(st.session_state.sessions_data)
        st.rerun()
