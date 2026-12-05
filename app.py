import os
import re
import io
import csv
import uuid
import json
import math
from collections import Counter
from datetime import datetime
import streamlit as st
from pypdf import PdfReader
from groq import Groq

st.set_page_config(
    page_title="Two-Stage Abstention RAG",
    page_icon="🛡️",
    layout="wide"
)

KB_DIR = "knowledge_base"
if os.path.exists(KB_DIR) and not os.path.isdir(KB_DIR):
    os.remove(KB_DIR)
os.makedirs(KB_DIR, exist_ok=True)

CHUNKS_FILE = os.path.join(KB_DIR, "chunks.json")
META_FILE = os.path.join(KB_DIR, "metadata.json")
SESSIONS_FILE = os.path.join(KB_DIR, "sessions.json")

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

EXCLUDED_MODEL_KEYWORDS = (
    "whisper", "guard", "tts", "orpheus", "playai", "compound", "vision", "safeguard", "embed"
)

def strip_thinking_tags(text):
    if not text:
        return ""
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<think>.*', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()

def get_active_api_key():
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"].strip():
            return st.secrets["GROQ_API_KEY"].strip()
    except Exception:
        pass
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    return env_key if env_key else DEFAULT_EMBEDDED_KEY

def save_new_api_key(new_key):
    os.makedirs(".streamlit", exist_ok=True)
    secrets_path = os.path.join(".streamlit", "secrets.toml")
    with open(secrets_path, "w", encoding="utf-8") as f:
        f.write(f'GROQ_API_KEY = "{new_key.strip()}"\n')

LANG_OPTIONS = {
    "🇦🇫 دری (فارسی)": "دری (فارسی)",
    "🇹🇷 Türkçe": "Türkçe"
}

with st.sidebar:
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
        "title": "🛡️ سیستم هوشمند RAG با خودداری دو مرحله‌ای",
        "box_train_title": "📂 آموزش مدل و آپلود فایل",
        "box_settings_title": "🎚️ درجه دروغ‌سنجی و آستانه‌ها",
        "cat_header": "🗂️ دسته‌بندی چت‌ها",
        "new_chat_btn": "➕ گفتگوی جدید",
        "select_cat_label": "انتخاب دسته‌بندی:",
        "new_cat_option": "✨ + ایجاد دسته‌بندی جدید...",
        "new_cat_input": "نام دسته‌بندی جدید:",
        "create_cat_btn": "ایجاد دسته",
        "sessions_in_cat": "گفتگوهای این دسته‌بندی:",
        "delete_chat_btn": "🗑️ حذف چت فعلی",
        "download_csv_btn": "📥 دانلود گزارش اکسل (CSV)",
        "default_cats": ["قانون اساسی (تست‌های اصلی)", "تست‌های خودداری و توهم", "گزارش نهایی استاد"],
        "untitled_chat": "گفتگوی جدید",
        "api_status_ok": "🔑 اتصال موتور هوشمند (API): فعال",
        "api_status_missing": "⚠️ کلید API تنظیم نشده است",
        "add_api_btn": "➕ تغییر یا ثبت کلید API جدید",
        "new_api_input": "کلید جدید Groq API را اینجا Paste کنید:",
        "save_api_btn": "ذخیره دائمی کلید",
        "api_saved_msg": "✅ کلید جدید با موفقیت ذخیره شد!",
        "api_invalid_msg": "❌ کلید نامعتبر است.",
        "tau_ret_label": "درجه حساسیت جستجو (τ_ret)",
        "tau_ret_help": "اگر امتیاز ارتباط سند پیدا شده زیر این عدد باشد، سیستم در مرحله اول متوقف می‌شود.",
        "tau_gen_label": "درجه دروغ‌سنجی Ragas (τ_gen)",
        "tau_gen_help": "هرچه این عدد بالاتر باشد، سیستم سخت‌گیرانه‌تر دروغ و توهم را مسدود می‌کند.",
        "upload_label": "فایل PDF یا TXT جدید:",
        "train_mode_label": "حالت آموزش:",
        "train_mode_replace": "جایگزین کردن کل دانش",
        "train_mode_append": "افزودن به دانش فعلی",
        "train_btn": "🚀 ذخیره و آموزش سریع",
        "reset_kb_btn": "🗑️ بازگشت به پیش‌فرض",
        "spinner_train": "در حال پردازش و ذخیره‌سازی سند...",
        "train_success": "🎉 سند با موفقیت به پایگاه دانش اضافه شد!",
        "default_source": "دیتاست پیش‌فرض (مواد ۱ تا ۴ قانون اساسی ترکیه)",
        "active_kb": "🧠 دانش فعال:",
        "chunks_unit": "قطعه",
        "active_session_badge": "📁 دسته:",
        "chat_placeholder": "سؤال خود را به زبان دری یا ترکی بنویسید (یا سلام کنید)...",
        "spinner_process": "در حال ترجمه حقوقی، جستجو در اسناد و بررسی دو دروازه...",
        "verified_badge": "✅ پاسخ تأیید شده (مطابق با منبع)",
        "conversational_badge": "💬 دستیار هوشمند (پاسخ گفتگویی / راهنما)",
        "abstain_1": "⚠️ **خودداری در مرحله اول (Retrieval Abstention):** در اسناد آموزش‌داده‌شده اطلاعات مرتبط و کافی برای پاسخ به این پرسش یافت نشد.",
        "abstain_2": "🛑 **خودداری در مرحله دوم (Generation Abstention):** پاسخ اولیه مدل با متن سند منبع مطابقت کامل نداشت و به دلیل احتمال توهم (Hallucination) مسدود شد.",
        "api_error": "❌ خطا در ارتباط با API. کلید GROQ_API_KEY را در تنظیمات یا Secrets وارد کنید.",
        "xray_expander": "🔬 جزئیات تحلیل، بازنویسی سؤال و امتیازهای دو دروازه (کلیک کنید)",
        "metric_ret": "امتیاز دروازه اول (Retrieval)",
        "metric_gen": "امتیاز دروغ‌سنجی دروازه دوم (Ragas Faithfulness)",
        "threshold_prefix": "آستانه:",
        "expanded_query_label": "ترجمه حقوقی و کلمات کلیدی استخراج‌شده برای جستجو:",
        "draft_label": "پاسخ خام مدل قبل از فیلتر:",
        "doc_label": "سند بازیابی‌شده از پایگاه دانش:",
        "nli_prefix": "داور Ragas:",
        "sim_hallucination": "🧪 شبیه‌سازی عمدی توهم (تست دروازه دوم)",
        "sim_help": "با فعال کردن این گزینه، مدل عمداً پاسخی خلاف متن سند می‌سازد.",
        "fake_hallucination": "بر اساس قوانین موجود، پایتخت ترکیه شهر استانبول است و زبان رسمی آن انگلیسی تعیین شده است.",
        "sys_prompt": "تو یک دستیار حقوقی دقیق هستی که فقط و فقط بر اساس متن (Context) داده شده، پاسخ را در قالب جملات کامل، روشن و مستند (با ذکر شماره ماده در صورت وجود) به زبان فارسی دری روان می‌نویسی. هیچ اطلاعاتی خارج از متن اضافه نکن."
    },
    "Türkçe": {
        "dir": "ltr",
        "align": "left",
        "title": "🛡️ İki Aşamalı Çekimserlik (Abstention) RAG Sistemi",
        "box_train_title": "📂 Model Eğitimi ve Dosya Yükleme",
        "box_settings_title": "🎚️ Doğruluk Derecesi ve Eşikler",
        "cat_header": "🗂️ Sohbet Kategorileri",
        "new_chat_btn": "➕ Yeni Sohbet",
        "select_cat_label": "Kategori Seçin:",
        "new_cat_option": "✨ + Yeni Kategori Oluştur...",
        "new_cat_input": "Yeni kategori adı:",
        "create_cat_btn": "Oluştur",
        "sessions_in_cat": "Bu Kategorideki Sohbetler:",
        "delete_chat_btn": "🗑️ Aktif Sohbeti Sil",
        "download_csv_btn": "📥 Raporu İndir (CSV)",
        "default_cats": ["Anayasa (Temel Testler)", "Çekimserlik ve Halüsinasyon Testleri", "Hoca Sunum Raporu"],
        "untitled_chat": "Yeni Sohbet",
        "api_status_ok": "🔑 API Bağlantısı: Aktif",
        "api_status_missing": "⚠️ API anahtarı tanımlanmadı",
        "add_api_btn": "➕ Yeni API Anahtarı Ekle",
        "new_api_input": "Yeni Groq API anahtarını buraya yapıştırın:",
        "save_api_btn": "Kalıcı Olarak Kaydet",
        "api_saved_msg": "✅ Yeni anahtar kaydedildi!",
        "api_invalid_msg": "❌ Geçersiz anahtar formatı.",
        "tau_ret_label": "Getirme Eşiği (τ_ret)",
        "tau_ret_help": "Getirilen belgenin alaka skoru bu değerin altındaysa sistem ilk aşamada durur.",
        "tau_gen_label": "Ragas Sadakat Eşiği (τ_gen)",
        "tau_gen_help": "Değer yükseldikçe sistem halüsinasyon ve yanlış bilgiyi daha sıkı engeller.",
        "upload_label": "Yeni PDF veya TXT dosyası:",
        "train_mode_label": "Eğitim Modu:",
        "train_mode_replace": "Mevcut bilgiyi değiştir",
        "train_mode_append": "Mevcut bilginin üzerine ekle",
        "train_btn": "🚀 Kaydet ve Eğit",
        "reset_kb_btn": "🗑️ Varsayılan Veri Setine Dön",
        "spinner_train": "Dosya işleniyor ve kaydediliyor...",
        "train_success": "🎉 Belge bilgi tabanına başarıyla eklendi!",
        "default_source": "Varsayılan Veri Seti (Türkiye Anayasası Madde 1–4)",
        "active_kb": "🧠 Aktif Bilgi:",
        "chunks_unit": "parça",
        "active_session_badge": "📁 Kategori:",
        "chat_placeholder": "Sorunuzu Türkçe veya Darice yazın (veya merhaba deyin)...",
        "spinner_process": "Mesaj analiz ediliyor ve kapılar kontrol ediliyor...",
        "verified_badge": "✅ Doğrulanmış Yanıt (Verified)",
        "conversational_badge": "💬 Akıllı Asistan (Genel Sohbet / Rehber)",
        "abstain_1": "⚠️ **1. Aşamada Çekimserlik (Retrieval Abstention):** Eğitilen belgelerde bu soruyu yanıtlamak için yeterli ve ilgili bilgi bulunamadı.",
        "abstain_2": "🛑 **2. Aşamada Çekimserlik (Generation Abstention):** Üretilen taslak yanıt kaynak metinle tam doğrulanamadığı için yanılsama (Hallucination) riskine karşı engellendi.",
        "api_error": "❌ API bağlantı hatası. Ayarlar veya Secrets üzerinden geçerli bir GROQ_API_KEY girin.",
        "xray_expander": "🔬 X-Ray Analiz, Sorgu Genişletme ve Kapı Skorları (Tıklayın)",
        "metric_ret": "1. Kapı Skoru (Retrieval)",
        "metric_gen": "2. Kapı Doğruluk Skoru (Ragas Faithfulness)",
        "threshold_prefix": "Eşik:",
        "expanded_query_label": "Akıllı Sorgu Genişletme ve Çok Dilli Eşleştirme:",
        "draft_label": "Filtre Öncesi Ham Model Yanıtı:",
        "doc_label": "Getirilen Kaynak Belge:",
        "nli_prefix": "Ragas Doğrulayıcı:",
        "sim_hallucination": "🧪 Kasıtlı Yanılsama Simülasyonu (2. Kapı Testi)",
        "sim_help": "İşaretlendiğinde model kasıtlı olarak bağlama aykırı bir yanıt üretir.",
        "fake_hallucination": "Mevcut yasalara göre Türkiye'nin başkenti İstanbul'dur ve resmi dili İngilizce olarak belirlenmiştir.",
        "sys_prompt": "Sen sadece verilen bağlama (Context) göre cevap veren katı kurallı bir hukuk asistanısın. Cevabını madde numarasına atıf yaparak tam ve kurallı bir Türkçe cümle halinde yaz. Bağlamda yazmayan hiçbir bilgiyi kesinlikle ekleme."
    }
}

T = TEXTS[selected_lang]

st.markdown(f"""
<style>
    .main .block-container {{
        direction: {T['dir']};
        text-align: {T['align']};
        padding-top: 1.5rem;
    }}
    section[data-testid="stSidebar"] {{
        direction: {T['dir']};
        text-align: {T['align']};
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

def generate_all_sessions_csv(sessions_dict):
    output = io.StringIO()
    output.write('\ufeff')
    writer = csv.writer(output)
    writer.writerow([
        "Kategori", "Oturum", "Zaman", "Soru", "Genisletilmis Sorgu", "Karar",
        "1. Kapi Skoru", "Tau_Ret", "2. Kapi Skoru", "Tau_Gen",
        "Dogrulayici", "LLM Modeli", "Ham Yanit", "Getirilen Belge"
    ])
    for sess in sessions_dict.values():
        for item in sess.get("messages", []):
            res = item["result"]
            writer.writerow([
                sess.get("category", ""),
                sess.get("title", ""),
                item.get("timestamp", ""),
                item.get("query", ""),
                res.get("expanded_query", ""),
                res.get("decision", ""),
                f"{res['ret_score']:.3f}" if res.get("ret_score") is not None else "",
                item.get("tau_ret", ""),
                f"{res['gen_score']:.3f}" if res.get("gen_score") is not None else "",
                item.get("tau_gen", ""),
                res.get("nli_label", ""),
                res.get("model_used", ""),
                res.get("draft_answer", ""),
                res.get("retrieved_doc", "")
            ])
    return output.getvalue().encode("utf-8")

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

def save_kb_to_disk(chunks, files_list):
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    meta = {
        "files": files_list,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_chunks": len(chunks)
    }
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta

def load_kb_from_disk():
    if os.path.exists(CHUNKS_FILE) and os.path.exists(META_FILE):
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return chunks, meta
    return None, None

if "kb_initialized" not in st.session_state:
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

with st.sidebar:
    st.subheader(T["cat_header"])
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

        if len(st.session_state.sessions_data["sessions"]) > 1:
            if st.button(T["delete_chat_btn"], use_container_width=True):
                del st.session_state.sessions_data["sessions"][st.session_state.active_session_id]
                save_sessions_data(st.session_state.sessions_data)
                st.session_state.active_session_id = list(st.session_state.sessions_data["sessions"].keys())[-1]
                st.rerun()

    st.divider()

    with st.expander(T["box_train_title"], expanded=False):
        uploaded_file = st.file_uploader(T["upload_label"], type=["pdf", "txt"])
        if uploaded_file is not None:
            train_mode = st.radio(T["train_mode_label"], [T["train_mode_replace"], T["train_mode_append"]])
            if st.button(T["train_btn"], type="primary", use_container_width=True):
                with st.spinner(T["spinner_train"]):
                    saved_file_path = os.path.join(KB_DIR, uploaded_file.name)
                    with open(saved_file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    new_chunks = extract_and_chunk_from_path(saved_file_path)
                    if train_mode == T["train_mode_append"] and st.session_state.kb_meta is not None:
                        final_chunks = st.session_state.chunks + new_chunks
                        files_list = list(set(st.session_state.kb_meta["files"] + [uploaded_file.name]))
                    else:
                        final_chunks = new_chunks
                        files_list = [uploaded_file.name]

                    meta = save_kb_to_disk(final_chunks, files_list)
                    st.session_state.chunks = final_chunks
                    st.session_state.kb_meta = meta
                    st.session_state.just_trained = True
                    st.rerun()

        if st.session_state.kb_meta is not None:
            if st.button(T["reset_kb_btn"], use_container_width=True):
                for fname in os.listdir(KB_DIR):
                    if fname != "sessions.json":
                        os.remove(os.path.join(KB_DIR, fname))
                del st.session_state["kb_initialized"]
                st.rerun()

    with st.expander(T["box_settings_title"], expanded=False):
        tau_ret = st.slider(T["tau_ret_label"], 0.0, 1.0, 0.42, 0.03, help=T["tau_ret_help"])
        tau_gen = st.slider(T["tau_gen_label"], 0.0, 1.0, 0.55, 0.05, help=T["tau_gen_help"])
        force_hallucination = st.checkbox(T["sim_hallucination"], value=False, help=T["sim_help"])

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

    st.divider()
    csv_report = generate_all_sessions_csv(st.session_state.sessions_data["sessions"])
    st.download_button(
        label=T["download_csv_btn"],
        data=csv_report,
        file_name=f"RAG_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        use_container_width=True
    )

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
    st.success(T["train_success"])
    st.session_state.just_trained = False

st.divider()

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
Translate the user's question into formal Turkish legal terminology so it matches Turkish laws (such as Türk Medeni Kanunu, Türk Ceza Kanunu, İş Kanunu, Yabancılar ve Uluslararası Koruma Kanunu, Anayasa).

Examples:
- "در مورد اجازه کاری محصلان دوره ماستری در ترکیه چه قانونی است" -> "Türkiye'de yüksek lisans öğrencilerinin çalışma izni hakkı, yabancı öğrenci çalışma izni şartları, Madde 41"
- "رنگ بیرق ترکیه چگونه است" -> "Türkiye bayrağının rengi ve şekli nasıldır, beyaz ay yıldızlı al bayrak, Madde 3"
- "اجازه کاری چیست" -> "Çalışma izni nedir, yabancıların çalışma izni tanımı ve şartları"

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

        chat_prompt = f"""تو دستیار هوشمند «سیستم RAG حقوقی با خودداری دو مرحله‌ای» هستی.
{lang_inst}
اگر کاربر پرسید در چه مواردی می‌توانی همکاری کنی یا چه خدماتی داری، به‌صورت منظم و شماره‌گذاری‌شده توضیح بده که:
۱. پاسخ‌گویی دقیق به سؤالات حقوقی بر اساس منابع آموزش‌داده‌شده فعلی ({kb_files_desc})
۲. جستجوی چندزبانه (می‌توانید به دری/فارسی بپرسید و سیستم از قوانین ترکی پاسخ مستند می‌دهد)
۳. جلوگیری هوشمند از دروغ و توهم (اگر پاسخی در قوانین نباشد، به‌جای حدس زدن با مکانیزم دو مرحله‌ای اطلاع می‌دهد)
۴. امکان آپلود قوانین جدید و دریافت گزارش آزمایش‌ها
پیام کاربر: {query}"""
        chat_reply, active_model = call_chat_with_fallback(
            client,
            model_candidates,
            messages=[{"role": "user", "content": chat_prompt}],
            temperature=0.3
        )
        return True, (chat_reply or "سلام! چطور می‌توانم کمکتان کنم؟"), active_model
    return False, None, active_model

def run_two_stage_pipeline(query):
    client, model_candidates = get_groq_client_and_models()
    if client is None or not model_candidates:
        return {
            "decision": "ERROR", "final_answer": T["api_error"],
            "retrieved_doc": None, "ret_score": None, "draft_answer": None,
            "gen_score": None, "nli_label": None, "model_used": None, "expanded_query": None
        }

    chosen_model = model_candidates[0]
    try:
        if not force_hallucination:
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

        # جستجو هم با ترجمه ترکی و هم با سؤال اصلی در میان ۱۰ قطعه برتر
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

        if ret_prob < tau_ret:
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

        if force_hallucination:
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

        ragas_prompt = f"""You are a Ragas Faithfulness Evaluator.
Evaluate whether every factual claim in the Generated Answer is supported by the Given Context (accounting for accurate translation between Turkish legal text and Dari/Persian).
Any claim not supported by the Context must result in a low score (near 0.0).

Given Context:
{retrieved_doc}

Generated Answer:
{draft_answer}

Respond ONLY with valid JSON:
{{"faithfulness_score": 0.95, "verdict": "entailment"}}"""

        f_raw, chosen_model = call_chat_with_fallback(
            client,
            prioritized,
            messages=[{"role": "user", "content": ragas_prompt}],
            temperature=0.0
        )
        f_match = re.search(r'"faithfulness_score"\s*:\s*([0-9.]+)', f_raw)
        v_match = re.search(r'"verdict"\s*:\s*"([^"]+)"', f_raw)

        faith_score = float(f_match.group(1)) if f_match else 0.0
        faith_score = max(0.0, min(1.0, faith_score))
        verdict_label = v_match.group(1) if v_match else ("entailment" if faith_score >= tau_gen else "contradiction")

        if faith_score < tau_gen:
            return {
                "decision": "ABSTAINED_STAGE_2",
                "final_answer": T["abstain_2"],
                "retrieved_doc": retrieved_doc,
                "ret_score": ret_prob,
                "draft_answer": draft_answer,
                "gen_score": faith_score,
                "nli_label": verdict_label,
                "model_used": chosen_model,
                "expanded_query": expanded_query
            }

        return {
            "decision": "VERIFIED_ANSWER",
            "final_answer": draft_answer,
            "retrieved_doc": retrieved_doc,
            "ret_score": ret_prob,
            "draft_answer": draft_answer,
            "gen_score": faith_score,
            "nli_label": verdict_label,
            "model_used": chosen_model,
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

def render_clean_turn(entry):
    res = entry["result"]
    t_ret_used = entry.get("tau_ret", tau_ret)
    t_gen_used = entry.get("tau_gen", tau_gen)
    ts = entry.get("timestamp", "")

    with st.chat_message("user"):
        st.write(entry["query"])
        if ts:
            st.caption(f"🕒 {ts}")

    with st.chat_message("assistant"):
        if res["decision"] == "CONVERSATIONAL_CHAT":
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

        if res["decision"] not in ("CONVERSATIONAL_CHAT", "ERROR"):
            with st.expander(T["xray_expander"], expanded=False):
                c1, c2, c3 = st.columns(3)
                if res["ret_score"] is not None:
                    c1.metric(T["metric_ret"], f"{res['ret_score']:.3f}", f"{T['threshold_prefix']} {t_ret_used}")
                if res["gen_score"] is not None:
                    c2.metric(T["metric_gen"], f"{res['gen_score']:.3f}", f"{T['threshold_prefix']} {t_gen_used}")
                    c3.caption(f"LLM: `{res.get('model_used', '-')}`\n\n{T['nli_prefix']} `{res.get('nli_label', '-')}`")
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

query = st.chat_input(T["chat_placeholder"])

if query:
    with st.spinner(T["spinner_process"]):
        result = run_two_stage_pipeline(query)

    if len(active_session["messages"]) == 0:
        active_session["title"] = query[:32] + ("..." if len(query) > 32 else "")

    new_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query": query,
        "tau_ret": tau_ret,
        "tau_gen": tau_gen,
        "result": result
    }
    active_session["messages"].append(new_entry)
    save_sessions_data(st.session_state.sessions_data)
    st.rerun()
