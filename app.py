import json
import re
import unicodedata
import zipfile
from pathlib import Path
import gdown
import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(
    page_title="AraZAT | كاشف النصوص العربية",
    page_icon="🔍",
    layout="centered",
)

# تنسيق دعم الكتابة العربية RTL
st.markdown("""
<style>
    .stTextArea textarea, .stMarkdown, h1, h2, h3, p, div {
        direction: rtl;
        text-align: right;
    }
    .stProgress > div > div > div > div {
        direction: ltr;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# حط هنا الـ File ID بتاع ملف AraZAT_XLMR_Model.zip من الدرايف
ZIP_FILE_ID = "1j2hVNg7DQRBqD24VGhqLEAYPGKtacqdv"
# ==========================================================

CACHE_DIR = Path("model_cache")
ZIP_PATH = CACHE_DIR / "AraZAT_XLMR_Model.zip"

@st.cache_resource
def load_detector():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    # البحث عن مجلد final_model أو فك ضغط الـ ZIP لو مش موجود
    model_dirs = list(CACHE_DIR.rglob("final_model"))
    if not model_dirs:
        if not ZIP_PATH.exists():
            url = f"https://drive.google.com/uc?id={ZIP_FILE_ID}"
            gdown.download(url, str(ZIP_PATH), quiet=False)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(CACHE_DIR)
        if ZIP_PATH.exists():
            ZIP_PATH.unlink()  # مسح الملف المضغوط لتوفير المساحة
        model_dirs = list(CACHE_DIR.rglob("final_model"))

    final_model_dir = model_dirs[0]
    config_files = list(CACHE_DIR.rglob("chunking_and_training_config.json"))
    
    with open(config_files[0], "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(final_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(final_model_dir).to(device)
    model.eval()
    return tokenizer, model, cfg, device

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip()

def analyze_text(raw_text: str, tokenizer, model, cfg, device, custom_threshold: float):
    cleaned = clean_text(raw_text)
    encoded = tokenizer(
        cleaned,
        max_length=cfg["chunk_max_length"],
        stride=cfg["chunk_overlap"],
        truncation=True,
        return_overflowing_tokens=True,
        padding=False,
        return_attention_mask=True,
    )

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    use_amp = (device.type == "cuda")
    all_probs = []

    with torch.no_grad():
        for i in range(0, len(encoded["input_ids"]), 8):
            b_ids = encoded["input_ids"][i:i+8]
            b_msk = encoded["attention_mask"][i:i+8]
            m_len = max(len(x) for x in b_ids)

            ids_t = torch.tensor([x + [pad_id]*(m_len - len(x)) for x in b_ids], device=device)
            msk_t = torch.tensor([x + [0]*(m_len - len(x)) for x in b_msk], device=device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(input_ids=ids_t, attention_mask=msk_t).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                all_probs.append(probs)

    doc_probs = np.vstack(all_probs).mean(axis=0)
    p_human, p_pure_ai, p_polished = float(doc_probs[0]), float(doc_probs[1]), float(doc_probs[2])
    p_non_human = p_pure_ai + p_polished

    if p_non_human < custom_threshold:
        verdict = "Human-Written (نص بشري صافي)"
        status = "success"
    elif p_polished >= p_pure_ai:
        verdict = "AI-Polished (نص بشري مُحسّن بالـ AI)"
        status = "warning"
    else:
        verdict = "Pure AI-Generated (نص مُولّد بالكامل بالـ AI)"
        status = "error"

    return {
        "verdict": verdict,
        "status": status,
        "chunks": len(encoded["input_ids"]),
        "words": len(cleaned.split()),
        "p_human": p_human,
        "p_pure_ai": p_pure_ai,
        "p_polished": p_polished,
        "p_non_human": p_non_human,
    }

# --- واجهة المستخدم ---
st.title("🔍 نظام AraZAT لكشف النصوص العربية")
st.caption("نموذج XLM-RoBERTa ثلاثي التصنيف (بشري / مولد بالكامل / مُحسّن بالذكاء الاصطناعي)")

with st.spinner("جاري تجهيز النموذج..."):
    tokenizer, model, cfg, device = load_detector()

with st.sidebar:
    st.header("⚙️ إعدادات الفحص")
    threshold = st.slider(
        "عتبة اكتشاف الذكاء الاصطناعي (Threshold)",
        min_value=0.10,
        max_value=0.90,
        value=float(round(cfg["optimal_non_human_threshold"], 2)),
        step=0.05,
        help="القيمة الافتراضية هي العتبة المثلى المحسوبة أثناء التقييم."
    )

user_input = st.text_area(
    "أدخل النص العربي المراد فحصه (يدعم النصوص الطويلة بدون قص):",
    height=220,
    placeholder="اكتب أو الصق النص العربي هنا..."
)

if st.button("🚀 فحص النص الآن", type="primary", use_container_width=True):
    if not user_input.strip():
        st.warning("من فضلك أدخل نصاً أولاً.")
    else:
        with st.spinner("جاري تحليل النص..."):
            res = analyze_text(user_input, tokenizer, model, cfg, device, threshold)

        st.subheader("النتيجة النهائية")
        if res["status"] == "success":
            st.success(f"**{res['verdict']}**")
        elif res["status"] == "warning":
            st.warning(f"**{res['verdict']}**")
        else:
            st.error(f"**{res['verdict']}**")

        c1, c2, c3 = st.columns(3)
        c1.metric("إجمالي تدخل AI", f"{res['p_non_human']*100:.1f}%")
        c2.metric("عدد الكلمات", res["words"])
        c3.metric("عدد المقاطع (Chunks)", res["chunks"])

        st.markdown("---")
        st.subheader("تفصيل الاحتمالات (Confidence Scores)")

        st.write(f"**1. نص بشري (Human):** {res['p_human']*100:.2f}%")
        st.progress(min(max(res["p_human"], 0.0), 1.0))

        st.write(f"**2. مُحسّن بالـ AI (AI-Polished):** {res['p_polished']*100:.2f}%")
        st.progress(min(max(res["p_polished"], 0.0), 1.0))

        st.write(f"**3. مُولّد بالكامل بالـ AI (Pure AI):** {res['p_pure_ai']*100:.2f}%")
        st.progress(min(max(res["p_pure_ai"], 0.0), 1.0))