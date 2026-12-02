"""Streamlit-застосунок: виявлення фішингових URL нейромережею."""
import html

import pandas as pd
import streamlit as st

from phishing_detector.config import MODEL_PATH, REPORTS_DIR, ModelConfig, TrainConfig
from phishing_detector.data_loader import DatasetLoader
from phishing_detector.features import URLFeatureAnalyzer
from phishing_detector.pipeline import TrainingPipeline
from phishing_detector.predictor import PhishingPredictor
from style import apply_style

st.set_page_config(page_title="Виявлення фішингових URL", layout="wide")
apply_style()

PLACEHOLDER = "Оберіть приклад"
EXAMPLES = {
    "Легітимний: Wikipedia": "https://www.wikipedia.org/wiki/Neural_network",
    "Легітимний: GitHub": "https://github.com/pytorch/pytorch",
    "Легітимний: Google Accounts": "https://accounts.google.com/signin/v2/identifier",
    "Підозрілий: бренд у піддомені": "http://paypal.com.secure-login-verify.xyz/update-account.php?id=83af92c1",
    "Підозрілий: підміна символів": "http://paypa1-account-verify.top/login.php",
    "Підозрілий: IP-адреса": "http://192.168.44.12:8080/wp-includes/secure/login.php",
    "Підозрілий: символ @": "https://google.com@free-gift-claim.tk/auth",
    "Підозрілий: безкоштовний хостинг": "https://monobank-security-x7k2q.weebly.com/signin",
}


def label(text: str) -> None:
    st.markdown(f'<div class="label">{html.escape(text)}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_predictor(mtime: float) -> PhishingPredictor:
    return PhishingPredictor.load(MODEL_PATH)


def get_predictor():
    if not MODEL_PATH.exists():
        return None
    return load_predictor(MODEL_PATH.stat().st_mtime)


def training_form(key: str):
    """Форма навчання/перенавчання моделі прямо в застосунку."""
    with st.form(key):
        source = st.radio("Джерело даних", ["Синтетичний набір", "Власний CSV"], horizontal=True)
        n_samples = st.number_input("Розмір синтетичного набору", 2000, 200000, 20000, step=2000)
        epochs = st.slider("Кількість епох", 2, 30, 8)
        csv_file = st.file_uploader("CSV зі стовпцями url та label", type=["csv"])
        invert = st.checkbox("Інвертувати мітки (у CSV 1 означає легітимний)")
        submitted = st.form_submit_button("Навчити модель")

    if not submitted:
        return
    try:
        if source == "Власний CSV":
            if csv_file is None:
                st.error("Завантажте CSV-файл.")
                return
            df = DatasetLoader.load_csv(csv_file, invert_labels=invert)
        else:
            df = DatasetLoader.synthetic(int(n_samples))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не вдалося підготувати дані: {exc}")
        return

    bar = st.progress(0.0, text="Починаємо")

    def cb(frac: float, msg: str):
        bar.progress(min(max(frac, 0.0), 1.0), text=msg)

    TrainingPipeline(ModelConfig(), TrainConfig(epochs=int(epochs))).run(df, progress_callback=cb)
    st.session_state["just_trained"] = True
    st.rerun()


def importance_html(pairs) -> str:
    """Карта символів: теплий червоний підвищує підозру, зелений знижує."""
    if not pairs:
        return ""
    max_abs = max(abs(v) for _, v in pairs) or 1.0
    spans = []
    for ch, v in pairs:
        a = min(1.0, abs(v) / max_abs) * 0.75
        color = f"rgba(241,94,108,{a:.2f})" if v > 0 else f"rgba(30,215,96,{a:.2f})"
        spans.append(f'<span style="background-color:{color};">{html.escape(ch)}</span>')
    return '<div class="chars">' + "".join(spans) + "</div>"


def verdict_box(is_phishing: bool, prob: float) -> None:
    cls = "bad" if is_phishing else "good"
    title = "Ймовірно фішинг" if is_phishing else "Схоже на легітимну адресу"
    st.markdown(
        f'<div class="verdict {cls}"><div class="verdict-title">{title}</div>'
        f'<div class="verdict-sub">Ймовірність фішингу: {prob:.1%}</div></div>'
        f'<div class="bar"><span style="width:{prob * 100:.1f}%"></span></div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ сторінка
st.markdown(
    '<div class="page-title">Виявлення фішингових URL-адрес</div>'
    '<div class="page-sub">Нейромережа CNN + BiLSTM + Attention аналізує адресу посимвольно, '
    'без ручних ознак.</div>',
    unsafe_allow_html=True,
)

predictor = get_predictor()

if st.session_state.pop("just_trained", False):
    st.success("Модель навчено та збережено.")

if predictor is None:
    st.warning("Навченої моделі ще немає. Навчіть її тут (кілька хвилин на CPU) "
               "або виконайте у терміналі команду python train.py.")
    training_form("train_first")
    st.stop()

with st.sidebar:
    st.header("Налаштування")
    threshold = st.slider("Поріг класифікації", 0.05, 0.95, float(predictor.threshold), 0.05,
                          help="Якщо ймовірність фішингу не менша за поріг, адреса вважається фішинговою.")
    st.caption("Менший поріг: менше пропущених загроз, але більше хибних тривог.")
    n_par = sum(p.numel() for p in predictor.model.parameters())
    st.metric("Параметрів моделі", f"{n_par:,}".replace(",", " "))
    with st.expander("Перенавчити модель"):
        training_form("retrain")

tab_check, tab_batch, tab_metrics, tab_about = st.tabs(
    ["Перевірка URL", "Пакетна перевірка", "Якість моделі", "Про метод"]
)

# ---------------------------------------------------------- перевірка одного URL
with tab_check:
    def _fill_example():
        choice = st.session_state.get("example_select")
        if choice and choice != PLACEHOLDER:
            st.session_state["url_input"] = EXAMPLES[choice]

    label("Приклади")
    st.selectbox("Приклади", [PLACEHOLDER] + list(EXAMPLES), key="example_select",
                 on_change=_fill_example, label_visibility="collapsed")
    label("Адреса для перевірки")
    url = st.text_input("Адреса", key="url_input", placeholder="https://example.com/login",
                        label_visibility="collapsed")

    if st.button("Перевірити", type="primary") and url.strip():
        res = predictor.predict(url, threshold=threshold)
        left, right = st.columns([1, 2], gap="large")
        with left:
            verdict_box(res["is_phishing"], res["probability"])
        with right:
            label("Внесок символів у рішення")
            st.markdown('<div class="legend">Метод оклюзії.'
                        '<span class="sw" style="background:rgba(241,94,108,.8)"></span>підвищує підозру'
                        '<span class="sw" style="background:rgba(30,215,96,.8)"></span>знижує</div>',
                        unsafe_allow_html=True)
            st.markdown(importance_html(predictor.explain(url)), unsafe_allow_html=True)

        label("Ознаки адреси (довідково, модель їх не використовує)")
        st.dataframe(pd.DataFrame(URLFeatureAnalyzer().analyze(url)), hide_index=True)

# ---------------------------------------------------------- пакетна перевірка
with tab_batch:
    st.write("Завантажте CSV зі стовпцем url або вставте список адрес, по одній у рядок.")
    up = st.file_uploader("CSV-файл", type=["csv"], key="batch_csv")
    text = st.text_area("Або список адрес", height=150, key="batch_text")

    urls = []
    if up is not None:
        try:
            bdf = pd.read_csv(up)
            col = next((c for c in bdf.columns if c.lower().strip() in ("url", "urls", "link")), bdf.columns[0])
            urls = bdf[col].astype(str).tolist()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Не вдалося прочитати CSV: {exc}")
    elif text.strip():
        urls = [u.strip() for u in text.splitlines() if u.strip()]

    if urls and st.button("Перевірити всі", type="primary"):
        urls = urls[:20000]
        probs = predictor.predict_proba(urls)
        out = pd.DataFrame({
            "URL": urls,
            "Ймовірність фішингу": probs.round(4),
            "Вердикт": ["Фішинг" if p >= threshold else "Легітимний" for p in probs],
        })
        st.metric("Знайдено фішингових", f"{int((probs >= threshold).sum())} із {len(urls)}")
        st.dataframe(out, hide_index=True,
                     column_config={"Ймовірність фішингу": st.column_config.ProgressColumn(
                         "Ймовірність фішингу", min_value=0.0, max_value=1.0, format="%.3f")})
        st.download_button("Завантажити результати (CSV)", out.to_csv(index=False).encode("utf-8"),
                           file_name="predictions.csv", mime="text/csv")

# ---------------------------------------------------------- метрики
with tab_metrics:
    meta = predictor.metadata
    m = meta.get("metrics") or {}
    if m:
        label("Метрики на тестовій вибірці")
        cols = st.columns(5)
        cols[0].metric("Accuracy", f"{m['accuracy']:.4f}")
        cols[1].metric("Precision", f"{m['precision']:.4f}")
        cols[2].metric("Recall", f"{m['recall']:.4f}")
        cols[3].metric("F1", f"{m['f1']:.4f}")
        cols[4].metric("ROC AUC", f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "н/д")
        info = meta.get("dataset_info") or {}
        if info:
            st.caption(f"Набір даних: {info['total']} адрес (навчання {info['train']}, валідація {info['val']}, "
                       f"тест {info['test']}), частка фішингу {info['phishing_share']:.1%}. "
                       f"Навчено: {meta.get('trained_at', 'невідомо')}.")
    img_cols = st.columns(3)
    for col, (fname, cap) in zip(img_cols, [("training_history.png", "Криві навчання"),
                                            ("confusion_matrix.png", "Матриця помилок"),
                                            ("roc_curve.png", "ROC-крива")]):
        path = REPORTS_DIR / fname
        if path.exists():
            col.image(str(path), caption=cap)

# ---------------------------------------------------------- про метод
with tab_about:
    st.markdown("""                                                                                                                             
### Архітектура
```
URL, нормалізація, символьні індекси, Embedding
    три паралельні Conv1D (ядра 3, 5, 7) і BatchNorm                                                                                                        
    BiLSTM
    attention-pooling разом із max-pooling
    Dense, Sigmoid (ймовірність фішингу)
```
* Згорткові шари виділяють локальні фрагменти адреси (`paypa`, `-login`, `.com.`, `xn--`).
* BiLSTM враховує порядок і контекст частин адреси: домен, шлях, параметри.
* Attention і max-pooling збирають підсумок по всій послідовності.
* Пояснення будується методом оклюзії: символи по черзі маскуються, і вимірюється зміна ймовірності.

### Обмеження
Модель бачить лише текст адреси: вміст сторінки, вік домену чи сертифікат вона не аналізує.
Результат є оцінкою ймовірності, а не гарантією безпеки. Якість залежить від навчального набору,
тому для достовірних результатів потрібні реальні дані (PhishTank, OpenPhish, Tranco).
""")
