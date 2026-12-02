"""Оформлення сторінки Streamlit у стилі Spotify: чорна тема, зелений акцент, круглі кнопки."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #000000;
    --side: #000000;
    --card: #0d0d0d;
    --card-hover: #1a1a1a;
    --field: #141414;
    --line: #1f1f1f;
    --text: #ffffff;
    --sub: #b3b3b3;
    --green: #1ed760;
    --green-hover: #3be477;
    --bad: #f15e6c;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg);
    color: var(--text);
    font-family: "Circular Std", "Inter", "Helvetica Neue", Arial, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1100px;
    padding-top: 2.6rem;
    padding-bottom: 4rem;
}

/* Заголовок сторінки */
.page-title {
    font-size: 2.7rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
    color: var(--text);
}
.page-sub {
    margin: .6rem 0 1.8rem 0;
    color: var(--sub);
    font-size: 1rem;
}
.label {
    font-size: .8rem;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: var(--sub);
    margin: 1.4rem 0 .5rem 0;
}
h2, h3, h4 { font-weight: 700; letter-spacing: -0.02em; color: var(--text); }

/* Бічна панель */
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h2 { font-size: 1.3rem; font-weight: 800; }

/* Вкладки у вигляді круглих «чипів» */
.stTabs [data-baseweb="tab-list"] { gap: .5rem; border-bottom: none; }
.stTabs [data-baseweb="tab"] {
    background: var(--card-hover);
    border-radius: 500px;
    padding: .4rem 1.1rem;
    height: auto;
    color: var(--text);
    font-size: .9rem;
    font-weight: 600;
}
.stTabs [data-baseweb="tab"]:hover { background: #2a2a2a; }
.stTabs [aria-selected="true"] { background: var(--text); color: #000000; }
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none; }

/* Кнопки: основна зелена, інші з контуром */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: 500px;
    border: 1px solid #727272;
    background: transparent;
    color: var(--text);
    font-weight: 700;
    padding: .5rem 1.6rem;
    box-shadow: none;
    transition: transform .08s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    border-color: var(--text);
    color: var(--text);
    transform: scale(1.04);
}
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--green) !important;
    border: none !important;
    color: #000000 !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background: var(--green-hover) !important;
    transform: scale(1.04);
}

/* Поля введення */
.stTextInput input,
.stNumberInput input {
    background: var(--field);
    border: 1px solid transparent;
    border-radius: 500px;
    padding-left: 1.1rem;
    color: var(--text);
}
.stTextArea textarea {
    background: var(--field);
    border: 1px solid transparent;
    border-radius: 12px;
    color: var(--text);
}
[data-baseweb="select"] > div {
    background: var(--field);
    border: 1px solid transparent;
    border-radius: 500px;
}
.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus { border-color: var(--text); box-shadow: none; }
[data-testid="stFileUploaderDropzone"] {
    background: var(--card);
    border: 1px dashed #3a3a3a;
    border-radius: 12px;
}

/* Картки метрик */
[data-testid="stMetric"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    transition: background .15s ease;
}
[data-testid="stMetric"]:hover { background: var(--card-hover); }
[data-testid="stMetricLabel"] p {
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: var(--sub);
}
[data-testid="stMetricValue"] { font-weight: 800; letter-spacing: -0.02em; }

/* Вердикт */
.verdict {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 1.1rem 1.2rem;
    margin-bottom: .8rem;
}
.verdict-title { font-size: 1.4rem; font-weight: 800; letter-spacing: -0.02em; }
.verdict.bad .verdict-title  { color: var(--bad); }
.verdict.good .verdict-title { color: var(--green); }
.verdict-sub { color: var(--sub); font-size: .9rem; margin-top: .25rem; }

/* Смуга ймовірності, як індикатор відтворення */
.bar { height: 4px; background: #333333; border-radius: 2px; margin: .2rem 0 1.2rem 0; }
.bar > span { display: block; height: 100%; background: var(--green); border-radius: 2px; }

/* Карта внеску символів */
.chars {
    border: 1px solid var(--line);
    font-family: Consolas, "Courier New", monospace;
    font-size: 1.1rem;
    line-height: 2;
    word-break: break-all;
    background: var(--card);
    border-radius: 10px;
    padding: .8rem 1rem;
}
.chars span { border-radius: 2px; }
.legend { font-size: .85rem; color: var(--sub); margin-bottom: .5rem; }
.legend .sw {
    display: inline-block; width: .8rem; height: .8rem;
    margin: 0 .3rem -1px .8rem; border-radius: 50%;
}

/* Прогрес навчання, експандер, таблиці */
[data-testid="stProgress"] div[role="progressbar"] > div { background-color: var(--green); }
[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--line); border-radius: 10px; }
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
hr { border-color: var(--line); }

/* Тонкий темний скролбар */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #2e2e2e; border-radius: 5px; }
::-webkit-scrollbar-track { background: transparent; }
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
