# Обновлённая версия LgbmApp.py: UI на Streamlit, предсказания — через REST API
# (модель больше не загружается локально, все расчёты выполняет ML-сервис FastAPI).
#
# Локальный запуск:   streamlit run ui/app.py
# В контейнере:       запускается сервисом ui из docker-compose.yml
#
# Конфигурация через переменные окружения:
#   API_URL — базовый адрес ML-сервиса (по умолчанию http://localhost:8000)
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Диабет", layout="centered")
st.title("Предсказание гемоглобина в крови")
st.markdown(
    "Введите ваши показания из анализа мочи, и модель оценит **гемоглобин в вашей крови**."
)


@st.cache_resource(show_spinner="Проверяю доступность ML-сервиса...")
def check_api() -> tuple[bool, str]:
    """Проверяет, что ML-сервис доступен и модель загружена."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return data.get("model_loaded", False), data.get("status", "unknown")
    except requests.RequestException as err:
        return False, str(err)


ok, info = check_api()
if ok:
    st.success(f"ML-сервис доступен: `{API_URL}` (статус: {info})")
else:
    st.error(
        f"Не удалось подключиться к ML-сервису `{API_URL}`: {info}. "
        "Убедитесь, что сервис запущен (docker compose up)."
    )
    st.stop()

st.header("Введите показатели")
with st.form("diabetes_form"):
    sg = st.slider(
        "Относительная плотность мочи",
        min_value=1.005,
        max_value=1.025,
        value=1.010,
        step=0.005,
        format="%0.3f",
    )
    col1, col2 = st.columns(2)
    with col1:
        al = st.number_input(
            "Уровень альбумина в моче", min_value=0, max_value=4, value=1
        )
        htn = st.radio(
            "Болеете ли вы гипертонией?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True,
        )
        ap = st.radio(
            "Как вы оцениваете свой аппетит?",
            options=[0, 1],
            format_func=lambda x: "Хороший" if x == 0 else "Плохой",
            index=0,
            horizontal=True,
        )
    with col2:
        pcc = st.radio(
            "Присутствуют ли гнойные скопления в моче?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True,
        )
        dm = st.radio(
            "Болеете ли вы диабетом?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True,
        )
        an = st.radio(
            "Болеете ли вы анемией?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True,
        )

    payload = {
        "specific_gravity": float(sg),
        "albumin": int(al),
        "pus_cell_clumps": int(pcc),
        "hypertension": int(htn),
        "diabetes_mellitus": int(dm),
        "appetite": int(ap),
        "aanemia": int(an),
    }

    submitted = st.form_submit_button("Предсказать гемоглобин")

if submitted:
    try:
        with st.spinner("Отправляю запрос в ML-сервис..."):
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            resp.raise_for_status()
            prediction = float(resp.json()["prediction"])
    except requests.HTTPError as err:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except ValueError:
            pass
        st.error(f"Сервис вернул ошибку {resp.status_code}: {detail or err}")
        st.stop()
    except requests.RequestException as err:
        st.error(f"Ошибка соединения с ML-сервисом: {err}")
        st.stop()

    st.subheader("Результат предсказания")
    st.metric(
        label="Показатель гемоглобина в крови (г/л)", value=f"{prediction:.2f}"
    )

    if prediction < 120:
        st.error("Пониженный гемоглобин")
    elif prediction <= 150:
        st.success("Гемоглобин в норме")
    else:
        st.error("Повышенный гемоглобин")

    st.subheader("Исходные признаки запроса")
    name_t = [
        "Плотность мочи",
        "Альбумин",
        "Гнойные скопления",
        "Гипертония",
        "Диабет",
        "Аппетит",
        "Анемия",
    ]
    st.dataframe(
        pd.DataFrame(
            {"Признак": name_t, "Значение": list(payload.values())}
        ),
        hide_index=True,
        width="stretch",
    )
else:
    st.info("Заполните форму и нажмите 'Предсказать'.")
