#streamlit run LgbmApp.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
# Настройка страницы
st.set_page_config(page_title="Диабет", layout="centered")
# Заголовок
st.title("Предсказание гемоглобина в крови")
st.markdown("Введите ваши показания из анализа мочи, и модель оценит **гемоглобин в вашей крови**.")
# Загрузка обученной модели и скалера
@st.cache_resource  # кэшируем, чтобы не перезагружать при каждом взаимодействии
def load_artifacts():
    model = joblib.load("model(LightGBM).joblib")
    return model
try:
    model = load_artifacts()
    X_test = pd.read_csv('xtest.csv')
    st.success("Модель загружена")
except FileNotFoundError:
    st.error("Файлы модели не найден.")
    st.stop()
# Интерфейс ввода данных — используем форму для удобства
st.header("Введите показатели")
with st.form("diabetes_form"):
    sg = st.slider("Относительная плотность мочи", min_value=1.005, max_value=1.025,
                    value=1.010, step=0.005, format="%0.3f")
    col1, col2 = st.columns(2)
    with col1:
        al = st.number_input("Уровень альбумина в моче", min_value=0, max_value=4, value=1)
        htn = st.radio(
            "Болеете ли вы гипертонией?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True
        )
        ap = st.radio(
            "Как вы оцениваете свой аппетит?",
            options=[0, 1],
            format_func=lambda x: "Хороший" if x == 0 else "Плохой",
            index=0,
            horizontal=True
        )
    with col2:
        pcc = st.radio(
            "Присутствуют ли гнойные скопления в моче?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True
        )
        dm = st.radio(
            "Болеете ли вы диабетом?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True
        )
        an = st.radio(
            "Болеете ли вы анемией?",
            options=[0, 1],
            format_func=lambda x: "Нет" if x == 0 else "Да",
            index=1,
            horizontal=True
        )
    user_inputs = [sg, al, pcc, htn, dm, ap, an]
    # Кнопка отправки формы
    submitted = st.form_submit_button("Предсказать гемоглобин")
# Предсказание при отправке формы
if submitted:

    input = np.array(user_inputs).reshape(1, -1)
    prediction = model.predict(input)[0]*10
    # Вывод результата
    st.subheader("Результат предсказания")
    st.metric(label="Показатель гемоглобина в крови (г/мл)", value=f"{prediction:.2f}")

    if prediction < 120:
        st.error("Пониженный гемоглобин")
    elif prediction < 150:
        st.success(" Гемоглобин в норме")
    else:
        st.error("Повышенный гемоглобин")
    st.subheader("Интерпретация принятого решения")
    name_t = ['Плотность мочи', 'Альбумин','Гнойные скопления','Гепртония','Диабет','Аппетит','Анемия']
    explainer = shap.Explainer(model, X_test, feature_names=name_t)
    shap_values = explainer(input)
    shap.plots.waterfall(shap_values[0])
    fig = plt.gcf()
    st.pyplot(fig)
else:
    st.info("Заполните форму и нажмите 'Предсказать'.")
