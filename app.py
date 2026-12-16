"""Локальный интерфейс к воспроизводимому анализу."""
import streamlit as st
import re
st.set_page_config(page_title="汉阶 HanStep",page_icon="📚")
st.title("汉阶 HanStep")
st.caption("Китайский для чтения · HSK 1–6")

@st.cache_resource(show_spinner="Подготовка корпуса и моделей. Первый запуск занимает несколько минут…")
def load():
    import analysis
    return analysis

a=load()
find,analyze=st.tabs(["Подбор текстов","Оценка сложности"])
with find:
    st.write("Выберите уровень и введите тему по-китайски.")
    level=st.select_slider("Уровень HSK",options=list(range(1,7)),value=3)
    themes={"Путешествия":"旅游 旅行 酒店 飞机","Учёба":"学习 学校 老师","Еда":"吃饭 饭店 水果","Работа":"工作 公司 经理","Свой запрос":""}
    topic=st.selectbox("Тема",list(themes))
    q=st.text_input("Ключевые слова",themes[topic],key=topic,max_chars=120)
    if re.search('[一-鿿]',q):
        hits=a.recommend(level,q)
        if hits.empty:
            st.info("Совпадений нет. Попробуйте другое слово или уровень.")
        for r in hits.itertuples():
            st.divider()
            st.caption(f"HSK {level}  /  CTRDG train № {r.line}  /  Сходство {r.score:.3f}")
            st.text(r.text)
    else:
        st.info("Добавьте китайские иероглифы.")
    st.caption("Уровень берём из корпуса. Сходство TF-IDF отражает совпадение слов с запросом.")
with analyze:
    t=st.text_area("Текст на китайском языке","你怎么没吃我给你买的蛋糕呢？太甜了，你吃吧。",max_chars=3000)
    if re.search('[一-鿿]',t):
        x,w=a.features(t)
        st.metric("Прогноз модели AB",f"HSK {a.predict(t)}")
        st.write(f"Иероглифов: {x['chars']}. Доля слов HSK 1–2: {x['basic']:.1%}. Вне словаря: {x['OOV']:.1%}.")
        st.text(" / ".join(w[:35]))
        st.caption("Модель оценивает материал, а не владение языком. Короткие фразы могут получить заниженный уровень.")
    else:
        st.info("Введите текст с иероглифами.")
