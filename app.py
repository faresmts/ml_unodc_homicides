from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import numpy as np


DATA_PATH = Path(__file__).parent / "data_cts_intentional_homicide.xlsx"

st.set_page_config(
    page_title="Predição de Homicídios - Trabalho 01",
    page_title="Predição de Homicídios - Trabalho 01",
    page_icon="📊",
    layout="wide",
)

st.title("Data App: Predição de Homicídios")


@st.cache_data
def load_complete_data():
    data_frame = pd.read_excel(
        DATA_PATH,
        sheet_name="data_cts_intentional_homicide",
        engine="openpyxl",
        header=2,
    )
    return data_frame


df_homicide = load_complete_data()

st.dataframe(df_homicide, use_container_width=True)


st.sidebar.header("⚙️ Configurações da Regressão")

analysis_type = st.sidebar.radio(
    "Selecione o escopo da predição:",
    options=["Por País (Valor Absoluto)", "Taxa Global (Por 100 mil hab.)"],
)

if analysis_type == "Por País (Valor Absoluto)":
    df_countries = df_homicide[df_homicide["Unit of measurement"] == "Counts"]
    country_list = sorted(df_countries["Country"].unique())

    default_index = (
        country_list.index("Brazil") if "Brazil" in country_list else 0
    )
    selected_country = st.sidebar.selectbox(
        "Selecione o País:", country_list, index=default_index
    )

    df_filtered = df_homicide[
        (df_homicide["Country"] == selected_country)
        & (df_homicide["Indicator"] == "Victims of intentional homicide")
        & (df_homicide["Unit of measurement"] == "Counts")
        & (df_homicide["Dimension"] == "Total")
        & (df_homicide["Sex"] == "Total")
        & (df_homicide["Age"] == "Total")
    ].sort_values("Year")

    unit_label = "Contagem Absoluta"
    chart_title = f"Tendência e Predição de Homicídios: {selected_country} (Absoluto)"
else: 
    df_filtered = df_homicide[
        (df_homicide["Indicator"] == "Victims of intentional homicide")
        & (df_homicide["Unit of measurement"] == "Rate per 100,000 population")
        & (df_homicide["Dimension"] == "Total")
        & (df_homicide["Sex"] == "Total")
        & (df_homicide["Age"] == "Total")
    ].sort_values("Year")

    df_filtered = df_filtered.groupby("Year")["VALUE"].mean().reset_index()

    unit_label = "Taxa por 100k hab."
    chart_title = "Tendência e Predição da Taxa Média Global de Homicídios"


polynomial_order = st.sidebar.slider(
    "Ordem do Polinômio (P)", min_value=1, max_value=3, value=1
)

# Método Ordinary Least Squares (OLS)

if not df_filtered.empty and len(df_filtered) > polynomial_order:
    
    years_hist = df_filtered["Year"].values
    y_hist = df_filtered["VALUE"].values.reshape(-1, 1)

    X_matrix = np.ones((len(years_hist), 1))
    for i in range(1, polynomial_order + 1):
        X_matrix = np.hstack((X_matrix, (years_hist**i).reshape(-1, 1)))

    weights = np.linalg.inv(X_matrix.T @ X_matrix) @ X_matrix.T @ y_hist

    years_pred = np.array([2023, 2024, 2025, 2026])
    X_pred = np.ones((len(years_pred), 1))
    for i in range(1, polynomial_order + 1):
        X_pred = np.hstack((X_pred, (years_pred**i).reshape(-1, 1)))
    
    y_pred = X_pred @ weights


    column_left, column_right = st.columns([1, 2])

# Plotagem dos resultados
    with column_left:
        st.subheader("Valores Preditos")

        is_absolute = "Absoluto" in analysis_type

        first_pred_year = int(years_pred.min())
        years_table = np.concatenate(
            [np.arange(first_pred_year - 3, first_pred_year), years_pred]
        )

        pred_lookup = {
            int(year): (int(val) if is_absolute else round(float(val), 2))
            for year, val in zip(years_pred, y_pred.flatten())
        }
        pred_values = [pred_lookup.get(int(year), np.nan) for year in years_table]

        real_lookup = df_filtered.set_index("Year")["VALUE"]
        real_values = []
        for year in years_table:
            if year in real_lookup.index:
                val = real_lookup.loc[year]
                real_values.append(int(val) if is_absolute else round(float(val), 2))
            else:
                real_values.append(np.nan)

        df_results = pd.DataFrame(
            {
                "Ano": years_table,
                f"Predição ({unit_label})": pred_values,
                f"Valor Real ({unit_label})": real_values,
            }
        )
        st.dataframe(
            df_results,
            use_container_width=True,
            hide_index=True,
            column_config={"Ano": st.column_config.NumberColumn("Ano", format="%d")},
        )

        last_year_real = years_hist[-1]
        last_value_real = y_hist[-1][0]
        st.metric(
            label=f"Último Registro Real ({last_year_real})",
            value=(
                f"{int(last_value_real):,}"
                if "Absoluto" in analysis_type
                else f"{last_value_real:.2f}"
            ),
st.title("📊 Data App: Predição de Homicídios")


@st.cache_data
def load_complete_data():
    data_frame = pd.read_excel(
        DATA_PATH,
        sheet_name="data_cts_intentional_homicide",
        engine="openpyxl",
        header=2,
    )
    return data_frame


df_homicide = load_complete_data()

st.dataframe(df_homicide, use_container_width=True)


st.sidebar.header("⚙️ Configurações da Regressão")

analysis_type = st.sidebar.radio(
    "Selecione o escopo da predição:",
    options=["Por País (Valor Absoluto)", "Taxa Global (Por 100 mil hab.)"],
)

if analysis_type == "Por País (Valor Absoluto)":
    df_countries = df_homicide[df_homicide["Unit of measurement"] == "Counts"]
    country_list = sorted(df_countries["Country"].unique())

    default_index = (
        country_list.index("Brazil") if "Brazil" in country_list else 0
    )
    selected_country = st.sidebar.selectbox(
        "Selecione o País:", country_list, index=default_index
    )

    df_filtered = df_homicide[
        (df_homicide["Country"] == selected_country)
        & (df_homicide["Indicator"] == "Victims of intentional homicide")
        & (df_homicide["Unit of measurement"] == "Counts")
        & (df_homicide["Dimension"] == "Total")
        & (df_homicide["Sex"] == "Total")
        & (df_homicide["Age"] == "Total")
    ].sort_values("Year")

    unit_label = "Contagem Absoluta"
    chart_title = f"Tendência e Predição de Homicídios: {selected_country} (Absoluto)"
else: 
    df_filtered = df_homicide[
        (df_homicide["Indicator"] == "Victims of intentional homicide")
        & (df_homicide["Unit of measurement"] == "Rate per 100,000 population")
        & (df_homicide["Dimension"] == "Total")
        & (df_homicide["Sex"] == "Total")
        & (df_homicide["Age"] == "Total")
    ].sort_values("Year")

    df_filtered = df_filtered.groupby("Year")["VALUE"].mean().reset_index()

    unit_label = "Taxa por 100k hab."
    chart_title = "Tendência e Predição da Taxa Média Global de Homicídios"


polynomial_order = st.sidebar.slider(
    "Ordem do Polinômio (P)", min_value=1, max_value=3, value=1
)

# Método Ordinary Least Squares (OLS)

if not df_filtered.empty and len(df_filtered) > polynomial_order:
    
    years_hist = df_filtered["Year"].values
    y_hist = df_filtered["VALUE"].values.reshape(-1, 1)

    X_matrix = np.ones((len(years_hist), 1))
    for i in range(1, polynomial_order + 1):
        X_matrix = np.hstack((X_matrix, (years_hist**i).reshape(-1, 1)))

    weights = np.linalg.inv(X_matrix.T @ X_matrix) @ X_matrix.T @ y_hist

    years_pred = np.array([2023, 2024, 2025, 2026])
    X_pred = np.ones((len(years_pred), 1))
    for i in range(1, polynomial_order + 1):
        X_pred = np.hstack((X_pred, (years_pred**i).reshape(-1, 1)))
    
    y_pred = X_pred @ weights


    column_left, column_right = st.columns([1, 2])

    with column_left:
        st.subheader("🔮 Valores Preditos")
        df_results = pd.DataFrame(
            {
                "Ano": years_pred,
                f"Predição ({unit_label})": (
                    y_pred.flatten().astype(int)
                    if "Absoluto" in analysis_type
                    else np.round(y_pred.flatten(), 2)
                ),
            }
        )
        st.dataframe(df_results, use_container_width=True)

        last_year_real = years_hist[-1]
        last_value_real = y_hist[-1][0]
        st.metric(
            label=f"Último Registro Real ({last_year_real})",
            value=(
                f"{int(last_value_real):,}"
                if "Absoluto" in analysis_type
                else f"{last_value_real:.2f}"
            ),
        )
    
    with column_right:
        st.subheader("Visualização do Modelo")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.scatter(
            years_hist,
            y_hist,
            color="#1f77b4",
            label="Registros Históricos Reais",
            zorder=3,
        )

        years_line = np.linspace(years_hist.min(), 2026, 100)
        X_line = np.ones((len(years_line), 1))
        for i in range(1, polynomial_order + 1):
            X_line = np.hstack((X_line, (years_line**i).reshape(-1, 1)))
        y_line = X_line @ weights

        ax.plot(
            years_line,
            y_line,
            color="#d62728",
            linestyle="--",
            label=f"Ajuste Polinomial (P={polynomial_order})",
        )

        ax.scatter(
            years_pred,
            y_pred,
            color="#2ca02c",
            marker="X",
            s=100,
            label="Projeções Computadas (2023-2026)",
            zorder=4,
        )

        ax.set_title(chart_title)
        ax.set_xlabel("Ano")
        ax.set_ylabel(unit_label)
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.6)

        st.pyplot(fig)
else:
    st.error(
        "⚠️ Dados insuficientes para aplicar o modelo de regressão com este polinômio para a seleção atual."
    )