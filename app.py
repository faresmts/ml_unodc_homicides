from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = Path(__file__).parent / "data_cts_intentional_homicide.xlsx"

st.set_page_config(
    page_title="CTS Intentional Homicide - Análise",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner="Carregando planilha...")
def load_sheets(path: Path) -> dict[str, pd.DataFrame]:
    xls = pd.ExcelFile(path, engine="openpyxl")
    sheets: dict[str, pd.DataFrame] = {}
    for name in xls.sheet_names:
        # As planilhas do UNODC normalmente têm linhas de cabeçalho/metadados no topo.
        # Detectamos a linha de header procurando a primeira linha cuja primeira célula é "Region".
        raw = pd.read_excel(xls, sheet_name=name, header=None, engine="openpyxl")
        header_row = 0
        for i in range(min(len(raw), 20)):
            first = str(raw.iloc[i, 0]).strip().lower()
            if first in {"region", "iso3_code", "country"}:
                header_row = i
                break
        df = pd.read_excel(xls, sheet_name=name, header=header_row, engine="openpyxl")
        df = df.dropna(how="all").reset_index(drop=True)
        sheets[name] = df
    return sheets


def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filtros")
    filtered = df.copy()
    for col in df.columns:
        if df[col].dtype == "object" and df[col].nunique(dropna=True) <= 60:
            options = sorted([x for x in df[col].dropna().unique().tolist()])
            if not options:
                continue
            selected = st.sidebar.multiselect(col, options)
            if selected:
                filtered = filtered[filtered[col].isin(selected)]
    if "Year" in df.columns and pd.api.types.is_numeric_dtype(df["Year"]):
        y_min, y_max = int(df["Year"].min()), int(df["Year"].max())
        if y_min < y_max:
            year_range = st.sidebar.slider("Year", y_min, y_max, (y_min, y_max))
            filtered = filtered[filtered["Year"].between(*year_range)]
    return filtered


def main() -> None:
    st.title("📊 CTS Intentional Homicide — Exploração de Dados")
    st.caption("Dados: UNODC — Crime and Criminal Justice Statistics")

    if not DATA_PATH.exists():
        st.error(f"Arquivo não encontrado: {DATA_PATH}")
        return

    sheets = load_sheets(DATA_PATH)
    sheet_name = st.sidebar.selectbox("Planilha", list(sheets.keys()))
    df = sheets[sheet_name]

    filtered = sidebar_filters(df)

    tab_overview, tab_table, tab_chart = st.tabs(["Visão geral", "Tabela", "Gráficos"])

    with tab_overview:
        c1, c2, c3 = st.columns(3)
        c1.metric("Linhas", f"{len(filtered):,}")
        c2.metric("Colunas", f"{filtered.shape[1]:,}")
        c3.metric("Planilha", sheet_name)
        st.subheader("Tipos de dados")
        st.dataframe(
            pd.DataFrame({"coluna": filtered.columns, "tipo": filtered.dtypes.astype(str).values}),
            use_container_width=True,
            hide_index=True,
        )
        st.subheader("Estatísticas (numéricas)")
        num = filtered.select_dtypes(include="number")
        if not num.empty:
            st.dataframe(num.describe().T, use_container_width=True)
        else:
            st.info("Nenhuma coluna numérica.")

    with tab_table:
        st.dataframe(filtered, use_container_width=True, height=600)
        st.download_button(
            "Baixar CSV filtrado",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name=f"{sheet_name}_filtrado.csv",
            mime="text/csv",
        )

    with tab_chart:
        st.subheader("Gráfico rápido")
        cols = filtered.columns.tolist()
        if not cols:
            st.info("Sem colunas para plotar.")
            return
        chart_type = st.selectbox("Tipo", ["line", "bar", "scatter", "box", "histogram"])
        x = st.selectbox("Eixo X", cols, index=cols.index("Year") if "Year" in cols else 0)
        num_cols = filtered.select_dtypes(include="number").columns.tolist()
        y = st.selectbox("Eixo Y", num_cols) if num_cols else None
        color = st.selectbox("Cor (opcional)", [None] + cols)
        try:
            if chart_type == "histogram":
                fig = px.histogram(filtered, x=x, color=color)
            elif y is None:
                st.info("Selecione uma coluna numérica para Y.")
                return
            elif chart_type == "line":
                fig = px.line(filtered.sort_values(x), x=x, y=y, color=color)
            elif chart_type == "bar":
                fig = px.bar(filtered, x=x, y=y, color=color)
            elif chart_type == "scatter":
                fig = px.scatter(filtered, x=x, y=y, color=color)
            else:
                fig = px.box(filtered, x=x, y=y, color=color)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Erro ao gerar gráfico: {exc}")


if __name__ == "__main__":
    main()
