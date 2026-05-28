from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = Path(__file__).parent / "data_cts_intentional_homicide.xlsx"
PRED_YEARS = np.array([2023, 2024, 2025, 2026])

st.set_page_config(
    page_title="Predição de Homicídios | UNODC",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        [data-testid="stMetric"] {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            padding: 16px 18px;
            border-radius: 12px;
        }
        [data-testid="stMetricLabel"] { opacity: 0.75; font-size: 0.85rem; }
        h1, h2, h3 { letter-spacing: -0.01em; }
        .stTabs [data-baseweb="tab-list"] { gap: 4px; }
        .stTabs [data-baseweb="tab"] {
            padding: 10px 18px; border-radius: 10px 10px 0 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Carregando dados do UNODC...")
def load_complete_data() -> pd.DataFrame:
    df = pd.read_excel(
        DATA_PATH,
        sheet_name="data_cts_intentional_homicide",
        engine="openpyxl",
        header=2,
    )
    return df


@st.cache_data(show_spinner="Carregando estimativas regionais...")
def load_region_estimates() -> pd.DataFrame:
    df = pd.read_excel(
        DATA_PATH,
        sheet_name="data_cts_homicide_reg_estimates",
        engine="openpyxl",
        header=2,
    )
    return df


df_homicide = load_complete_data()
df_regions = load_region_estimates()

st.title("Predição de Homicídios Intencionais")
st.caption(
    "Análise e projeção (2023–2026) com base no dataset **UNODC — Crime and Criminal "
    "Justice Statistics**. Modelo: Regressão Polinomial via Mínimos Quadrados (OLS)."
)

total_rows = len(df_homicide)
total_countries = df_homicide["Country"].nunique()
year_min, year_max = int(df_homicide["Year"].min()), int(df_homicide["Year"].max())

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Registros", f"{total_rows:,}".replace(",", "."))
kpi2.metric("Países", f"{total_countries}")
kpi3.metric("Período coberto", f"{year_min} – {year_max}")
kpi4.metric("Janela de previsão", f"{PRED_YEARS.min()} – {PRED_YEARS.max()}")

st.divider()

with st.sidebar:
    st.header("⚙️ Configurações")

    st.markdown("**Escopo da análise**")
    analysis_type = st.radio(
        "Selecione o escopo:",
        options=["Por País (Valor Absoluto)", "Taxa Global (Por 100 mil hab.)"],
        label_visibility="collapsed",
    )

    selected_country = None
    if analysis_type == "Por País (Valor Absoluto)":
        df_countries = df_homicide[df_homicide["Unit of measurement"] == "Counts"]
        country_list = sorted(df_countries["Country"].dropna().unique())
        default_index = country_list.index("Brazil") if "Brazil" in country_list else 0
        selected_country = st.selectbox(
            "País", country_list, index=default_index
        )

    st.markdown("**Modelo**")
    polynomial_order = st.slider(
        "Ordem do polinômio (P)",
        min_value=1,
        max_value=3,
        value=1,
        help="P=1 ajusta uma reta; P=2 uma parábola; P=3 cúbica. "
        "Ordens altas podem causar overfitting.",
    )

    with st.expander("ℹ️ Sobre o modelo"):
        st.markdown(
            "- Mínimos Quadrados Ordinários (OLS) implementado via equação "
            "normal $\\beta = (X^T X)^{-1} X^T y$.\n"
            "- A matriz de design $X$ contém potências de `Year` até a ordem P.\n"
            "- A janela de previsão é fixa em **2023–2026**."
        )

if analysis_type == "Por País (Valor Absoluto)":
    df_filtered = df_homicide[
        (df_homicide["Country"] == selected_country)
        & (df_homicide["Indicator"] == "Victims of intentional homicide")
        & (df_homicide["Unit of measurement"] == "Counts")
        & (df_homicide["Dimension"] == "Total")
        & (df_homicide["Sex"] == "Total")
        & (df_homicide["Age"] == "Total")
    ].sort_values("Year")

    unit_label = "Contagem Absoluta"
    chart_title = f"Tendência e Predição — {selected_country}"
    scope_label = f"País: {selected_country}"
    is_absolute = True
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
    chart_title = "Tendência e Predição da Taxa Média Global"
    scope_label = "Escopo: Taxa Média Global"
    is_absolute = False


def build_design_matrix(years: np.ndarray, order: int) -> np.ndarray:
    """Constrói matriz [1, x, x^2, ..., x^P]."""
    X = np.ones((len(years), 1))
    for i in range(1, order + 1):
        X = np.hstack((X, (years**i).reshape(-1, 1)))
    return X


def fit_ols(years: np.ndarray, y: np.ndarray, order: int) -> np.ndarray:
    X = build_design_matrix(years, order)
    return np.linalg.inv(X.T @ X) @ X.T @ y


def format_value(val: float) -> str:
    if pd.isna(val):
        return "—"
    if is_absolute:
        return f"{int(val):,}".replace(",", ".")
    return f"{val:.2f}"


tab_dashboard, tab_analyses, tab_data, tab_about = st.tabs(
    ["📈 Dashboard", "📊 Análises Estatísticas", "🗂️ Dados brutos", "ℹ️ Sobre"]
)

with tab_dashboard:
    st.markdown(f"#### {scope_label}")

    if df_filtered.empty or len(df_filtered) <= polynomial_order:
        st.error(
            "⚠️ Dados insuficientes para ajustar o modelo com esta ordem "
            "polinomial. Tente reduzir P ou trocar a seleção."
        )
        st.stop()

    years_hist = df_filtered["Year"].values.astype(float)
    y_hist = df_filtered["VALUE"].values.reshape(-1, 1)

    weights = fit_ols(years_hist, y_hist, polynomial_order)

    X_pred = build_design_matrix(PRED_YEARS.astype(float), polynomial_order)
    y_pred = X_pred @ weights

    y_hat_hist = build_design_matrix(years_hist, polynomial_order) @ weights
    ss_res = float(np.sum((y_hist - y_hat_hist) ** 2))
    ss_tot = float(np.sum((y_hist - y_hist.mean()) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(ss_res / len(y_hist)))

    last_year_real = int(years_hist[-1])
    last_value_real = float(y_hist[-1][0])
    first_pred_value = float(y_pred[0][0])
    delta = first_pred_value - last_value_real

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pontos no histórico", f"{len(y_hist)}")
    m2.metric("R² do ajuste", f"{r_squared:.4f}")
    m3.metric("RMSE (histórico)", format_value(rmse))
    m4.metric(
        f"Predição {int(PRED_YEARS[0])}",
        format_value(first_pred_value),
        delta=f"{delta:+.2f}" if not is_absolute else f"{int(delta):+,}".replace(",", "."),
        help=f"Variação vs. último valor real ({last_year_real}).",
    )

    st.markdown("")

    column_left, column_right = st.columns([1, 2], gap="large")

    with column_left:
        st.markdown("##### 🔮 Valores preditos vs. reais")

        first_pred_year = int(PRED_YEARS.min())
        years_table = np.concatenate(
            [np.arange(first_pred_year - 3, first_pred_year), PRED_YEARS]
        ).astype(int)

        pred_lookup = {int(y): float(v) for y, v in zip(PRED_YEARS, y_pred.flatten())}
        real_lookup = df_filtered.set_index("Year")["VALUE"]

        pred_values, real_values, errors = [], [], []
        for year in years_table:
            pv = pred_lookup.get(int(year), np.nan)
            rv = float(real_lookup.loc[year]) if year in real_lookup.index else np.nan
            pred_values.append(pv)
            real_values.append(rv)
            errors.append(pv - rv if not (np.isnan(pv) or np.isnan(rv)) else np.nan)

        df_results = pd.DataFrame(
            {
                "Ano": years_table,
                f"Predição ({unit_label})": pred_values,
                f"Real ({unit_label})": real_values,
                "Erro": errors,
            }
        )

        num_fmt = "%d" if is_absolute else "%.2f"
        st.dataframe(
            df_results,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ano": st.column_config.NumberColumn("Ano", format="%d"),
                f"Predição ({unit_label})": st.column_config.NumberColumn(
                    f"Predição ({unit_label})", format=num_fmt
                ),
                f"Real ({unit_label})": st.column_config.NumberColumn(
                    f"Real ({unit_label})", format=num_fmt
                ),
                "Erro": st.column_config.NumberColumn(
                    "Erro (pred - real)", format=num_fmt
                ),
            },
        )

        st.caption(
            f"Último registro real: **{last_year_real}** "
            f"({format_value(last_value_real)})."
        )

        st.download_button(
            "⬇️ Baixar tabela (CSV)",
            df_results.to_csv(index=False).encode("utf-8"),
            file_name=f"predicoes_{analysis_type}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with column_right:
        st.markdown("##### 📈 Visualização do modelo")

        years_line = np.linspace(years_hist.min(), PRED_YEARS.max(), 200)
        y_line = (build_design_matrix(years_line, polynomial_order) @ weights).flatten()

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=years_line,
                y=y_line,
                mode="lines",
                name=f"Ajuste polinomial (P={polynomial_order})",
                line=dict(color="#ef4444", width=2.5, dash="dash"),
                hovertemplate="Ano: %{x:.1f}<br>Modelo: %{y:.2f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=years_hist,
                y=y_hist.flatten(),
                mode="markers",
                name="Registros históricos",
                marker=dict(size=9, color="#3b82f6", line=dict(width=1, color="white")),
                hovertemplate="Ano: %{x:.0f}<br>Valor real: %{y:.2f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=PRED_YEARS,
                y=y_pred.flatten(),
                mode="markers+text",
                name="Projeções 2023–2026",
                marker=dict(
                    size=14,
                    color="#22c55e",
                    symbol="x",
                    line=dict(width=2, color="white"),
                ),
                text=[format_value(v) for v in y_pred.flatten()],
                textposition="top center",
                hovertemplate="Ano: %{x}<br>Projeção: %{y:.2f}<extra></extra>",
            )
        )

        fig.add_vrect(
            x0=PRED_YEARS.min() - 0.5,
            x1=PRED_YEARS.max() + 0.5,
            fillcolor="rgba(34,197,94,0.07)",
            line_width=0,
            annotation_text="Janela de previsão",
            annotation_position="top left",
            annotation_font_size=11,
        )

        fig.update_layout(
            title=chart_title,
            xaxis_title="Ano",
            yaxis_title=unit_label,
            template="plotly_dark",
            height=520,
            margin=dict(l=20, r=20, t=60, b=40),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                bgcolor="rgba(0,0,0,0)",
            ),
            hovermode="x unified",
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)")

        st.plotly_chart(fig, use_container_width=True)

with tab_analyses:
    st.markdown("### 📊 Análises Estatísticas da Violência")
    st.caption(
        "Exploração estatística do dataset UNODC respondendo a 10 questões de "
        "negócio. Use o seletor abaixo para navegar entre as análises."
    )

    base_filter = (
        (df_homicide["Indicator"] == "Victims of intentional homicide")
        & (df_homicide["Dimension"] == "Total")
        & (df_homicide["Age"] == "Total")
        & (df_homicide["Category"] == "Total")
    )
    df_counts_total = df_homicide[
        base_filter
        & (df_homicide["Unit of measurement"] == "Counts")
        & (df_homicide["Sex"] == "Total")
    ]
    df_counts_female = df_homicide[
        base_filter
        & (df_homicide["Unit of measurement"] == "Counts")
        & (df_homicide["Sex"] == "Female")
    ]
    df_rate_female = df_homicide[
        base_filter
        & (df_homicide["Unit of measurement"] == "Rate per 100,000 population")
        & (df_homicide["Sex"] == "Female")
    ]

    QUESTIONS = [
        "Q1 · Top 10 países com mais homicídios (últimos 5 anos)",
        "Q2 · Top 10 países com maior taxa de feminicídios (2022)",
        "Q3 · Regiões com mais homicídios (2024)",
        "Q4 · Países mais seguros por sub-região (média histórica)",
        "Q5 · Top 20 países mais seguros para mulheres",
        "Q6 · Ranking de sub-regiões por homicídios (2024)",
        "Q7 · País mais violento por continente em 2020",
        "Q8 · País mais violento para mulheres em 2021",
        "Q9 · Maior pico de homicídios em um único ano",
        "Q10 · Média anual de homicídios no Brasil (últimos 10 anos)",
    ]

    selected_q = st.selectbox(
        "Selecione a análise:", QUESTIONS, label_visibility="collapsed"
    )

    st.divider()

    if selected_q.startswith("Q1 ·"):
        st.markdown("#### 🌍 Top 10 países com mais homicídios (2020–2024)")
        st.caption("Soma de homicídios intencionais por país no período 2020–2024.")

        df_q1 = (
            df_counts_total[
                (df_counts_total["Year"] >= 2020) & (df_counts_total["Year"] <= 2024)
            ]
            .groupby("Country", as_index=False)["VALUE"]
            .sum()
            .sort_values("VALUE", ascending=False)
            .head(10)
            .reset_index(drop=True)
        )
        df_q1.index = df_q1.index + 1

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = px.bar(
                df_q1.sort_values("VALUE"),
                x="VALUE",
                y="Country",
                orientation="h",
                color="VALUE",
                color_continuous_scale="Reds",
                labels={"VALUE": "Homicídios (acumulado)", "Country": ""},
            )
            fig.update_layout(
                template="plotly_dark", height=440,
                margin=dict(l=10, r=10, t=30, b=10),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(
                df_q1.rename(columns={"VALUE": "Homicídios"}),
                use_container_width=True,
                column_config={
                    "Homicídios": st.column_config.NumberColumn(format="%d"),
                },
            )

    elif selected_q.startswith("Q2 ·"):
        st.markdown("#### 👩 Top 10 países por taxa de feminicídios (2022)")
        st.caption("Taxa de homicídios de mulheres por 100 mil habitantes em 2022.")

        df_q2 = (
            df_rate_female[df_rate_female["Year"] == 2022]
            .sort_values("VALUE", ascending=False)
            .head(10)[["Country", "VALUE"]]
            .reset_index(drop=True)
        )
        df_q2.index = df_q2.index + 1

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = px.bar(
                df_q2.sort_values("VALUE"),
                x="VALUE",
                y="Country",
                orientation="h",
                color="VALUE",
                color_continuous_scale="Magma",
                labels={"VALUE": "Taxa por 100k hab.", "Country": ""},
            )
            fig.update_layout(
                template="plotly_dark", height=440,
                margin=dict(l=10, r=10, t=30, b=10),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(
                df_q2.rename(columns={"VALUE": "Taxa (por 100k)"}),
                use_container_width=True,
                column_config={
                    "Taxa (por 100k)": st.column_config.NumberColumn(format="%.2f"),
                },
            )

    elif selected_q.startswith("Q3 ·"):
        st.markdown("#### 🗺️ Regiões com mais homicídios (2024)")
        st.caption(
            "Estimativa anual do número de vítimas de homicídio intencional por região."
        )

        df_q3 = df_regions[
            (df_regions["indicator"] == "Victims of intentional homicide")
            & (df_regions["series"] == "Number of victims of intentional homicide")
            & (df_regions["sex"] == "Total")
            & (df_regions["year"] == 2024)
            & (df_regions["subregion"] == "All")
            & (df_regions["region"] != "World")
        ][["region", "value"]].sort_values("value", ascending=False).reset_index(drop=True)
        df_q3.index = df_q3.index + 1

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = px.bar(
                df_q3.sort_values("value"),
                x="value",
                y="region",
                orientation="h",
                color="value",
                color_continuous_scale="Inferno",
                labels={"value": "Vítimas (estimado)", "region": ""},
            )
            fig.update_layout(
                template="plotly_dark", height=400,
                margin=dict(l=10, r=10, t=30, b=10),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(
                df_q3.rename(columns={"region": "Região", "value": "Vítimas"}),
                use_container_width=True,
                column_config={"Vítimas": st.column_config.NumberColumn(format="%.0f")},
            )

    elif selected_q.startswith("Q4 ·"):
        st.markdown("#### 🛡️ País mais seguro por sub-região (média histórica)")
        st.caption(
            "Para cada sub-região, exibe o país com a menor média anual de "
            "homicídios em toda a série histórica disponível."
        )

        df_hist = df_counts_total.groupby(
            ["Subregion", "Country"], as_index=False
        ).agg(
            mean_homicides=("VALUE", "mean"),
            first_year=("Year", "min"),
            last_year=("Year", "max"),
        )
        idx_min = df_hist.groupby("Subregion")["mean_homicides"].idxmin()
        df_q4 = (
            df_hist.loc[idx_min]
            .sort_values("Subregion")
            .reset_index(drop=True)
        )

        st.dataframe(
            df_q4,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Subregion": "Sub-região",
                "Country": "País",
                "mean_homicides": st.column_config.NumberColumn(
                    "Média anual", format="%.2f"
                ),
                "first_year": st.column_config.NumberColumn("Desde", format="%d"),
                "last_year": st.column_config.NumberColumn("Até", format="%d"),
            },
        )

    elif selected_q.startswith("Q5 ·"):
        st.markdown("#### 🌷 Top 20 países mais seguros para mulheres")
        st.caption("Menor média anual histórica de homicídios femininos.")

        df_q5 = (
            df_counts_female.groupby("Country", as_index=False)
            .agg(
                mean_homicides=("VALUE", "mean"),
                first_year=("Year", "min"),
                last_year=("Year", "max"),
            )
            .sort_values("mean_homicides")
            .head(20)
            .reset_index(drop=True)
        )
        df_q5.index = df_q5.index + 1

        st.dataframe(
            df_q5,
            use_container_width=True,
            column_config={
                "Country": "País",
                "mean_homicides": st.column_config.NumberColumn(
                    "Média anual", format="%.3f"
                ),
                "first_year": st.column_config.NumberColumn("Desde", format="%d"),
                "last_year": st.column_config.NumberColumn("Até", format="%d"),
            },
        )

    elif selected_q.startswith("Q6 ·"):
        st.markdown("#### 🌐 Sub-regiões com mais homicídios (2024)")
        st.caption("Vítimas estimadas de homicídio intencional por sub-região em 2024.")

        df_q6 = df_regions[
            (df_regions["indicator"] == "Victims of intentional homicide")
            & (df_regions["series"] == "Number of victims of intentional homicide")
            & (df_regions["sex"] == "Total")
            & (df_regions["subregion"] != "All")
            & (df_regions["region"] != "World")
            & (df_regions["year"] == 2024)
        ][["subregion", "value"]].sort_values("value", ascending=False).reset_index(drop=True)
        df_q6.index = df_q6.index + 1

        fig = px.bar(
            df_q6.sort_values("value"),
            x="value",
            y="subregion",
            orientation="h",
            color="value",
            color_continuous_scale="Plasma",
            labels={"value": "Vítimas (estimado)", "subregion": ""},
        )
        fig.update_layout(
            template="plotly_dark", height=560,
            margin=dict(l=10, r=10, t=30, b=10),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Ver tabela completa"):
            st.dataframe(
                df_q6.rename(columns={"subregion": "Sub-região", "value": "Vítimas"}),
                use_container_width=True,
                column_config={"Vítimas": st.column_config.NumberColumn(format="%.0f")},
            )

    elif selected_q.startswith("Q7 ·"):
        st.markdown("#### 🌎 País com mais homicídios por continente (2020)")
        st.caption("Para cada região, o país com o maior número absoluto em 2020.")

        df_2020 = df_counts_total[df_counts_total["Year"] == 2020]
        idx_max = df_2020.groupby("Region")["VALUE"].idxmax()
        df_q7 = (
            df_2020.loc[idx_max][["Region", "Country", "VALUE"]]
            .sort_values("Region")
            .reset_index(drop=True)
        )
        df_q7.index = df_q7.index + 1

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = px.bar(
                df_q7,
                x="Region",
                y="VALUE",
                color="Country",
                text="Country",
                labels={"VALUE": "Homicídios (2020)", "Region": "Região"},
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                template="plotly_dark", height=440, showlegend=False,
                margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(
                df_q7.rename(
                    columns={"Region": "Região", "Country": "País", "VALUE": "Homicídios"}
                ),
                use_container_width=True,
                column_config={
                    "Homicídios": st.column_config.NumberColumn(format="%d"),
                },
            )

    elif selected_q.startswith("Q8 ·"):
        st.markdown("#### 💔 País mais violento para mulheres em 2021")
        st.caption("Maior taxa de homicídios femininos por 100 mil habitantes em 2021.")

        df_q8 = (
            df_rate_female[df_rate_female["Year"] == 2021]
            .sort_values("VALUE", ascending=False)
            [["Country", "VALUE"]]
            .reset_index(drop=True)
        )

        if df_q8.empty:
            st.warning("Sem dados disponíveis para 2021.")
        else:
            top = df_q8.iloc[0]
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric(
                    label="🥇 País com maior taxa (2021)",
                    value=top["Country"],
                    delta=f"{top['VALUE']:.2f} por 100k hab.",
                )
                st.caption(
                    "**Interpretação:** maior proporção de feminicídios em "
                    "relação à população feminina, ajustada por 100 mil habitantes."
                )
            with c2:
                top10 = df_q8.head(10)
                fig = px.bar(
                    top10.sort_values("VALUE"),
                    x="VALUE",
                    y="Country",
                    orientation="h",
                    color="VALUE",
                    color_continuous_scale="Reds",
                    labels={"VALUE": "Taxa (por 100k)", "Country": ""},
                    title="Top 10 — Taxa de feminicídios (2021)",
                )
                fig.update_layout(
                    template="plotly_dark", height=400,
                    margin=dict(l=10, r=10, t=50, b=10),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True)

    elif selected_q.startswith("Q9 ·"):
        st.markdown("#### ⚡ Maior pico de homicídios em um único ano")
        st.caption(
            "País-ano com o maior número absoluto registrado em toda a série histórica."
        )

        idx_max = df_counts_total["VALUE"].idxmax()
        peak = df_counts_total.loc[idx_max]

        c1, c2, c3 = st.columns(3)
        c1.metric("🏆 País", peak["Country"])
        c2.metric("📅 Ano", f"{int(peak['Year'])}")
        c3.metric(
            "💀 Homicídios", f"{int(peak['VALUE']):,}".replace(",", ".")
        )

        df_country_hist = (
            df_counts_total[df_counts_total["Country"] == peak["Country"]]
            .sort_values("Year")
        )
        fig = px.line(
            df_country_hist,
            x="Year",
            y="VALUE",
            markers=True,
            labels={"VALUE": "Homicídios", "Year": "Ano"},
            title=f"Histórico — {peak['Country']}",
        )
        fig.add_scatter(
            x=[peak["Year"]],
            y=[peak["VALUE"]],
            mode="markers",
            marker=dict(size=16, color="#ef4444", symbol="star"),
            name="Pico",
        )
        fig.update_layout(
            template="plotly_dark", height=420,
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    elif selected_q.startswith("Q10 ·"):
        st.markdown("#### 🇧🇷 Média anual de homicídios no Brasil (últimos 10 anos)")
        st.caption("Período: 2014–2023.")

        df_br = (
            df_counts_total[
                (df_counts_total["Country"] == "Brazil")
                & (df_counts_total["Year"] >= 2014)
            ]
            .sort_values("Year")
        )
        media = df_br["VALUE"].mean()

        c1, c2, c3 = st.columns(3)
        c1.metric("📊 Média anual", f"{media:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
        c2.metric("📅 Anos considerados", f"{df_br['Year'].nunique()}")
        c3.metric(
            "🔺 Pico no período",
            f"{int(df_br['VALUE'].max()):,}".replace(",", "."),
            delta=f"em {int(df_br.loc[df_br['VALUE'].idxmax(), 'Year'])}",
        )

        fig = px.bar(
            df_br,
            x="Year",
            y="VALUE",
            labels={"VALUE": "Homicídios", "Year": "Ano"},
            title="Homicídios no Brasil — 2014 em diante",
        )
        fig.add_hline(
            y=media,
            line_dash="dash",
            line_color="#22c55e",
            annotation_text=f"Média: {media:,.0f}".replace(",", "."),
            annotation_position="top right",
        )
        fig.update_layout(
            template="plotly_dark", height=420,
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)


with tab_data:
    st.markdown("##### Dataset bruto carregado")
    st.caption(
        f"Fonte: `{DATA_PATH.name}` | Linhas: {len(df_homicide):,}".replace(",", ".")
    )

    cols = st.columns(3)
    with cols[0]:
        f_indicator = st.multiselect(
            "Indicator", sorted(df_homicide["Indicator"].dropna().unique())
        )
    with cols[1]:
        f_unit = st.multiselect(
            "Unit of measurement",
            sorted(df_homicide["Unit of measurement"].dropna().unique()),
        )
    with cols[2]:
        f_country = st.multiselect(
            "Country", sorted(df_homicide["Country"].dropna().unique())
        )

    df_view = df_homicide.copy()
    if f_indicator:
        df_view = df_view[df_view["Indicator"].isin(f_indicator)]
    if f_unit:
        df_view = df_view[df_view["Unit of measurement"].isin(f_unit)]
    if f_country:
        df_view = df_view[df_view["Country"].isin(f_country)]

    st.dataframe(df_view, use_container_width=True, height=520, hide_index=True)
    st.download_button(
        "⬇️ Baixar visualização (CSV)",
        df_view.to_csv(index=False).encode("utf-8"),
        file_name="dataset_filtrado.csv",
        mime="text/csv",
    )

with tab_about:
    st.markdown(
        """
        ### Sobre este dashboard

        Aplicação desenvolvida para o **Trabalho 01 — Machine Learning**.

        **Autor:** Matheus Fares Trajano

        **Dataset:** *UNODC — Crime and Criminal Justice Statistics*, planilha
        `data_cts_intentional_homicide`.

        **Modelo:** Regressão polinomial ajustada via **Mínimos Quadrados
        Ordinários (OLS)** na forma fechada (equação normal). A ordem do
        polinômio é configurável na barra lateral.

        **Métricas exibidas:**
        - **R²** — proporção da variância explicada pelo modelo (1.0 = ajuste perfeito).
        - **RMSE** — raiz do erro quadrático médio no histórico.
        - **Erro** — diferença entre o valor predito e o real, quando ambos existem.
        """
    )

st.divider()
st.caption("📊 Trabalho 01 — ML | Dados: UNODC | UI: Streamlit + Plotly")
