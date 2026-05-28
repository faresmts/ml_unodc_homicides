# Trabalho 01 — Machine Learning

**Análise estatística e predição de homicídios intencionais** com base no dataset
*UNODC — Crime and Criminal Justice Statistics*.

O projeto é composto por duas entregas:

1. **Notebook de análise exploratória** (`Análise_Estatística_Violência.ipynb`) — responde a 10 questões de negócio sobre violência mundial.
2. **Dashboard interativo Streamlit** (`app.py`) — dockerizado, com predição polinomial via OLS para o período 2023–2026 e uma aba dedicada às análises do notebook.

---

## 📓 Notebook de Análise Estatística

O notebook contém análises detalhadas sobre os dados do UNODC, respondendo às seguintes questões:

| #   | Questão                                                                       |
| --- | ----------------------------------------------------------------------------- |
| Q1  | Quais países apresentam os 10 maiores índices de homicídios nos últimos 5 anos? |
| Q2  | Quais países apresentam os 10 maiores índices de homicídios de mulheres em 2022? |
| Q3  | Quais as regiões com mais homicídios?                                          |
| Q4  | Quais países com menor número de homicídios em cada sub-região?                |
| Q5  | Quais países com menor número de morte de mulheres?                            |
| Q6  | Quais as sub-regiões com maior número de homicídios?                           |
| Q7  | Identifique o país com maior número de homicídios em cada continente em 2020. |
| Q8  | Qual o país mais violento para as mulheres em 2021?                            |
| Q9  | Qual o país com maior valor de *Victims of intentional homicide*?              |
| Q10 | Qual a média de homicídios no Brasil nos últimos 10 anos?                      |

### 🔗 Acessar no Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1aevDVrrI0LUCuBl7rYDOLCj9qmvF_odl?usp=sharing)

**Link direto:** https://colab.research.google.com/drive/1aevDVrrI0LUCuBl7rYDOLCj9qmvF_odl?usp=sharing

> **Como executar no Colab:** faça upload do arquivo `data_cts_intentional_homicide.xlsx` para a pasta `/content/` antes de rodar as células.

### Bibliotecas utilizadas no notebook

- `pandas` — manipulação de DataFrames e agregações.
- `openpyxl` — leitura das duas planilhas do arquivo `.xlsx` (`data_cts_intentional_homicide` e `data_cts_homicide_reg_estimates`).

---

## 📊 Dashboard Streamlit

Aplicação web interativa que estende o notebook com:

- **Predição polinomial (OLS)** para 2023–2026, com ordem do polinômio configurável (P=1, 2 ou 3).
- **Métricas do modelo**: R², RMSE, predição com delta vs. último valor real.
- **Tabela comparativa** predição vs. valor real (quando disponível) com coluna de erro.
- **Gráfico Plotly interativo** destacando histórico, ajuste do modelo e janela de previsão.
- **Aba "Análises Estatísticas"** com as 10 questões do notebook visualizadas (gráficos de barra, métricas e tabelas).
- **Aba "Dados brutos"** com filtros multi-select e download CSV.

### Como rodar

```bash
docker compose up --build
```

Acesse: http://localhost:8501

Para parar:

```bash
docker compose down
```

> Hot-reload está habilitado via volume — alterações em `app.py` recarregam automaticamente no navegador.

---

## 🗂️ Estrutura do projeto

```
trabalho_01_ML/
├── app.py                              # Dashboard Streamlit
├── Análise_Estatística_Violência.ipynb # Notebook com as 10 questões
├── data_cts_intentional_homicide.xlsx  # Dataset UNODC (2 sheets)
├── Dockerfile                          # Imagem Python 3.12-slim + deps
├── docker-compose.yml                  # Serviço Streamlit (porta 8501)
├── requirements.txt                    # Dependências Python
├── .dockerignore
└── README.md
```

---

## 🧰 Dependências principais

| Pacote         | Uso                                                  |
| -------------- | ---------------------------------------------------- |
| `streamlit`    | Framework do dashboard web.                          |
| `pandas`       | Manipulação dos dados.                               |
| `openpyxl`     | Leitura de arquivos `.xlsx`.                         |
| `plotly`       | Gráficos interativos (express + graph_objects).      |
| `numpy`        | Álgebra linear (OLS, matriz de design polinomial).   |
| `matplotlib`   | Plot auxiliar.                                       |

---

## 📚 Dataset

**Fonte:** [UNODC — Crime and Criminal Justice Statistics](https://dataunodc.un.org/)

**Planilhas usadas:**

- `data_cts_intentional_homicide` — dados por país, ano, sexo, idade, indicador e unidade de medida (contagem absoluta ou taxa por 100 mil habitantes).
- `data_cts_homicide_reg_estimates` — estimativas agregadas por região e sub-região.

---

## 🧮 Modelo de predição (resumo)

A predição usa **Mínimos Quadrados Ordinários (OLS)** na forma fechada (equação normal):

$$
\beta = (X^T X)^{-1} X^T y
$$

Onde $X$ é a matriz de design polinomial $[1, t, t^2, \dots, t^P]$ construída a partir da coluna `Year`. A janela de previsão é fixada em **2023–2026** e a ordem do polinômio é controlada via slider na sidebar.

---

## 👤 Autor

**Matheus Fares Trajano** — Trabalho 01 da disciplina de Machine Learning.
