# Trabalho 01 — ML | CTS Intentional Homicide

App **Streamlit** dockerizado para explorar `data_cts_intentional_homicide.xlsx` (UNODC).

## Como rodar

```bash
docker compose up --build
```

Acesse: http://localhost:8501

Para parar:

```bash
docker compose down
```

## Estrutura

- `app.py` — aplicação Streamlit (carrega as 2 planilhas, filtros, tabela e gráficos Plotly).
- `Dockerfile` — imagem `python:3.12-slim` + dependências.
- `docker-compose.yml` — mapeia porta `8501` e monta o projeto como volume (hot-reload).
- `requirements.txt` — dependências Python.

## Dependências principais

- streamlit, pandas, openpyxl, plotly, scikit-learn (pronto para etapas de ML).
