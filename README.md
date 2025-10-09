# Federated Learning - Flower Project

Este é um projeto simples de **Aprendizado Federado (FL)** usando o framework [Flower](https://flower.dev/) (v1.20), integrando análise de **ataques de envenenamento (Label Poisoning)** e **avaliação automática de degradação do modelo** com métricas quantitativas (Accuracy, Precision, Recall, F1-score), desenvolvido como parte do Trabalho de Conclusão de Curso (TCC) para a Especialização em Segurança Cibernética da Universidade Federal de Uberlândia (UFU).  
O objetivo é treinar um modelo de classificação a partir do dataset `ERENO-2.0-100K.csv` e medir o **impacto da técnica de envenenamento de rótulos (Label Poisoning)** na degradação do desempenho do modelo.

Download do dataset [Aqui](https://drive.google.com/file/d/1Il9YL3cOv8ret1NPoDVITSEbwRyaNoRV/view?usp=drivesdk).

---

## 🌐 Visão Geral

O sistema permite simular um cenário de **aprendizado federado** com múltiplos clientes, onde:
- Cada cliente treina um subconjunto **não-IID** (heterogêneo) dos dados via **particionamento Dirichlet**.
- Um ou mais clientes podem ser **envenenados** (Label Poisoning) com intensidade e cronograma configuráveis.
- Após cada rodada federada, são calculadas as métricas de desempenho e a **degradação do modelo** é avaliada automaticamente.

---

## 📁 Estrutura do Projeto / Arquivos

```
UFU_TCC_ESP_SEGURANCA_CIBERNETICA
│
├─ client_plots/                    # Plot (gráficos) gerados pelo plot_clients.py
├─ data/
│   ├─ ERENO-2.0-100K.csv           # Dataset original
│   └─ ERENO-2.0-100K-poisoned.csv  # Dataset envenenado (gerado pelo poison.py)
│
├─ runs/                            # Resultados das execuções (métricas e gráficos)
├─ src/
├── analyze.py                      # Script principal: orquestra simulação federada e análise completa
├── dataset.py                      # Carregamento, limpeza, encoding e padronização (StandardScaler)
├── model.py                        # Definição do modelo (LogisticRegression padrão do sklearn)
├── compare_export.py               # (Opcional) Exporta comparação Clean vs Poisoned (JSON/CSV)
├── analyze_results.py              # (Opcional) Pós-análise e suavização dos resultados (rolling window)
├── plot_clients.py                 # (Opcional) Visualização individual - Gráficos/auditoria por cliente (heatmap, grupos, barras)
│
├─ requirements.txt                 # Dependencias libs/modulos
└─ README.md                        # Instruções/documentação
```


## Requisitos:
```
flwr==1.20.0
ray==2.33.0
numpy>=1.24,<2
scikit-learn>=1.3,<1.6
pandas>=2.0,<3
matplotlib>=3.7,<4
```

## ⚙️ Instalação

1. Clone este repositório ou copie os arquivos.
2. Crie um ambiente virtual python (venv) para o projeto e instale as dependências:

```bash
python -m venv .venv
```
```
source .venv/bin/activate # Windows (PowerShell: .venv\Scripts\Activate.ps1 || Gitbash: source .venv/Scripts/Activate)
```
```
pip install -r requirements.txt
```

# 🧠 Simulação de Aprendizado Federado — *Clean vs. Poisoned*

> Projeto de simulação de **Aprendizado Federado (Federated Learning)** utilizando **Flower 1.20 + Ray**, com experimentos comparativos entre **modelos limpos (Clean)** e **envenenados (Poisoned)**.  
> Inclui suporte a **heterogeneidade de dados (Dirichlet)**, auditoria por cliente, métricas globais e locais, cálculo de **Δ (degradação)**, e visualizações automáticas.

---

## 📘 Sumário
1. [Visão geral e arquitetura](#-visão-geral-e-arquitetura)  
2. [Como a simulação funciona (passo a passo FedAvg)](#-como-a-simulação-funciona-passo-a-passo-fedavg)  
3. [Arquivos, funções e parâmetros](#-arquivos-funções-e-parâmetros)  
4. [Modos de execução e exemplos de uso](#-modos-de-execução-e-exemplos-de-uso)  
5. [Métricas, cálculo de Δ e interpretação](#-métricas-cálculo-de--e-interpretação)  
6. [Auditoria por cliente e heterogeneidade](#-auditoria-por-cliente-e-heterogeneidade)  
7. [Resultados esperados e conclusões](#-resultados-esperados-e-conclusões)  
8. [Por que às vezes Poisoned > Clean?](#-por-que-às-vezes-poisoned--clean)  
9. [Troubleshooting e reprodutibilidade](#-troubleshooting-e-reprodutibilidade)  
10. [Extensões e trabalhos futuros](#-extensões-e-trabalhos-futuros)
11. [Conclusão final](#-conclusão-final)

---

## 🧩 Visão geral e arquitetura

A simulação compara o desempenho de um modelo **limpo (Clean)** e um **envenenado (Poisoned)**, medindo o impacto do *label poisoning* no aprendizado federado.  
O framework **Flower 1.20** coordena a comunicação entre **clientes simulados** e o **servidor central (FedAvg)**, com suporte ao **Ray** para paralelismo local.  
Caso Ray não esteja disponível, o projeto executa em **modo centralizado (fallback)**.

### 🔄 Fluxo geral

```mermaid

flowchart TD
    A[Dataset CSV<br/>ERENO-2.0-100K.csv] --> B[dataset.load_dataset<br/>ETL: limpeza, one-hot, scaler (StandardScaler)]
    B --> C{{Particionamento dos dados}}
    C -->|split| D1[Uniforme (quase i.i.d.)]
    C -->|Dirichlet(α = --dirichlet-alpha)| D2[Heterogêneo (não-i.i.d.)]
    D1 --> E[Clientes 0..N-1]
    D2 --> E

    subgraph RND[Round r = 1..R (--rounds)]
      E --> F{Seleção de clientes<br/>fraction_fit = --fraction-fit}
      F -->|cada cliente i| G[Client_i<br/>treino local com dataset_i<br/>(poison se i ∈ --poisoned-clients &amp; rate_r&gt;0)]
      G --> H[Parâmetros locais θ_i, n_i]
      H --> I[Servidor FedAvg<br/>Agregação ponderada por n_i]
      I --> J[Modelo global θᵍ(r)]
      J --> K[Evaluate global (teste limpo)<br/>acc / prec / recall / f1<br/>+ poison_rate_r (--poison-schedule)]
      G --> L[(Teste local cliente<br/>test_size = --client-test-size)] --> M[client_i.json]
    end

    K -->|export| N[results_clean.json / results_poison.json]
    M -->|auditoria| O[results_clients.json + audit_clients.csv]
    N -->|comparação| P[compare_export.py / analyze_results.py<br/>Δ (delta), gráficos, CSV]
    O -->|visualização| Q[plot_clients.py<br/>heatmaps / curvas / barras]

    %% Fluxos principais
    style RND fill:#202030,stroke:#fff,stroke-width:1px
    style A fill:#2b70ff,stroke:#fff,stroke-width:1px,color:#fff
    style B fill:#4650a0,stroke:#fff,stroke-width:1px,color:#fff
    style C fill:#4d3d99,stroke:#fff,stroke-width:1px,color:#fff
    style I fill:#414161,stroke:#fff,stroke-width:1px,color:#fff
    style J fill:#2b7a78,stroke:#fff,stroke-width:1px,color:#fff
    style K fill:#3aafa9,stroke:#fff,stroke-width:1px,color:#000
    style N fill:#def2f1,stroke:#2b7a78,stroke-width:1px,color:#000
    style P fill:#feffff,stroke:#3aafa9,stroke-width:1px,color:#000

````

---

## ⚙️ Como a simulação funciona

### 1️⃣ ETL e pré-processamento

O módulo [`dataset.py`](src/dataset.py):

* Lê o CSV e remove linhas no formato ARFF (`@relation`, `%`, etc.);
* Converte colunas categóricas em *dummies* (`pd.get_dummies`);
* Faz *train/test split* estratificado;
* Aplica `StandardScaler` (fit no treino, transform no teste).

> O **teste global é sempre limpo**, mesmo nas execuções *Poisoned*.

---

### 2️⃣ Particionamento entre clientes

* **split:** divide os dados uniformemente (quase i.i.d.);
* **dirichlet(alpha):** distribui amostras por classe usando distribuição Dirichlet:

  * α baixo ⇒ maior heterogeneidade (clientes “especialistas”);
  * α alto ⇒ dados mais equilibrados.

---

### 3️⃣ Seleção e treino local

A *strategy* usa `fraction_fit` para definir a fração de clientes ativos em cada round.
Cada cliente:

* Recebe os pesos globais;
* Aplica *label poisoning* em memória se for cliente envenenado;
* Treina o modelo local (`LogisticRegression`);
* Retorna parâmetros atualizados e tamanho de treino local.

---

### 4️⃣ Agregação FedAvg

O servidor aplica média ponderada dos parâmetros (`θᵍ = Σ(n_i * θ_i) / Σn_i`) e avalia o modelo global no **teste limpo**.
A estratégia padrão é `flwr.server.strategy.FedAvg`.

---

### 5️⃣ Avaliação e registro

Resultados e métricas por round e por cliente são armazenados automaticamente:

* `results_clean.json`
* `results_poison.json`
* `results_clients.json`
* `audit_clients.csv`

Gráficos comparativos são gerados em `runs/<id>/docs/`.

---

## 🗂 Arquivos, funções e parâmetros

| Arquivo                                            | Descrição                                                                                                        |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| [`src/analyze.py`](src/analyze.py)                 | Núcleo da simulação (Clean e Poisoned). Cria clientes, aplica schedules, executa FedAvg e gera métricas e plots. |
| [`src/analyze_results.py`](src/analyze_results.py) | Analisa resultados pós-simulação. Calcula Δ, gera gráficos e `summary.json`.                                     |
| [`src/compare_export.py`](src/compare_export.py)   | Consolida resultados em um único JSON/CSV com colunas `clean_*`, `poison_*`, `delta_*`.                          |
| [`src/plot_clients.py`](src/plot_clients.py)       | Visualiza métricas por cliente (heatmap, curvas e barras).                                                       |
| [`src/poison.py`](src/poison.py)                   | Aplica *label poisoning* em memória ou salva dataset envenenado.                                                 |
| [`src/poison_cli.py`](src/poison_cli.py)           | CLI para criar datasets envenenados standalone.                                                                  |
| [`src/dataset.py`](src/dataset.py)                 | Carrega, limpa e padroniza o dataset.                                                                            |
| [`src/model.py`](src/model.py)                     | Define o modelo base `LogisticRegression`.                                                                       |
| [`src/server.py`](src/server.py)                   | Servidor Flower (FedAvg minimalista).                                                                            |
| [`src/client.py`](src/client.py)                   | Cliente Flower standalone (opcional).                                                                            |

---

### 🔧 Principais parâmetros (`analyze.py`)

| Categoria           | Parâmetro                                                                 | Descrição                                         |      |        |                                      |
| ------------------- | ------------------------------------------------------------------------- | ------------------------------------------------- | ---- | ------ | ------------------------------------ |
| **Dados**           | `--csv`, `--target-col`, `--test-size`                                    | Caminho do dataset e configuração do teste limpo. |      |        |                                      |
| **Simulação**       | `--clients`, `--rounds`, `--fraction-fit`                                 | N° de clientes, rounds e fração selecionada.      |      |        |                                      |
| **Heterogeneidade** | `--data-partition`, `--dirichlet-alpha`                                   | Tipo de particionamento e nível de não-i.i.d.     |      |        |                                      |
| **Poisoning**       | `--poisoned-clients`, `--poisoned-client-frac`                            | Define quem será envenenado.                      |      |        |                                      |
|                     | `--poison-schedule {constant / linear / step / list}`                      | Controla a taxa de poison por round. |
|                     | `--poison-start`, `--poison-end`, `--poison-step-rounds`, `--poison-list` | Configuração do schedule.                         |      |        |                                      |
| **Auditoria**       | `--client-test-size`                                                      | Ativa métricas locais por cliente.                |      |        |                                      |
| **Execução**        | `--force-central`, `--regen-poison`, `--seed`, `--run-id`                 | Modo de execução e reprodutibilidade.             |      |        |                                      |

---
## 🚀 Como Rodar
## 🚀 Modos de execução e exemplos de uso

### 🧪 1. Simulação (modo padrão)

```bash
python src/analyze.py \
  --csv data/ERENO-2.0-100K.csv --target-col class \
  --clients 8 --rounds 12 --fraction-fit 0.5 \
  --data-partition dirichlet --dirichlet-alpha 0.1 \
  --poisoned-clients "0,3" \
  --poison-schedule linear --poison-start 0.00 --poison-end 0.30 \
  --client-test-size 0.2
```

### 📊 2. Pós-análise (Δ, gráficos e CSV)

```bash
python src/analyze_results.py \
  --clean runs/<id>/results_clean.json \
  --poison runs/<id>/results_poison.json \
  --output runs/<id>/docs --rolling-window 3 --export-csv
```

### 🧮 3. Comparativo único (Δ em JSON/CSV)

```bash
python src/compare_export.py \
  --clean runs/<id>/results_clean.json \
  --poison runs/<id>/results_poison.json \
  --out-json runs/<id>/results_compare.json \
  --out-csv runs/<id>/results_compare.csv
```

### 👁️ 4. Auditoria por cliente

```bash
python src/plot_clients.py \
  --in runs/<id>/results_clients.json \
  --outdir runs/<id>/client_plots
```
---

## 📈 Métricas, cálculo de Δ e interpretação

### Métricas globais

* Accuracy
* Precision
* Recall
* F1-score

São avaliadas **no teste limpo global** após cada agregação FedAvg.

**Cálculo de Δ:**

```text
Δ_métrica = métrica_clean - métrica_poisoned
```

| Interpretação | Significado                            |
| ------------- | -------------------------------------- |
| Δ > 0         | Degradação (poison reduziu desempenho) |
| Δ ≈ 0         | Efeito neutro                          |
| Δ < 0         | Caso raro de “melhora” aparente        |

O arquivo `summary.json` traz Δ médio, mediano, máximo e final.

---

## 🧾 Auditoria por cliente e heterogeneidade

Com `--client-test-size > 0`, cada cliente:

* Avalia localmente seu próprio modelo;
* Registra `accuracy`, `precision`, `recall`, `f1`, `poison_rate`, `n_train_local`, `n_test_local`.

Gerados:

* `results_clients.json`
* `audit_clients.csv`

Gráficos:

* Heatmap cliente×round
* Curvas comparando clientes limpos e envenenados
* Barras no round final

**Dirichlet α:**

* α baixo ⇒ maior desbalanceamento e divergência entre clientes;
* Pode amplificar o impacto do envenenamento.

---

## 🔬 Resultados esperados e conclusões

* As curvas **Poisoned** tendem a ficar **abaixo** das **Clean** ao longo dos rounds.
* O **Δ** aumenta gradualmente, mostrando degradação acumulada.
* Em **ambientes não-i.i.d. (α baixo)**, o impacto é mais acentuado.
* `summary.json` mostra estatísticas (Δ médio, mediano, final, máximo).

Esses resultados confirmam a **vulnerabilidade do aprendizado federado** a ataques de *label poisoning*.

---

## ⚖️ Por que às vezes *Poisoned* > *Clean*?

Casos onde o modelo *poisoned* aparenta melhor desempenho podem ocorrer por:

1. **Seleção estocástica** (`fraction_fit < 1.0`) — subsets de clientes podem favorecer o grupo *poisoned*.
2. **Schedule inicial leve** — taxa de poison baixa nos primeiros rounds.
3. **Heterogeneidade extrema (α baixo)** — shards mais alinhados ao teste global.
4. **Ruído regularizador** — pequenas contaminações funcionam como regularização leve.

📊 **Dica:** interprete a tendência (média móvel) e o Δ final — não apenas valores isolados.

---

## 🧩 Troubleshooting e reprodutibilidade

| Problema                      | Solução                                               |
| ----------------------------- | ----------------------------------------------------- |
| Ray/Flower não disponíveis    | Usa modo **centralizado (fallback)**.                 |
| Métricas por cliente ausentes | Adicione `--client-test-size > 0`.                    |
| Erro de split/heterogeneidade | Aumente `--dirichlet-alpha` ou mude para `split`.     |
| Resultados vazios             | Verifique caminhos `--clean`, `--poison`, `--output`. |
| Diferenças entre execuções    | Fixe `--seed` e use `--run-id` descritivo.            |

---

## 🧠 Extensões e trabalhos futuros

* Estratégias de defesa (Trimmed Mean, Krum, Median).
* Novas métricas: AUC, Macro-F1, curvas Precision-Recall.
* Modelos complexos: CNNs, Decision Trees, MLPs.
* Tipos de ataque: *backdoor*, *feature poisoning*.
* Visualizações avançadas: convergência, dispersão e variação por cliente.

---

## ✅ Conclusão final

Se o **Δ (Clean − Poisoned)** for **positivo e consistente**, o *label poisoning* degradou o modelo.
O projeto fornece uma base sólida para estudar **ataques e defesas em aprendizado federado**, com código modular, parametrizável e reprodutível.

---

> **Autor:** Maxwel Martins da Silva
> **Python version:** 3.11.9
> **Sistema Operacional:** MS Windows 11
> **Frameworks:** Flower 1.20, Ray, Scikit-Learn, Pandas, Matplotlib
> **Licença:** Livre para fins acadêmicos e educacionais (GPLv3).

```
