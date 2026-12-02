#!/usr/bin/env python3
"""Projeto Perceptron — prever dias de alta volatilidade na B3 (CMIG4).

Um único arquivo: carga dos dados, atributos, baselines sem IA, Perceptron
implementado à mão, experimentos com várias sementes, testes e saídas.

Uso:
    python projeto_perceptron.py            # grade completa (10 sementes)
    python projeto_perceptron.py --rapido   # só sementes 0..2
    python projeto_perceptron.py --ativo PETR4

Somente numpy, pandas, matplotlib e pyarrow. Nenhum sklearn.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # backend sem janela: só salva o PNG
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Constantes do projeto (nada de resultado escrito à mão)
# ---------------------------------------------------------------------------
PASTA_DADOS = "dados"      # *.parquet, um por ano (2019 a 2025)
ATIVO = "CMIG4"            # ativo do projeto (argparse: --ativo)
FRACAO_TREINO = 0.70
JANELA_VOLUME = 20
LISTA_K = [1, 5, 10]
LISTA_ETA = [0.001, 0.01, 0.1]
LISTA_EPOCAS = [20, 50]
SEMENTES = list(range(10))  # --rapido usa só 0..2
DESV_INICIAL = 0.1          # pesos iniciais ~ N(0, 0.1^2)

T_MIN = 20                  # primeiro t válido, igual para todo k
PASTA_SAIDAS = "saidas"
COLUNAS = [
    "data_pregao", "codbdi", "codneg", "tpmerc",
    "preabe", "premax", "premin", "preult", "voltot", "totneg",
]


# ---------------------------------------------------------------------------
# 1) Carga dos dados
# ---------------------------------------------------------------------------
def carregar_ativo(pasta=PASTA_DADOS, ativo=ATIVO):
    """Lê todos os parquet, filtra um único ativo e devolve a linha do tempo."""
    arquivos = sorted(glob.glob(os.path.join(pasta, "*.parquet")))
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum arquivo .parquet encontrado em '{pasta}/'. "
            "Coloque os arquivos do COTAHIST nessa pasta antes de rodar."
        )

    partes = []
    for caminho in arquivos:
        parte = pd.read_parquet(caminho)
        partes.append(parte[[c for c in COLUNAS if c in parte.columns]])
    bruto = pd.concat(partes, ignore_index=True)

    faltando = [c for c in COLUNAS if c not in bruto.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes nos parquet: {faltando}")

    # Filtros do COTAHIST: mercado à vista, lote padrão (02) e o ativo escolhido.
    codbdi = bruto["codbdi"].astype(str).str.strip().str.zfill(2)
    codneg = bruto["codneg"].astype(str).str.strip().str.upper()
    df = bruto[
        (bruto["tpmerc"] == 10)
        & (codbdi == "02")
        & (codneg == ativo.strip().upper())
    ].copy()

    df["data_pregao"] = pd.to_datetime(df["data_pregao"])
    df = df.sort_values("data_pregao").reset_index(drop=True)

    for coluna in ["preabe", "premax", "premin", "preult", "voltot", "totneg"]:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    # Limpeza: nulos, preços inválidos e máximas menores que as mínimas.
    antes = len(df)
    df = df.dropna(subset=["preabe", "premax", "premin", "preult", "voltot", "totneg"])
    df = df[(df["preabe"] > 0) & (df["premax"] >= df["premin"])]
    df = df.reset_index(drop=True)
    print(f"Linhas removidas na limpeza: {antes - len(df)}")

    assert df["data_pregao"].is_unique, "Datas repetidas para o mesmo ativo."
    assert len(df) > T_MIN + 10, "Poucos pregões para montar as amostras."

    print(f"\n## Dados\n")
    print(f"- Ativo: {ativo}")
    print(f"- Primeiro pregão: {df['data_pregao'].iloc[0].date()}")
    print(f"- Último pregão: {df['data_pregao'].iloc[-1].date()}")
    print(f"- Total de pregões: {len(df)}")
    return df


def descrever_divisao(df):
    """Imprime onde fica o corte 70/30 na linha do tempo."""
    n = len(df)
    corte = int(FRACAO_TREINO * n)
    print(f"- Corte 70/30 no índice {corte} (data {df['data_pregao'].iloc[corte].date()})")
    print(f"- Dias de treino: {corte} | dias de teste: {n - corte}")


# ---------------------------------------------------------------------------
# 2) Séries, alvo, atributos, divisão e normalização
# ---------------------------------------------------------------------------
def calcular_series(df):
    """Devolve as séries A (amplitude), C (corpo) e dV (volume relativo)."""
    preabe = df["preabe"].to_numpy(dtype=float)
    premax = df["premax"].to_numpy(dtype=float)
    premin = df["premin"].to_numpy(dtype=float)
    preult = df["preult"].to_numpy(dtype=float)
    voltot = df["voltot"].to_numpy(dtype=float)
    totneg = df["totneg"].to_numpy(dtype=float)

    A = (premax - premin) / preabe
    C = np.abs(preult - preabe) / preabe

    # Média do volume dos 20 dias ANTERIORES (shift(1)): só passado.
    serie_vol = pd.Series(voltot)
    media_vol = serie_vol.shift(1).rolling(JANELA_VOLUME).mean().to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        dV = voltot / media_vol - 1.0
    dV = np.where(np.isfinite(dV), dV, 0.0)

    return A, C, dV, totneg


def construir_atributos(df, k):
    """Matriz bruta de atributos (sem viés) para cada dia t válido.

    Atributos = [A[t], A[t-1], ..., A[t-k+1], C[t], dV[t], totneg[t]].
    """
    A, C, dV, totneg = calcular_series(df)
    n = len(df)
    ts = np.arange(T_MIN, n - 1)          # t válido: precisa de A[t+1]
    blocos = [A[ts - j] for j in range(k)]
    blocos += [C[ts], dV[ts], totneg[ts]]
    X = np.column_stack(blocos)
    return X, ts, A


def dividir_normalizar(X_bruto, mascara_treino, mascara_teste):
    """z-score por coluna usando média/desvio DO TREINO e acrescenta o viés."""
    X_tr = X_bruto[mascara_treino]
    X_te = X_bruto[mascara_teste]

    media = X_tr.mean(axis=0)
    desvio = X_tr.std(axis=0)             # ddof=0, igual à normalização
    desvio = np.where(desvio == 0, 1.0, desvio)

    X_tr = (X_tr - media) / desvio
    X_te = (X_te - media) / desvio

    # Viés na primeira posição (constante 1, não normalizado).
    X_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    X_te = np.column_stack([np.ones(len(X_te)), X_te])
    return X_tr, X_te, media, desvio


def montar_dados(df, k):
    """Monta treino/teste para um dado k.

    Devolve:
        X_treino, y_treino, X_teste, y_teste,
        limiar, A_teste, A_seguinte_teste, datas_teste
    """
    n = len(df)
    corte = int(FRACAO_TREINO * n)

    X_bruto, ts, A = construir_atributos(df, k)

    # Limiar calculado SÓ com o treino (mediana de A nos primeiros dias).
    limiar = float(np.median(A[:corte]))

    y = (A[ts + 1] > limiar).astype(int)

    # Treino descarta o dia corte-1 (o rótulo dele olharia para o teste).
    mascara_treino = (ts >= T_MIN) & (ts <= corte - 2)
    mascara_teste = (ts >= corte) & (ts <= n - 2)

    X_tr, X_te, _, _ = dividir_normalizar(X_bruto, mascara_treino, mascara_teste)
    y_tr = y[mascara_treino]
    y_te = y[mascara_teste]

    idx_teste = ts[mascara_teste]
    A_teste = A[idx_teste]
    A_seguinte = A[idx_teste + 1]
    datas_teste = df["data_pregao"].to_numpy()[idx_teste]

    return X_tr, y_tr, X_te, y_te, limiar, A_teste, A_seguinte, datas_teste


# ---------------------------------------------------------------------------
# 3) Baselines (sem IA) e métrica
# ---------------------------------------------------------------------------
def acuracia(y_real, y_previsto):
    """Fração de acertos. É a única métrica do projeto."""
    return float(np.mean(np.asarray(y_real) == np.asarray(y_previsto)))


def baseline_majoritaria(y_treino, y_teste):
    """B0: prevê sempre a classe mais frequente do treino."""
    classe = 1 if np.mean(y_treino) >= 0.5 else 0
    return np.full(len(y_teste), classe, dtype=int)


def baseline_limiar(A_teste, limiar):
    """B1: prevê 1 se a amplitude do próprio dia já supera o limiar."""
    return (np.asarray(A_teste) > limiar).astype(int)


def matriz_confusao(y_real, y_previsto):
    """Conta VP, VN, FP e FN (classe 1 = alta volatilidade)."""
    y_real = np.asarray(y_real)
    y_previsto = np.asarray(y_previsto)
    vp = int(np.sum((y_real == 1) & (y_previsto == 1)))
    vn = int(np.sum((y_real == 0) & (y_previsto == 0)))
    fp = int(np.sum((y_real == 0) & (y_previsto == 1)))
    fn = int(np.sum((y_real == 1) & (y_previsto == 0)))
    return vn, fp, fn, vp


def imprimir_matriz_confusao(titulo, y_real, y_previsto):
    """Imprime a matriz de confusão em markdown."""
    vn, fp, fn, vp = matriz_confusao(y_real, y_previsto)
    print(f"\n**Matriz de confusão — {titulo}** (acurácia {100 * acuracia(y_real, y_previsto):.1f}%)\n")
    print("| Real \\ Previsto | Previsto 0 | Previsto 1 |")
    print("|---|---|---|")
    print(f"| Real 0 | {vn} | {fp} |")
    print(f"| Real 1 | {fn} | {vp} |")


# ---------------------------------------------------------------------------
# 4) Perceptron implementado à mão
# ---------------------------------------------------------------------------
def prever(X, w):
    """Degrau: 1 se w·x >= 0, senão 0 (viés já está dentro de x)."""
    return (np.asarray(X) @ np.asarray(w) >= 0).astype(int)


def contar_erros(X, y, w):
    """Número de erros no conjunto dado."""
    return int(np.sum(prever(X, w) != np.asarray(y)))


def atualizar_pesos(w, x, y, y_previsto, eta):
    """Regra do Perceptron: w <- w + eta * (y - y_previsto) * x."""
    return w + eta * (y - y_previsto) * x


def treinar_perceptron(X, y, eta, epocas, semente, pesos_zero=False):
    """Treina o Perceptron e devolve (melhor_w, histórico de erros, menor erro).

    O pocket guarda o melhor w já visto no treino. Como os dados reais não são
    linearmente separáveis, o w final pode estar pior que um w anterior; o
    pocket evita devolver um modelo que piorou nas últimas épocas.
    """
    rng = np.random.default_rng(semente)
    if pesos_zero:
        w = np.zeros(X.shape[1])
    else:
        w = rng.normal(0.0, DESV_INICIAL, X.shape[1])

    melhor_w = w.copy()
    menor_erro = contar_erros(X, y, w)
    historico_erros = []

    for _ in range(epocas):
        ordem = rng.permutation(len(X))       # embaralha a cada época
        for i in ordem:
            y_previsto = 1 if X[i] @ w >= 0 else 0
            if y_previsto != y[i]:
                w = atualizar_pesos(w, X[i], y[i], y_previsto, eta)

        erro = contar_erros(X, y, w)          # erro no treino INTEIRO
        historico_erros.append(erro)
        if erro < menor_erro:                 # pocket
            melhor_w = w.copy()
            menor_erro = erro

    return melhor_w, historico_erros, menor_erro


# ---------------------------------------------------------------------------
# 5) Testes (rodam antes dos experimentos)
# ---------------------------------------------------------------------------
def teste_sem_vazamento(df, k=5):
    """Alterar preços de um dia futuro (t+5) não muda o vetor de atributos de t."""
    X_antes, ts, _ = construir_atributos(df, k)
    linha = len(ts) // 2
    t = int(ts[linha])
    pos_futuro = t + 5

    df2 = df.copy()
    for coluna in ["preabe", "premax", "premin", "preult"]:
        df2.loc[pos_futuro, coluna] = df2.loc[pos_futuro, coluna] * 1.5

    X_depois, _, _ = construir_atributos(df2, k)
    assert np.allclose(X_antes[linha], X_depois[linha]), "Vazamento no atributo do dia t!"


def teste_normalizacao(df):
    """Limiar vem do treino e as colunas de X_treino têm média 0 e desvio 1."""
    X_tr, _, _, _, limiar, _, _, _ = montar_dados(df, 3)
    corte = int(FRACAO_TREINO * len(df))
    _, _, A = construir_atributos(df, 3)
    assert np.isclose(limiar, float(np.median(A[:corte]))), "Limiar não veio do treino."

    bruto = X_tr[:, 1:]                        # sem a coluna de viés
    desvios = bruto.std(axis=0)
    validos = desvios > 0
    assert np.all(np.isclose(desvios[validos], 1.0, atol=1e-8)), "Desvio != 1 no treino."
    assert np.allclose(bruto[:, validos].mean(axis=0), 0.0, atol=1e-8), "Média != 0 no treino."


def teste_ordem_temporal(df):
    """Treino termina antes do teste e k não muda o número de amostras."""
    tamanhos = []
    for k in LISTA_K:
        X_tr, _, X_te, _, _, _, _, datas_te = montar_dados(df, k)
        tamanhos.append((len(X_tr), len(X_te)))
    assert len(set(tamanhos)) == 1, "Número de amostras muda com k."

    X_tr, _, _, _, _, _, _, datas_te = montar_dados(df, LISTA_K[0])
    corte = int(FRACAO_TREINO * len(df))
    ultima_treino = df["data_pregao"].iloc[corte - 2]
    primeira_teste = pd.Timestamp(datas_te[0])
    assert ultima_treino < primeira_teste, "Sobreposição temporal entre treino e teste."


def teste_aprende_separavel():
    """Em dados sintéticos separáveis, o erro de treino chega a 0."""
    rng = np.random.default_rng(0)
    n = 100
    nuvem_1 = rng.normal(loc=2.0, scale=0.3, size=(n, 2))
    nuvem_0 = rng.normal(loc=-2.0, scale=0.3, size=(n, 2))
    X = np.vstack([nuvem_1, nuvem_0])
    X = np.column_stack([np.ones(len(X)), X])          # viés
    y = np.array([1] * n + [0] * n)

    _, _, menor_erro = treinar_perceptron(X, y, eta=0.1, epocas=50, semente=0,
                                          pesos_zero=True)
    assert menor_erro == 0, "Perceptron não separou dados linearmente separáveis."


def teste_regra_e_reprodutibilidade():
    """A regra muda w exatamente por eta*(y-yh)*x e a semente é reprodutível."""
    w = np.array([0.1, -0.2, 0.3])
    x = np.array([1.0, 2.0, -1.0])
    y = 1
    y_previsto = 1 if x @ w >= 0 else 0
    assert y_previsto != y, "O exemplo do teste precisa estar errado."

    eta = 0.1
    w_novo = atualizar_pesos(w, x, y, y_previsto, eta)
    assert np.allclose(w_novo - w, eta * (y - y_previsto) * x), "Regra de aprendizado errada."

    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4))
    X[:, 0] = 1.0
    y_sint = (X[:, 1] + X[:, 2] > 0).astype(int)
    w_a, _, _ = treinar_perceptron(X, y_sint, 0.01, 20, 7)
    w_b, _, _ = treinar_perceptron(X, y_sint, 0.01, 20, 7)
    assert np.array_equal(w_a, w_b), "Semente não reprodutível."


def rodar_testes(df):
    """Roda os cinco testes e imprime OK em cada um."""
    print("\n## Testes\n")
    teste_sem_vazamento(df)
    print("1. Sem vazamento nos atributos: OK")
    teste_normalizacao(df)
    print("2. Limiar e normalização só com o treino: OK")
    teste_ordem_temporal(df)
    print("3. Ordem temporal e mesmo nº de amostras: OK")
    teste_aprende_separavel()
    print("4. Perceptron aprende dados separáveis: OK")
    teste_regra_e_reprodutibilidade()
    print("5. Regra de aprendizado e reprodutibilidade: OK")


# ---------------------------------------------------------------------------
# 6) Experimentos e agregação
# ---------------------------------------------------------------------------
def rodar_experimentos(df, sementes):
    """Grade (k, épocas, eta) × sementes. Devolve um DataFrame por execução."""
    linhas = []
    for k in LISTA_K:
        X_tr, y_tr, X_te, y_te, _, _, _, _ = montar_dados(df, k)
        for epocas in LISTA_EPOCAS:
            for eta in LISTA_ETA:
                for semente in sementes:
                    w, _, erro_min = treinar_perceptron(X_tr, y_tr, eta, epocas, semente)
                    linhas.append({
                        "k": k,
                        "epocas": epocas,
                        "eta": eta,
                        "semente": semente,
                        "acuracia_treino": acuracia(y_tr, prever(X_tr, w)),
                        "acuracia_teste": acuracia(y_te, prever(X_te, w)),
                        "erro_treino_min": erro_min,
                    })
    return pd.DataFrame(linhas)


def agregar_resultados(resultados):
    """Média, desvio, mínimo e máximo da acurácia de teste por configuração."""
    grupo = resultados.groupby(["k", "epocas", "eta"], as_index=False)
    tabela = grupo.agg(
        media_teste=("acuracia_teste", "mean"),
        desvio_teste=("acuracia_teste", "std"),
        minimo_teste=("acuracia_teste", "min"),
        maximo_teste=("acuracia_teste", "max"),
        media_treino=("acuracia_treino", "mean"),
    )
    tabela["desvio_teste"] = tabela["desvio_teste"].fillna(0.0)
    return tabela.sort_values(["k", "epocas", "eta"]).reset_index(drop=True)


def celula(media, desvio, minimo, maximo):
    """Formata 'xx.x% ± x.x% (xx.x%–xx.x%)' com 1 casa decimal."""
    return (f"{100 * media:.1f}% ± {100 * desvio:.1f}% "
            f"({100 * minimo:.1f}%–{100 * maximo:.1f}%)")


# ---------------------------------------------------------------------------
# 7) Saídas: console e gráfico
# ---------------------------------------------------------------------------
def imprimir_tabela(tabela, ac_b0, ac_b1, idx_treino, idx_teste, sementes):
    """Tabela no formato do Diário."""
    rotulo_sementes = f"{sementes[0]}–{sementes[-1]}"
    print("\n## Resultados\n")
    print("| Método / configuração | Semente(s) | Acurácia no teste: média ± desvio (mín–máx) | Observações |")
    print("|---|---|---|---|")
    print(f"| B0 — classe majoritária | — | {celula(ac_b0, 0.0, ac_b0, ac_b0)} | baseline sem IA |")
    print(f"| B1 — A[t] > limiar | — | {celula(ac_b1, 0.0, ac_b1, ac_b1)} | baseline sem IA |")

    for i, linha in tabela.iterrows():
        observacoes = []
        if i == idx_treino:
            observacoes.append("melhor pelo treino")
        if i == idx_teste:
            observacoes.append("melhor pelo teste (informativo)")
        nome = (f"Perceptron k={int(linha['k'])}, épocas={int(linha['epocas'])}, "
                f"eta={linha['eta']}")
        valor = celula(linha["media_teste"], linha["desvio_teste"],
                       linha["minimo_teste"], linha["maximo_teste"])
        print(f"| {nome} | {rotulo_sementes} | {valor} | {'; '.join(observacoes)} |")


def imprimir_erros(datas, A_teste, A_seguinte, limiar, y_real, y_previsto, limite=3):
    """Mostra alguns dias de teste em que o Perceptron errou."""
    print("\n**Dias de teste em que o Perceptron errou**\n")
    print("| Data | A[t] | A[t+1] | Limiar | Real | Previsto |")
    print("|---|---|---|---|---|---|")

    erros = 0
    for i in range(len(y_real)):
        if y_real[i] == y_previsto[i]:
            continue
        data = pd.Timestamp(datas[i]).date()
        print(f"| {data} | {A_teste[i]:.4f} | {A_seguinte[i]:.4f} | {limiar:.4f} "
              f"| {int(y_real[i])} | {int(y_previsto[i])} |")
        erros += 1
        if erros == limite:
            break

    if erros == 0:
        print("| — | — | — | — | — | — |")


def imprimir_resumo(melhor, ac_b0, ac_b1, acerto_zero, sementes):
    """Bloco 'RESUMO PARA O DIÁRIO', só números."""
    media = melhor["media_teste"]
    desvio = melhor["desvio_teste"]
    minimo = melhor["minimo_teste"]
    maximo = melhor["maximo_teste"]

    print("\n## RESUMO PARA O DIÁRIO\n")
    print(f"- Sementes usadas: {sementes[0]} a {sementes[-1]} ({len(sementes)} sementes)")
    print(f"- Melhor configuração (escolhida pelo treino): k={int(melhor['k'])}, "
          f"épocas={int(melhor['epocas'])}, eta={melhor['eta']}")
    print(f"- Acurácia no teste do melhor Perceptron: {100 * media:.1f}% ± {100 * desvio:.1f}%")
    print(f"- Diferença em relação a B0 (classe majoritária): {100 * (media - ac_b0):+.1f} pontos percentuais")
    print(f"- Diferença em relação a B1 (A[t] > limiar): {100 * (media - ac_b1):+.1f} pontos percentuais")
    print(f"- Desvio entre sementes: {100 * desvio:.1f} pontos percentuais")
    print(f"- Diferença melhor–pior semente: {100 * (maximo - minimo):.1f} pontos percentuais")
    print(f"- Erro de treino chegou a 0 em alguma execução: {'sim' if acerto_zero else 'não'}")


def gerar_grafico(ac_b0, ac_b1, media, desvio, caminho):
    """Gráfico único de barras: B0, B1 e melhor Perceptron."""
    plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
    })

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="white")
    ax.set_facecolor("white")

    rotulos = ["B0\n(classe majoritária)", "B1\n(A[t] > limiar)", "Melhor\nPerceptron"]
    valores = [100 * ac_b0, 100 * ac_b1, 100 * media]
    erros = [0.0, 0.0, 100 * desvio]

    barras = ax.bar(rotulos, valores, yerr=erros, capsize=8,
                    color=["#9e9e9e", "#7fb3d5", "#2e7d32"])

    for barra, valor in zip(barras, valores):
        ax.text(barra.get_x() + barra.get_width() / 2, valor + 1.0,
                f"{valor:.1f}%", ha="center", va="bottom", fontsize=14)

    ax.set_ylabel("Acurácia no teste (%)")
    ax.set_title("Acurácia no teste: baselines e melhor Perceptron")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(caminho, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"\nGráfico salvo em {caminho}")


# ---------------------------------------------------------------------------
# 8) Programa principal
# ---------------------------------------------------------------------------
def argumentos():
    """Lê --ativo e --rapido."""
    parser = argparse.ArgumentParser(description="Perceptron para volatilidade na B3.")
    parser.add_argument("--ativo", default=ATIVO, help="Código do ativo (padrão: CMIG4)")
    parser.add_argument("--rapido", action="store_true", help="Usa só as sementes 0, 1 e 2")
    return parser.parse_args()


def main():
    """Orquestra tudo na ordem do roteiro."""
    args = argumentos()
    sementes = SEMENTES[:3] if args.rapido else SEMENTES

    df = carregar_ativo(PASTA_DADOS, args.ativo)
    descrever_divisao(df)

    rodar_testes(df)

    os.makedirs(PASTA_SAIDAS, exist_ok=True)

    # ---- Baselines (mesmas amostras de teste, mesma métrica) ----
    _, y_tr, _, y_te, limiar, A_teste, A_seguinte, datas_teste = montar_dados(df, LISTA_K[0])

    print("\n## Baselines\n")
    print(f"- Proporção da classe 1 no treino: {100 * np.mean(y_tr):.1f}%")
    print(f"- Proporção da classe 1 no teste: {100 * np.mean(y_te):.1f}%")
    print(f"- Limiar (mediana de A no treino): {limiar:.4f}")

    prev_b0 = baseline_majoritaria(y_tr, y_te)
    prev_b1 = baseline_limiar(A_teste, limiar)
    ac_b0 = acuracia(y_te, prev_b0)
    ac_b1 = acuracia(y_te, prev_b1)

    imprimir_matriz_confusao("B0 (classe majoritária)", y_te, prev_b0)
    imprimir_matriz_confusao("B1 (A[t] > limiar)", y_te, prev_b1)

    # ---- Experimentos ----
    resultados = rodar_experimentos(df, sementes)
    caminho_csv = os.path.join(PASTA_SAIDAS, "resultados.csv")
    resultados.to_csv(caminho_csv, index=False)
    print(f"\nCSV com {len(resultados)} execuções salvo em {caminho_csv}")

    tabela = agregar_resultados(resultados)
    idx_treino = int(tabela["media_treino"].idxmax())
    idx_teste = int(tabela["media_teste"].idxmax())

    imprimir_tabela(tabela, ac_b0, ac_b1, idx_treino, idx_teste, sementes)

    # ---- Melhor configuração: matriz, erros e resumo ----
    melhor = tabela.loc[idx_treino]
    k_melhor = int(melhor["k"])
    epocas_melhor = int(melhor["epocas"])
    eta_melhor = float(melhor["eta"])

    X_tr, y_tr_m, X_te, y_te_m, limiar_m, A_te_m, A_seg_m, datas_m = montar_dados(df, k_melhor)
    w_melhor, _, _ = treinar_perceptron(X_tr, y_tr_m, eta_melhor, epocas_melhor, sementes[0])
    prev_melhor = prever(X_te, w_melhor)

    imprimir_matriz_confusao(
        f"melhor Perceptron (k={k_melhor}, épocas={epocas_melhor}, "
        f"eta={eta_melhor}, semente={sementes[0]})",
        y_te_m, prev_melhor,
    )
    imprimir_erros(datas_m, A_te_m, A_seg_m, limiar_m, y_te_m, prev_melhor)

    acerto_zero = bool(np.any(resultados["erro_treino_min"] == 0))
    imprimir_resumo(melhor, ac_b0, ac_b1, acerto_zero, sementes)

    melhor_teste = tabela.loc[idx_teste]
    print(f"\nSó como informação — melhor pelo TESTE: k={int(melhor_teste['k'])}, "
          f"épocas={int(melhor_teste['epocas'])}, eta={melhor_teste['eta']} "
          f"(média {100 * melhor_teste['media_teste']:.1f}%)")

    # ---- Gráfico ----
    gerar_grafico(
        ac_b0, ac_b1,
        float(melhor["media_teste"]), float(melhor["desvio_teste"]),
        os.path.join(PASTA_SAIDAS, "grafico_acuracia.png"),
    )


if __name__ == "__main__":
    main()
