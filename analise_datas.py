#!/usr/bin/env python3
"""Análise de sensibilidade às datas de treino/teste do projeto Perceptron.

Reaproveita tudo de projeto_perceptron.py (carga, atributos, normalização,
baselines, Perceptron, métrica) e muda APENAS o corte temporal entre treino e
teste, para verificar se o desempenho depende do período escolhido.

Cada cenário define um corte (por fração do histórico ou por data explícita) e,
opcionalmente, um deslocamento do início do treino.

Uso:
    python analise_datas.py              # cenários padrão, 10 sementes
    python analise_datas.py --rapido     # cenários padrão, 3 sementes
    python analise_datas.py --ativo PETR4
"""

import argparse
import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")              # backend sem janela: só salva o PNG
import matplotlib.pyplot as plt

# Reaproveita o projeto original (não reimplementa nada que já exista lá).
from projeto_perceptron import (
    ATIVO,
    PASTA_DADOS,
    PASTA_SAIDAS,
    LISTA_K,
    LISTA_EPOCAS,
    LISTA_ETA,
    SEMENTES,
    T_MIN,
    carregar_ativo,
    construir_atributos,
    dividir_normalizar,
    treinar_perceptron,
    prever,
    acuracia,
    baseline_majoritaria,
    baseline_limiar,
    agregar_resultados,
    celula,
)

# ---------------------------------------------------------------------------
# Cenários de datas
# ---------------------------------------------------------------------------
# Cada cenário é um dicionário:
#   nome          — rótulo usado nos relatórios
#   tipo          — "fracao" (fração do histórico no treino) ou "data" (data
#                   de início do teste)
#   valor         — fração (ex.: 0.70) ou data "AAAA-MM-DD"
#   inicio        — OPCIONAL: índice do primeiro dia usado no treino
#                   (padrão: T_MIN, do projeto original). Permite deslocar a
#                   janela de treino para frente, testando outro período.
CENARIOS_PADRAO = [
    {"nome": "70/30 (padrão original)", "tipo": "fracao", "valor": 0.70},
    {"nome": "60/40", "tipo": "fracao", "valor": 0.60},
    {"nome": "50/50", "tipo": "fracao", "valor": 0.50},
    {"nome": "80/20", "tipo": "fracao", "valor": 0.80},
    {"nome": "90/10", "tipo": "fracao", "valor": 0.90},
    {"nome": "treino até 2021, teste depois", "tipo": "data", "valor": "2022-01-01"},
    {"nome": "treino até 2022, teste depois", "tipo": "data", "valor": "2023-01-01"},
    {"nome": "treino até 2023, teste depois", "tipo": "data", "valor": "2024-01-01"},
]


# ---------------------------------------------------------------------------
# Corte temporal escolhido pelo cenário
# ---------------------------------------------------------------------------
def calcular_corte(df, cenario):
    """Converte o cenário em um índice de corte (primeiro dia do teste).

    O corte precisa garantir ao menos uma amostra de treino e uma de teste,
    respeitando [T_MIN+2, n-2].
    """
    n = len(df)
    if cenario["tipo"] == "fracao":
        corte = int(cenario["valor"] * n)
    elif cenario["tipo"] == "data":
        data_corte = pd.Timestamp(cenario["valor"])
        corte = int(df["data_pregao"].searchsorted(data_corte))
    else:
        raise ValueError(f"Tipo de cenário desconhecido: {cenario['tipo']!r}")

    if not (T_MIN + 2 <= corte <= n - 2):
        raise ValueError(
            f"corte={corte} fora do intervalo [{T_MIN + 2}, {n - 2}]."
        )

    inicio = int(cenario.get("inicio", T_MIN))
    if not (T_MIN <= inicio < corte - 1):
        raise ValueError(
            f"inicio={inicio} inválido (precisa estar entre {T_MIN} e {corte - 2})."
        )
    return corte, inicio


def montar_dados_data(df, k, corte, t_inicio_treino=T_MIN):
    """Versão parametrizada de montar_dados: o corte vem do cenário.

    Mesmas regras do projeto original: limiar vem da mediana de A[0:corte],
    normalização usa média/desvio do treino e o dia corte-1 é descartado.
    """
    n = len(df)
    X_bruto, ts, A = construir_atributos(df, k)

    limiar = float(np.median(A[:corte]))
    y = (A[ts + 1] > limiar).astype(int)

    mascara_treino = (ts >= t_inicio_treino) & (ts <= corte - 2)
    mascara_teste = (ts >= corte) & (ts <= n - 2)

    if mascara_treino.sum() == 0 or mascara_teste.sum() == 0:
        raise ValueError(
            f"Corte {corte} / início {t_inicio_treino} deixa treino ou teste vazio (k={k})."
        )

    X_tr, X_te, _, _ = dividir_normalizar(X_bruto, mascara_treino, mascara_teste)
    y_tr = y[mascara_treino]
    y_te = y[mascara_teste]

    idx_teste = ts[mascara_teste]
    A_teste = A[idx_teste]
    A_seguinte = A[idx_teste + 1]
    datas_teste = df["data_pregao"].to_numpy()[idx_teste]

    return X_tr, y_tr, X_te, y_te, limiar, A_teste, A_seguinte, datas_teste


# ---------------------------------------------------------------------------
# Experimento de um cenário
# ---------------------------------------------------------------------------
def rodar_grade(df, k, corte, inicio, sementes):
    """Grade completa (épocas × eta × sementes) para um dado k."""
    X_tr, y_tr, X_te, y_te, _, _, _, _ = montar_dados_data(df, k, corte, inicio)
    linhas = []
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


def rodar_cenario(df, cenario, sementes):
    """Executa um cenário: baselines + grade do Perceptron.

    Devolve:
        resumo    — dict com a linha de resumo do cenário (baselines + melhor)
        detalhe   — DataFrame por execução (k, épocas, eta, semente)
        tabela    — agregação por configuração (mesma do projeto original)
    """
    corte, inicio = calcular_corte(df, cenario)
    n = len(df)

    # Baselines nas mesmas amostras de teste do k=LISTA_K[0] (igual ao original).
    _, y_tr_b, _, y_te_b, limiar_b, A_te_b, _, _ = montar_dados_data(
        df, LISTA_K[0], corte, inicio
    )
    prev_b0 = baseline_majoritaria(y_tr_b, y_te_b)
    prev_b1 = baseline_limiar(A_te_b, limiar_b)
    ac_b0 = acuracia(y_te_b, prev_b0)
    ac_b1 = acuracia(y_te_b, prev_b1)

    # Grade completa em todos os k.
    partes = [rodar_grade(df, k, corte, inicio, sementes) for k in LISTA_K]
    detalhe = pd.concat(partes, ignore_index=True)

    tabela = agregar_resultados(detalhe)
    idx_treino = int(tabela["media_treino"].idxmax())
    melhor = tabela.loc[idx_treino]

    resumo = {
        "cenario": cenario["nome"],
        "corte": corte,
        "inicio_treino_idx": inicio,
        "data_inicio_treino": df["data_pregao"].iloc[inicio].date().isoformat(),
        "data_fim_treino": df["data_pregao"].iloc[corte - 2].date().isoformat(),
        "data_inicio_teste": df["data_pregao"].iloc[corte].date().isoformat(),
        "data_fim_teste": df["data_pregao"].iloc[n - 2].date().isoformat(),
        "n_amostras_treino": int(len(y_tr_b)),
        "n_amostras_teste": int(len(y_te_b)),
        "prop_1_treino": float(np.mean(y_tr_b)),
        "prop_1_teste": float(np.mean(y_te_b)),
        "limiar": float(limiar_b),
        "acuracia_b0": float(ac_b0),
        "acuracia_b1": float(ac_b1),
        "melhor_k": int(melhor["k"]),
        "melhor_epocas": int(melhor["epocas"]),
        "melhor_eta": float(melhor["eta"]),
        "media_teste_melhor": float(melhor["media_teste"]),
        "desvio_teste_melhor": float(melhor["desvio_teste"]),
        "minimo_teste_melhor": float(melhor["minimo_teste"]),
        "maximo_teste_melhor": float(melhor["maximo_teste"]),
        "media_treino_melhor": float(melhor["media_treino"]),
        "media_geral_teste": float(tabela["media_teste"].mean()),
        "desvio_geral_teste": float(tabela["media_teste"].std(ddof=0)),
        "erro_treino_zero": bool(np.any(detalhe["erro_treino_min"] == 0)),
    }
    return resumo, detalhe, tabela


def rodar_analise(df, cenarios, sementes):
    """Roda todos os cenários e devolve (resumo_df, detalhe_df)."""
    resumos = []
    detalhes = []
    for cenario in cenarios:
        try:
            resumo, detalhe, tabela = rodar_cenario(df, cenario, sementes)
        except ValueError as erro:
            print(f"\n[aviso] Cenário '{cenario['nome']}' ignorado: {erro}")
            continue

        resumos.append(resumo)
        detalhe = detalhe.copy()
        detalhe.insert(0, "cenario", cenario["nome"])
        detalhes.append(detalhe)

        imprimir_tabela_cenario(resumo, tabela)

    resumo_df = pd.DataFrame(resumos)
    detalhe_df = pd.concat(detalhes, ignore_index=True) if detalhes else pd.DataFrame()
    return resumo_df, detalhe_df


# ---------------------------------------------------------------------------
# Impressão no console
# ---------------------------------------------------------------------------
def imprimir_tabela_cenario(resumo, tabela):
    """Imprime B0, B1 e a tabela agregada de um cenário (formato do Diário)."""
    print(f"\n### Cenário: {resumo['cenario']}\n")
    print(f"- Treino: {resumo['data_inicio_treino']} → {resumo['data_fim_treino']} "
          f"({resumo['n_amostras_treino']} amostras; classe 1 = {100 * resumo['prop_1_treino']:.1f}%)")
    print(f"- Teste:  {resumo['data_inicio_teste']} → {resumo['data_fim_teste']} "
          f"({resumo['n_amostras_teste']} amostras; classe 1 = {100 * resumo['prop_1_teste']:.1f}%)")
    print(f"- Limiar (mediana de A no treino): {resumo['limiar']:.4f}")

    print("\n| Método / configuração | Semente(s) | Acurácia no teste | Observações |")
    print("|---|---|---|---|")
    print(f"| B0 — classe majoritária | — | "
          f"{celula(resumo['acuracia_b0'], 0.0, resumo['acuracia_b0'], resumo['acuracia_b0'])} | baseline |")
    print(f"| B1 — A[t] > limiar | — | "
          f"{celula(resumo['acuracia_b1'], 0.0, resumo['acuracia_b1'], resumo['acuracia_b1'])} | baseline |")

    rotulo_sementes = "—"
    for _, linha in tabela.iterrows():
        marca = " (melhor pelo treino)"
        valor = celula(linha["media_teste"], linha["desvio_teste"],
                       linha["minimo_teste"], linha["maximo_teste"])
        nome = (f"Perceptron k={int(linha['k'])}, épocas={int(linha['epocas'])}, "
                f"eta={linha['eta']}")
        print(f"| {nome} | {rotulo_sementes} | {valor} |{marca if linha.name == tabela['media_treino'].idxmax() else ''} |")


def imprimir_resumo_cenarios(resumo):
    """Tabela compacta comparando todos os cenários."""
    print("\n## Resumo dos cenários\n")
    print("| Cenário | Treino (datas) | Teste (datas) | B0 | B1 | Melhor Perceptron (k, épocas, eta) | Acurácia no teste (média ± desvio) |")
    print("|---|---|---|---|---|---|---|")
    for _, r in resumo.iterrows():
        treino = f"{r['data_inicio_treino']} → {r['data_fim_treino']}"
        teste = f"{r['data_inicio_teste']} → {r['data_fim_teste']}"
        valor = celula(r["media_teste_melhor"], r["desvio_teste_melhor"],
                       r["minimo_teste_melhor"], r["maximo_teste_melhor"])
        print(f"| {r['cenario']} | {treino} | {teste} "
              f"| {100 * r['acuracia_b0']:.1f}% | {100 * r['acuracia_b1']:.1f}% "
              f"| k={r['melhor_k']}, épocas={r['melhor_epocas']}, eta={r['melhor_eta']} "
              f"| {valor} |")


def imprimir_resumo_diario(resumo, sementes):
    """Bloco com números para colar no Diário (análise de sensibilidade)."""
    if resumo.empty:
        print("\nSem cenários válidos para resumir.")
        return

    original_nome = CENARIOS_PADRAO[0]["nome"]
    tem_original = original_nome in set(resumo["cenario"])

    idx_melhor_teste = int(resumo["media_teste_melhor"].idxmax())
    idx_pior_teste = int(resumo["media_teste_melhor"].idxmin())
    melhor_teste = resumo.loc[idx_melhor_teste]
    pior_teste = resumo.loc[idx_pior_teste]
    amplitude = melhor_teste["media_teste_melhor"] - pior_teste["media_teste_melhor"]

    print("\n## RESUMO PARA O DIÁRIO (ANÁLISE DE DATAS)\n")
    print(f"- Sementes usadas: {sementes[0]} a {sementes[-1]} ({len(sementes)} sementes)")
    print(f"- Cenários válidos: {len(resumo)}")

    if tem_original:
        orig = resumo[resumo["cenario"] == original_nome].iloc[0]
        print(f"- Cenário original ({original_nome}) — melhor Perceptron no teste: "
              f"{100 * orig['media_teste_melhor']:.1f}% ± {100 * orig['desvio_teste_melhor']:.1f}%")
        print(f"  - vs B0: {100 * (orig['media_teste_melhor'] - orig['acuracia_b0']):+.1f} p.p.")
        print(f"  - vs B1: {100 * (orig['media_teste_melhor'] - orig['acuracia_b1']):+.1f} p.p.")

    print(f"- Melhor cenário pelo teste (só informativo): {melhor_teste['cenario']} "
          f"({100 * melhor_teste['media_teste_melhor']:.1f}%)")
    print(f"- Pior cenário pelo teste: {pior_teste['cenario']} "
          f"({100 * pior_teste['media_teste_melhor']:.1f}%)")
    print(f"- Amplitude entre cenários (melhor–pior): {100 * amplitude:.1f} p.p.")
    print(f"- Desvio entre cenários: {100 * resumo['media_teste_melhor'].std(ddof=0):.1f} p.p.")
    print(f"- Erro de treino chegou a 0 em algum cenário: "
          f"{'sim' if resumo['erro_treino_zero'].any() else 'não'}")


# ---------------------------------------------------------------------------
# Gráfico comparativo
# ---------------------------------------------------------------------------
def gerar_grafico_cenarios(resumo, caminho):
    """Barras agrupadas (B0, B1, melhor Perceptron) por cenário."""
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "xtick.labelsize": 11,
        "ytick.labelsize": 12,
    })

    largura = 0.26
    x = np.arange(len(resumo))
    rotulos = [textwrap.fill(r, 18) for r in resumo["cenario"]]

    largura_fig = max(10.0, 2.6 * len(resumo))
    fig, ax = plt.subplots(figsize=(largura_fig, 7), facecolor="white")
    ax.set_facecolor("white")

    ax.bar(x - largura, 100 * resumo["acuracia_b0"], largura,
           label="B0 — classe majoritária", color="#9e9e9e")
    ax.bar(x, 100 * resumo["acuracia_b1"], largura,
           label="B1 — A[t] > limiar", color="#7fb3d5")
    ax.bar(x + largura, 100 * resumo["media_teste_melhor"], largura,
           yerr=100 * resumo["desvio_teste_melhor"], capsize=5,
           label="Melhor Perceptron", color="#2e7d32")

    for i, valor in enumerate(100 * resumo["acuracia_b0"]):
        ax.text(i - largura, valor + 1.0, f"{valor:.0f}",
                ha="center", va="bottom", fontsize=9)
    for i, valor in enumerate(100 * resumo["acuracia_b1"]):
        ax.text(i, valor + 1.0, f"{valor:.0f}",
                ha="center", va="bottom", fontsize=9)
    for i, valor in enumerate(100 * resumo["media_teste_melhor"]):
        ax.text(i + largura, valor + 1.0, f"{valor:.0f}",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(rotulos)
    ax.set_ylabel("Acurácia no teste (%)")
    ax.set_title("Análise de sensibilidade: acurácia por cenário de datas")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=11)

    fig.tight_layout()
    fig.savefig(caminho, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"\nGráfico comparativo salvo em {caminho}")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def argumentos():
    """Lê --ativo e --rapido."""
    parser = argparse.ArgumentParser(
        description="Análise de datas (treino/teste) do projeto Perceptron."
    )
    parser.add_argument("--ativo", default=ATIVO,
                        help=f"Código do ativo (padrão: {ATIVO})")
    parser.add_argument("--rapido", action="store_true",
                        help="Usa só as sementes 0, 1 e 2")
    return parser.parse_args()


def main():
    """Orquestra tudo."""
    args = argumentos()
    sementes = SEMENTES[:3] if args.rapido else SEMENTES

    df = carregar_ativo(PASTA_DADOS, args.ativo)
    print(f"\n## Análise de datas — {len(CENARIOS_PADRAO)} cenários × "
          f"{len(LISTA_K) * len(LISTA_EPOCAS) * len(LISTA_ETA)} configurações × "
          f"{len(sementes)} sementes\n")

    resumo, detalhe = rodar_analise(df, CENARIOS_PADRAO, sementes)

    if resumo.empty:
        print("\nNenhum cenário válido foi executado. Verifique as datas dos parquet.")
        return

    os.makedirs(PASTA_SAIDAS, exist_ok=True)
    caminho_resumo = os.path.join(PASTA_SAIDAS, "analise_datas_resumo.csv")
    caminho_detalhe = os.path.join(PASTA_SAIDAS, "analise_datas_por_execucao.csv")
    caminho_grafico = os.path.join(PASTA_SAIDAS, "analise_datas_grafico.png")

    resumo.to_csv(caminho_resumo, index=False)
    detalhe.to_csv(caminho_detalhe, index=False)
    print(f"\nResumo salvo em {caminho_resumo}")
    print(f"Resultados por execução salvos em {caminho_detalhe}")

    imprimir_resumo_cenarios(resumo)
    imprimir_resumo_diario(resumo, sementes)
    gerar_grafico_cenarios(resumo, caminho_grafico)


if __name__ == "__main__":
    main()
