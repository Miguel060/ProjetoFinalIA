# Análise de sensibilidade às datas de treino/teste

## 1. Objetivo

O `projeto_perceptron.py` usa **um corte fixo 70/30** na linha do tempo. Este
script, `analise_datas.py`, reaproveita o projeto inteiro e **muda as datas de
treino e teste** para responder a uma pergunta simples: *o desempenho do
Perceptron depende do período escolhido?*

A ideia é comparar cenários diferentes (frações do histórico, datas específicas,
eventualmente com o início do treino deslocado) mantendo **tudo o mais igual**:
mesmos atributos, mesmo limiar (mediana do treino), mesma normalização (média e
desvio do treino), mesmas sementes, mesma métrica (acurácia no teste) e os
mesmos baselines sem IA (B0 e B1).

## 2. Relação com o projeto original

- O **código do Perceptron, dos baselines, da normalização e da métrica** é
  importado de `projeto_perceptron.py`. Nada foi duplicado.
- A única diferença é que a função `montar_dados_data(df, k, corte, inicio)` é
  uma versão parametrizada de `montar_dados(df, k)`: em vez de fixar
  `FRACAO_TREINO = 0.70`, o corte vem do cenário.
- Os dois arquivos precisam estar **na mesma pasta** (`projeto_perceptron.py`
  ao lado de `analise_datas.py`) e os `.parquet` devem estar em `dados/`.
- O `projeto_perceptron.py` continua sendo a entrega principal. Este script é
  uma **análise adicional** para o Diário.

## 3. Como rodar

```bash
pip install -r requirements.txt
# coloque os .parquet em dados/
python analise_datas.py
```

Opções:

```bash
python analise_datas.py --rapido          # sementes 0, 1 e 2
python analise_datas.py --ativo PETR4     # troca o ativo (padrão: CMIG4)
```

Saídas geradas:

- `saidas/analise_datas_resumo.csv` — uma linha por cenário.
- `saidas/analise_datas_por_execucao.csv` — uma linha por
  `(cenário, k, épocas, eta, semente)`.
- `saidas/analise_datas_grafico.png` — comparativo em barras.
- Tabelas em markdown impressas no console.

## 4. Cenários

Os cenários ficam na lista `CENARIOS_PADRAO` no topo do script. Cada item é um
dicionário:

```python
{"nome": "60/40", "tipo": "fracao", "valor": 0.60}
{"nome": "treino até 2022", "tipo": "data", "valor": "2023-01-01"}
{"nome": "janela com treino deslocado", "tipo": "fracao", "valor": 0.60, "inicio": 60}
```

- `tipo="fracao"`: `valor` é a fração do histórico que fica no treino.
- `tipo="data"`: `valor` é a data do **primeiro dia do teste** (formato
  `AAAA-MM-DD`). Todas as datas anteriores viram treino.
- `inicio` (opcional): índice do primeiro dia usado no treino. Sem ele, o
  treino começa em `T_MIN` (como no projeto original). Útil para investigar
  outro período histórico.

Cenários inválidos (corte fora do intervalo, treino ou teste vazios) são
**avisados e ignorados**, sem interromper a execução.

## 5. O que é calculado por cenário

Para cada cenário o script:

1. Calcula o **corte** e as datas efetivas de treino e teste.
2. Roda **B0** (classe majoritária) e **B1** (`A[t] > limiar`) nas mesmas
   amostras de teste.
3. Roda a **grade completa** `k × épocas × η × sementes` do Perceptron.
4. Escolhe a **melhor configuração pelo treino** (maior acurácia média de
   treino), igual ao projeto original — nunca pelo teste.
5. Agrega média, desvio, mínimo e máximo da acurácia de teste.
6. Imprime a tabela do cenário em formato de markdown.

Todas as regras do roteiro original continuam valendo: limiar e parâmetros da
normalização vêm **somente do treino**, e o dia `corte-1` é descartado para o
rótulo não olhar o teste.

## 6. Como interpretar

- Compare a **acurácia de teste** do melhor Perceptron em cada cenário com
  **B0** e **B1**. Se a vantagem do Perceptron sobre os baselines
  desaparece em alguns cenários, o resultado não é robusto.
- O **desvio entre sementes** aparece como barra de erro no gráfico; cenários
  com pouco histórico de teste tendem a ter desvio grande.
- O script indica (apenas como informação) qual cenário teve a **maior acurácia
  de teste** e qual teve a **menor**. Isso **não** deve ser usado para escolher
  o modelo: escolher o cenário olhando o teste é a mesma armadilha que escolher
  hiperparâmetro pelo teste.
- A **melhor configuração** de Perceptron em cada cenário é escolhida pelo
  treino, como no roteiro.

## 7. Limitações e cuidados

- Cenários com **teste pequeno** produzem acurácia instável; interpretar com
  cautela.
- Cenários com **treino pequeno** aumentam a variância do Perceptron.
- Períodos diferentes atravessam regimes de mercado diferentes (juros, crises,
  eleições). A diferença entre cenários pode refletir **regime**, não o modelo.
- O limiar é sempre calculado **no treino do cenário**, então a definição de
  "alta volatilidade" muda de cenário para cenário; os números de acurácia
  entre cenários não são medindo exatamente a mesma fronteira.
- Nada disso é recomendação de investimento.

## 8. Mapa do código

- `calcular_corte` — converte cenário em índice de corte e índice inicial.
- `montar_dados_data` — versão parametrizada do `montar_dados` original.
- `rodar_grade` — grade `épocas × η × sementes` para um `k` fixo.
- `rodar_cenario` — baselines + grade + melhor pelo treino de um cenário.
- `rodar_analise` — loop sobre todos os cenários.
- `imprimir_tabela_cenario` — tabela em markdown por cenário.
- `imprimir_resumo_cenarios` — comparação compacta entre cenários.
- `imprimir_resumo_diario` — bloco de números para o Diário.
- `gerar_grafico_cenarios` — barras B0 × B1 × melhor Perceptron por cenário.
- `main` — orquestra tudo.

## 9. Resultados

Veja a saída do console e a pasta `saidas/`. Como no projeto original, nenhum
número de resultado é escrito à mão neste README: todos vêm da execução.

## 10. Referências

- Projeto principal: `README.md` e `projeto_perceptron.py`.
- RUSSELL, S.; NORVIG, P. *Inteligência Artificial*. 3. ed. Rio de Janeiro:
  Elsevier, 2013. (Capítulo sobre Perceptron.)
