# Perceptron para prever dias de alta volatilidade na B3 (CMIG4)

## 1. Resumo

O projeto tenta prever se o **próximo pregão** da ação CMIG4 terá alta ou baixa
volatilidade, usando apenas informações disponíveis até o dia de hoje. A técnica
principal é um **Perceptron** com a regra de aprendizado escrita à mão, comparado
com dois baselines sem IA.

## 2. Como rodar

```bash
pip install -r requirements.txt
# coloque os arquivos .parquet do COTAHIST em dados/
python projeto_perceptron.py
```

Opções úteis:

```bash
python projeto_perceptron.py --rapido        # usa só as sementes 0, 1 e 2
python projeto_perceptron.py --ativo PETR4   # troca o ativo (padrão: CMIG4)
```

As saídas ficam em `saidas/`: `resultados.csv` e `grafico_acuracia.png`. Tabelas,
matrizes de confusão e exemplos de erro são impressos no console em markdown.

## 3. Dados

Os dados vêm do **COTAHIST (B3)**, um arquivo `.parquet` por ano. O código lê
todos os arquivos da pasta, concatena e filtra:

- `tpmerc == 10` (mercado à vista);
- `codbdi == "02"` (lote padrão);
- `codneg == ativo` (CMIG4 por padrão).

Os dias de todos os anos formam uma única linha do tempo, ordenada por data. O
ano serve apenas para localizar os arquivos.

A volatilidade é medida pela **amplitude do dia** `A_t = (premax_t − premin_t) / preabe_t`
e não pelo retorno entre dias consecutivos: os preços do COTAHIST não são
ajustados por desdobramentos e grupamentos, e um retorno entre dias poderia
"capturar" um evento societário que não é volatilidade de mercado.

## 4. A ideia

Volatilidade tem **agrupamento**: dias agitados costumam vir em sequência. Por
isso os últimos dias carregam informação sobre o comportamento de amanhã. O
modelo olha para as amplitudes recentes, o "corpo" do candle de hoje, o volume
relativo e o número de negócios.

## 5. Fórmulas

- Amplitude: `A_t = (premax_t − premin_t) / preabe_t`
- Rótulo: `y_t = 1 se A_{t+1} > mediana(A no treino), senão 0`
- Atributos: `A_t, …, A_{t−k+1}`, `C_t = |preult_t − preabe_t| / preabe_t`,
  `dV_t = voltot_t / média(voltot dos 20 dias anteriores) − 1`, `totneg_t`
- z-score: `x' = (x − μ_treino) / σ_treino`
- Degrau: `ŷ = 1 se w·x ≥ 0, senão 0`
- Regra: `w ← w + η·(y − ŷ)·x`, com `x_0 = 1` (viés)

## 6. Pipeline

```
dados (.parquet)
      │  filtrar ativo, limpar, ordenar por data
      ▼
séries A, C, dV, totneg
      │  montar uma amostra por dia t válido
      ▼
divisão 70/30 temporal  (sem embaralhar)
      │
      ▼
normalização (média e desvio do treino) + viés
      │
      ├── treino ──► Perceptron ──► teste (acuracidade)
      └── baselines B0 e B1 ──────► teste (mesma métrica)
```

## 7. Divisão temporal

Os pregões de todos os anos, em ordem, formam uma linha do tempo. Os **70% mais
antigos** treinam e os **30% mais recentes** testam. Não se embaralha: embaralhar
colocaria dias futuros no treino e inflaria artificialmente a acurácia, porque
dias vizinhos são parecidos.

O limiar da classe, a média e o desvio da normalização são calculados **somente
no treino** e reaproveitados no teste.

## 8. Perceptron

- **Regra de aprendizado:** `w ← w + η·(y − ŷ)·x`. Se o modelo acerta, nada muda;
  se erra, o peso anda na direção do exemplo.
- **Pocket:** como os dados reais não são linearmente separáveis, o vetor de pesos
  pode piorar no fim do treino. O pocket guarda o `w` de menor erro no treino e é
  ele que vai para o teste.
- **η (taxa de aprendizado):** controla o tamanho do passo.
- **Épocas:** número fixo de passagens pelo treino (não há critério de parada,
  pois o problema não converge a erro zero).
- **Semente:** define os pesos iniciais (`N(0, 0,1²)`) e a ordem de embaralhamento.
  Rodar duas vezes com a mesma semente dá exatamente os mesmos números.

## 9. Baselines

- **B0 — classe majoritária:** prevê sempre a classe mais frequente do treino.
  Mostra que a base não é 50%: há mais dias de baixa volatilidade.
- **B1 — limiar em um atributo:** prevê `1` se `A_t > limiar`. É o baseline
  difícil, porque usa a informação mais direta e o mesmo limiar do treino.

## 10. Experimentos

Grade de 3 valores de `k` × 2 valores de épocas × 3 valores de `η`, cada
configuração repetida com **10 sementes (0 a 9)**. A melhor configuração é
escolhida pela **maior acurácia média de treino** — nunca pelo teste, para não
escolher o modelo olhando a resposta. A melhor pelo teste é impressa apenas como
informação.

## 11. Limitações

- Um único ativo, um único período.
- A fronteira de decisão do Perceptron é linear (é uma hipótese).
- O limiar é fixo; mudanças de regime do mercado não são tratadas.
- Nada disso é recomendação de investimento.

## 12. Mapa do código

- `carregar_ativo` — lê os parquet, filtra o ativo, limpa e ordena os pregões.
- `descrever_divisao` — imprime o corte 70/30 e o tamanho de cada parte.
- `calcular_series` — calcula `A`, `C` e `dV` (volume relativo ao passado).
- `construir_atributos` — monta a matriz de atributos para cada `k`.
- `dividir_normalizar` — z-score com média/desvio do treino e coluna de viés.
- `montar_dados` — devolve treino, teste, limiar e dados auxiliares do teste.
- `acuracia` — fração de acertos (métrica única).
- `baseline_majoritaria` — B0.
- `baseline_limiar` — B1.
- `matriz_confusao` / `imprimir_matriz_confusao` — contagem e impressão em markdown.
- `prever` — função degrau.
- `contar_erros` — erros de um `w` num conjunto.
- `atualizar_pesos` — a regra `w ← w + η·(y − ŷ)·x`.
- `treinar_perceptron` — laço de épocas com embaralhamento e pocket.
- `teste_*` / `rodar_testes` — os cinco testes de sanidade.
- `rodar_experimentos` — grade × sementes.
- `agregar_resultados` — média, desvio, mínimo e máximo por configuração.
- `imprimir_tabela` — tabela no formato do Diário.
- `imprimir_erros` — exemplos de dias de teste em que o modelo errou.
- `imprimir_resumo` — bloco de números para o Diário.
- `gerar_grafico` — gráfico único de barras em `saidas/`.
- `main` — orquestra tudo.

## 13. Resultados

Veja a saída do console e a pasta `saidas/`. Nenhum número de resultado é escrito
à mão neste README.

## 14. Referências

- RUSSELL, S.; NORVIG, P. *Inteligência Artificial*. 3. ed. Rio de Janeiro:
  Elsevier, 2013. (Capítulo sobre Perceptron.)
