# Encoders pré-treinados com cabeça temporal (experimento separado do CP3)

Branch `modelos-pretreinados`. O design do CP3 proíbe modelos pré-treinados; este experimento é à parte e não altera `cp3/` nem `outputs/checkpoint-3/`.

## Montagem

- Encoders congelados, um vetor por segundo de áudio a 16 kHz (`pretreinados/panns.py`, `pretreinados/hf_encoders.py`):
  - **PANNs CNN14 16 kHz** (Zenodo 3987831, MD5 conferido): embedding `fc1` de 2048 dimensões numa janela de 2 s centrada em cada segundo.
  - **AST** (`MIT/ast-finetuned-audioset-10-10-0.4593`): tokens de patch de janelas de 10,24 s a cada 5 s, médias na frequência e por segundo (768 dimensões).
  - **WavLM** (`microsoft/wavlm-base-plus`): média das 12 camadas Transformer, depois média por segundo (768 dimensões).
- Cabeça temporal (`pretreinados/cabeca.py`): duas convoluções 1D residuais e um Transformer de 2 camadas (d = 192), sobre 2 min de contexto. Usa o alvo gaussiano do CP3 e a BCE com peso positivo do CP3, com parada antecipada pela perda num jogo de validação separado. Na inferência, janelas de 2 min a cada 30 s combinadas com peso de Hann.
- Pós-processamento e avaliação do CP3: suavização de 2 s, picos acima de um percentil por tempo, supressão a *d* s e pareamento um a um com ±15 s (`measure` do CP2). σ ∈ {2, 4, 6}, percentil e *d* escolhidos pelo F1 fora da dobra. Como o passo é de 1 s, e não de 0,5 s, a grade de percentis da cabeça vai de 90 a 99,5.
- Comparação: o gradient boosting do CP3 (`cp3.classico`), retreinado e avaliado nos mesmos jogos e nas mesmas dobras, com o seu procedimento original.

## Dados usados (limitação principal)

A conta do Hugging Face desta máquina não tem acesso ao `SoccerNet/SoccerNet_raw_HQ`. Por isso só foram usados os **5 jogos de treino** cujo áudio já estava em `data/audio` (10 tempos, 146 lances-alvo). Os 7 jogos de teste com áudio local não foram tocados.

Os 5 jogos caem todos na dobra 4 da divisão do CP3. A validação cruzada foi então feita **com uma dobra por jogo**: cada modelo treina em 3 jogos, para no 4º e prevê o 5º. Continua separada por jogo, mas não usa as dobras de `divisao.json`.

## Resultados fora da dobra (5 jogos de treino, 146 lances)

`outputs/pretreinados/locais5/resumo_*.csv`

| Modelo | Ponto | Alertas | Acertos | Precisão | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Gradient boosting (CP3) | melhor F1 | 207 | 70 | 33,8% | 47,9% | 0,397 |
| PANNs + cabeça | melhor F1 | 135 | 56 | 41,5% | 38,4% | 0,399 |
| AST + cabeça | melhor F1 | 150 | 62 | 41,3% | 42,5% | 0,419 |
| **WavLM + cabeça** | melhor F1 | 190 | 72 | 37,9% | 49,3% | **0,429** |
| PANNs + cabeça | mesmo nº de alertas do GB | 207 | 65 | 31,4% | 44,5% | 0,368 |
| AST + cabeça | mesmo nº de alertas do GB | 207 | 70 | 33,8% | 47,9% | 0,397 |
| WavLM + cabeça | mesmo nº de alertas do GB | 207 | 73 | 35,3% | 50,0% | 0,414 |

Recall por classe no ponto de melhor F1:

| Classe (lances) | Gradient boosting | PANNs | AST | WavLM |
|---|---:|---:|---:|---:|
| Gol (22) | 64% | 73% | 68% | 59% |
| Finalização no alvo (64) | 47% | 31% | 42% | 50% |
| Finalização para fora (55) | 42% | 31% | 35% | 44% |
| Pênalti (4) | 50% | 50% | 25% | 75% |
| Expulsão (1) | 100% | 100% | 0% | 0% |

### Leitura

- **Nenhuma diferença é conclusiva.** Com o mesmo número de alertas, o WavLM acerta 73 lances e o gradient boosting 70, de 146. Três lances estão dentro do ruído de 5 jogos. O F1 de 0,397 do gradient boosting aqui também não é comparável aos 0,507 do CP3, que vêm de 393 jogos de treino e 100 de teste.
- Fine-tuning (passo 6) não foi feito. A vantagem do WavLM não é confiável, e ajustar o encoder com 3 jogos de treino por dobra seria quase só sobreajuste.
- O teste não foi aberto. Avaliar no teste exige o áudio dos 100 jogos, e só 7 estão nesta máquina.

## Custo medido na Jetson Thor (por jogo, com o áudio já local)

| Etapa | Tempo |
|---|---:|
| Atributos do CP3 (log-mel e quadros) | 5–9 s |
| PANNs CNN14 | 4–5 s |
| AST | ~94 s |
| WavLM | ~46 s |

Espaço por jogo: 39 MB de atributos do CP3; embeddings de 22 MB (PANNs) e 8 MB (AST e WavLM). A validação cruzada (3 σ × 5 dobras) leva ~7 min por encoder.

## Como reproduzir

```bash
python -m pretreinados.extrair --jogos <jogos de treino> --encoders panns,ast,wavlm
python -m pretreinados.cv --experimento locais5 --encoder wavlm --dobras jogo
python -m pretreinados.extrair --n 100 --encoders panns,wavlm      # com acesso ao HF: 100 jogos de treino equilibrados por dobra
python -m pretreinados.cv --experimento treino100 --encoder wavlm  # dobras de divisao.json
```
