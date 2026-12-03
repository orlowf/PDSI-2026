# Encoders pré-treinados com cabeça temporal (experimento separado do CP3)

Branch `modelos-pretreinados`. O design do CP3 proíbe modelos pré-treinados; este experimento é à parte e não altera `cp3/` nem `outputs/checkpoint-3/`.

## Resultado principal (dobras oficiais do CP3: 393 jogos de treino, 100 de teste)

Teste, 100 jogos e 2 479 lances. **Avaliação posterior à primeira:** o teste do CP3 já tinha sido aberto. O gradient boosting, o PANNs e o WavLM foram avaliados numa 2ª abertura; o Whisper, a cabeça concatenada e a combinação, numa 3ª. As configurações foram todas escolhidas só fora da dobra, no treino. Fonte: `outputs/pretreinados/treino393/teste/metricas.csv` e `teste_combinacao/metricas.csv`.

| Modelo | Alertas | Acertos | Precisão | Recall | F1 teste | F1 fora da dobra |
|---|---:|---:|---:|---:|---:|---:|
| Gradient boosting (CP3, retreinado aqui) | 2 019 | 1 147 | 56,8% | 46,3% | 0,510 | 0,510 |
| PANNs + cabeça | 2 568 | 1 307 | 50,9% | 52,7% | 0,518 | 0,521 |
| WavLM + cabeça | 2 377 | 1 417 | 59,6% | 57,2% | 0,584 | 0,581 |
| Whisper large-v3 (só encoder) + cabeça | 2 271 | 1 454 | 64,0% | 58,7% | 0,612 | 0,602 |
| Whisper + WavLM concatenados + cabeça | 2 264 | 1 406 | 62,1% | 56,7% | 0,593 | 0,587 |
| **Combinação 0,75 Whisper + 0,25 WavLM** | 2 236 | 1 444 | 64,6% | 58,2% | **0,613** | 0,608 |

Com o mesmo número de alertas do gradient boosting em cada tempo (2 019), a combinação acerta 1 328 lances (precisão 65,8%, recall 53,6%, F1 0,590), e o gradient boosting 1 147.

Recall por classe no teste, no ponto de melhor F1:

| Classe (lances) | Gradient boosting | WavLM | Whisper | Combinação |
|---|---:|---:|---:|---:|
| Gol (343) | 89% | 83% | 77% | 79% |
| Finalização no alvo (1 092) | 38% | 49% | 52% | 50% |
| Finalização para fora (1 003) | 41% | 58% | 61% | 60% |
| Pênalti (31) | 26% | 29% | 39% | 39% |
| Expulsão (10) | 40% | 20% | 30% | 30% |

### Leitura

- **Os encoders de fala dão o maior ganho.** Whisper e WavLM sobem o F1 de 0,51 para ~0,58–0,61. O PANNs, treinado com sons em geral, quase empata com o gradient boosting. O sinal mais útil é a voz do narrador.
- **O ganho vem das finalizações.** O recall de finalização para fora sobe de 41% para ~60%, e o de finalização no alvo de 38% para ~50%. Em gol, o gradient boosting continua melhor (89% contra 77–79%).
- **A combinação não acrescenta nada no teste.** Fora da dobra ela ganhou 0,006 do Whisper sozinho; no teste, 0,001. O gradient boosting recebeu peso 0 na escolha.
- **Sem sinal de vazamento.** O F1 do teste fica a ±0,01 do F1 fora da dobra em todos os modelos. O gradient boosting reproduz o teste do CP3 (2 020 alertas e 1 140 acertos, F1 0,507). Os 393 jogos de treino são os mesmos do CP3, sem intersecção com o teste.
- Fine-tuning dos encoders não foi feito.

## Depois do teste: só fora da dobra (393 jogos de treino)

Nada aqui foi medido no teste. Fonte: `outputs/pretreinados/treino393/resumo_<encoder>.csv`, ponto de melhor F1.

| Variação | Precisão | Recall | Recall de gol | F1 |
|---|---:|---:|---:|---:|
| Gradient boosting (CP3) | 57,4% | 45,9% | 86,7% | 0,510 |
| Whisper (a configuração do teste) | 61,9% | 58,6% | 76,5% | 0,602 |
| Whisper, 3 sementes | 64,7% | 58,2% | | 0,613 |
| Whisper, camadas em 4 blocos | 67,2% | 55,7% | | 0,609 |
| **Whisper, 4 blocos + 3 sementes** | 64,9% | 59,3% | 76,9% | **0,620** |
| Dasheng 0.6B (sons em geral) | 63,7% | 59,3% | 81,5% | 0,614 |
| emotion2vec+ large (emoção na fala) | 31,0% | 40,8% | 56,0% | 0,353 |
| Whisper + Dasheng concatenados | 64,3% | 57,9% | 84,5% | 0,609 |
| Whisper + emotion2vec concatenados | 60,9% | 53,8% | 72,4% | 0,572 |

O Dasheng, de sons em geral, empata com o Whisper na configuração básica e acha mais gols. Isso enfraquece a leitura de que "fala é o que importa" (acima): o PANNs perde por ser menor, não por ser de sons gerais. O emotion2vec sozinho fica abaixo do gradient boosting. Juntar dois encoders não ganhou de cada um sozinho. Encerramos aqui; o teste não foi aberto uma quarta vez.

## Rodada inicial com 5 jogos locais (antes do acesso ao SoccerNet)

### Dados usados

A conta do Hugging Face desta máquina não tem acesso ao `SoccerNet/SoccerNet_raw_HQ`. Por isso só foram usados os **5 jogos de treino** cujo áudio já estava em `data/audio` (10 tempos, 146 lances-alvo). Os 7 jogos de teste com áudio local não foram tocados.

Os 5 jogos caem todos na dobra 4 da divisão do CP3. A validação cruzada foi então feita **com uma dobra por jogo**: cada modelo treina em 3 jogos, para no 4º e prevê o 5º. Continua separada por jogo, mas não usa as dobras de `divisao.json`.

### Resultados fora da dobra (5 jogos de treino, 146 lances)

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
| WavLM (fp32) | ~46 s |
| Whisper large-v3, só encoder (fp16) | ~33 s |
| Download e validação do áudio | ~50 s (recuperação HQ: 5–11 min) |

Espaço por jogo: 39 MB de atributos do CP3; embeddings de 22 MB (PANNs) e 8 MB (AST e WavLM). A validação cruzada (3 σ × 5 dobras) leva ~7 min por encoder.

## Como reproduzir

```bash
python -m pretreinados.extrair --jogos <jogos de treino> --encoders panns,ast,wavlm
python -m pretreinados.cv --experimento locais5 --encoder wavlm --dobras jogo
python -m pretreinados.extrair --n 100 --encoders panns,wavlm      # com acesso ao HF: 100 jogos de treino equilibrados por dobra
python -m pretreinados.cv --experimento treino100 --encoder wavlm  # dobras de divisao.json
```
