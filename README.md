# Ouvindo o gol · Signal FC

INF0413 · Processamento Digital de Sinais e Imagens · UFG

O projeto localiza lances de futebol **pela trilha de áudio** da transmissão. Narração, torcida e demais sons chegam misturados num só sinal, e o detector só recebe esse sinal: sem vídeo, sem transcrição. As anotações do SoccerNet-v2 servem de gabarito.

**Equipe:** Felipe Orlow de Oliveira Sene (202503999), Pedro Augusto Ferreira Matos (202504023), Murilo Uchôa Lima (202504021) e Gustavo Henrique Barros da Silva (202505701).

**Apresentações:** [prévia de 06/11](slides/Ouvindo%20o%20gol%20%E2%80%94%20Pr%C3%A9via%20do%20Semin%C3%A1rio.pdf) · [CP1 de 13/11](slides/checkpoint-1/Signal-FC-Checkpoint-1.pdf) · [CP2 de 27/11](slides/checkpoint-2/Signal-FC-Checkpoint-2.pdf) · CP3 e final de 04/12 ([PDF](slides/checkpoint-3/Signal-FC-Checkpoint-3.pdf), [PowerPoint](slides/checkpoint-3/Signal-FC-Checkpoint-3.pptx))

## 1. Introdução

Uma partida tem cerca de 90 minutos de transmissão e poucas dezenas de lances que importam. Hoje, achar esses lances é trabalho manual: alguém assiste ao jogo, anota e recorta. A ideia do projeto é usar a reação sonora como sensor. Quando acontece algo importante, o narrador e a torcida mudam: o som fica mais alto e mais agudo e se sustenta por alguns segundos.

A literatura já explorou esse sinal. Rui, Gupta e Acero (2000) detectaram a fala empolgada do locutor para extrair os melhores momentos do beisebol. Xiong et al. (2003) reconheceram aplausos e gritos da torcida para extrair melhores momentos do beisebol, do golfe e do futebol. O SoccerNet (GIANCOLA et al., 2018) tornou a localização de lances (*action spotting*) um problema com dados e medida padronizados, e o SoccerNet-v2 (DELIÈGE et al., 2021) ampliou as anotações para 17 classes em 500 jogos. Vanderplaetse e Dupont (2020) mostraram que somar o áudio ao vídeo melhora essa localização. Giancola e Ghanem (2021) mostraram que o contexto antes e depois do lance também ajuda. Do lado do áudio, redes pré-treinadas em grandes coleções de som, como o PANNs (KONG et al., 2020), ou de fala, como o wav2vec 2.0 (BAEVSKI et al., 2020), WavLM (CHEN et al., 2022) e Whisper (RADFORD et al., 2023), viraram extratores de representação de uso geral.

O projeto usa **só o áudio** e compara regras simples, aprendizado de máquina clássico e redes neurais no mesmo protocolo de avaliação.

## 2. Objetivos propostos

Na prévia de 06/11, propusemos: (1) encontrar os lances pelo áudio; (2) reduzir os alarmes falsos da regra inicial; (3) subir de nível de modelo (regras → ML clássico → rede pré-treinada → transformer) só com ganho de F1 na mesma avaliação; (4) usar um transformer com *fine-tuning* no nível mais alto; (5) gerar cortes automáticos dos lances; e (6) testar em outra transmissão (trechos da CazéTV). A Seção 6 avalia cada um.

## 3. Dados e avaliação

Usamos as **493 partidas** do SoccerNet-v2 com áudio validado, em seis competições. A divisão final (`outputs/checkpoint-3/divisao.json`) separa **393 jogos de treino** (10.244 lances), com validação cruzada em 5 dobras por jogo, e **100 jogos de teste** (2.479 lances). As classes-alvo são gol, pênalti, finalização no alvo, finalização para fora e expulsão (vermelho direto ou segundo amarelo).

Um **alerta** é um horário sugerido para revisar. Um acerto pareia o alerta com um lance anotado a até **±15 s**, e cada lance recebe no máximo um alerta. Reportamos precisão, recall e F1 sobre todos os alertas, além do recall por tipo de lance. Todos os parâmetros (limiar, suavização, distância mínima entre alertas, largura do alvo) foram escolhidos só no treino, fora da dobra. Mídia, áudio e representações ficam fora do git por causa do termo de uso do SoccerNet.

## 4. Métodos

**CP1 · regra de volume e tom.** Filtro de 300 a 3.400 Hz, volume RMS a partir da STFT e tom estimado com pYIN (MAUCH; DIXON, 2014), normalizados por tempo de jogo. Trechos acima do limiar por ao menos 2 s viram alertas. [Detalhes](docs/checkpoint-1.md)

**CP2 · emoção na voz.** Um wav2vec 2.0 ajustado para emoção na fala (WAGNER et al., 2023) estima a ativação em janelas de 4 s. A fusão com a regra agrupa alertas próximos. [Detalhes](outputs/checkpoint-2-integral/resumo.md)

**CP3 · modelos treinados do zero.** Todos geram uma nota por instante, treinada para subir perto de cada lance (alvo gaussiano). A curva é suavizada e os picos acima de um limiar viram alertas.
- *Gradient boosting* com 235 medidas por meio segundo: mel, MFCC e deltas, e quanto o som mudou em relação aos 30 s anteriores e aos 10 s seguintes.
- *TCN 1D* sobre o log-mel resumido a cada passo.
- *CNN 2D* sobre espectrogramas de 20 s.

[Detalhes](docs/checkpoint-3-resultados.md)

**Modelo final · encoder pré-treinado e cabeça temporal.** Um encoder congelado transforma o áudio em um vetor por segundo. No teste entraram o PANNs (sons em geral), o WavLM (fala) e o encoder do Whisper large-v3 (fala); depois, só no treino, o Dasheng (sons em geral; DINKEL et al., 2024) e o emotion2vec (emoção na fala; MA et al., 2023). Uma cabeça pequena (convolução e transformer sobre 120 s de contexto) é treinada por nós para dar a nota por segundo. Só a cabeça é treinada. [Detalhes](docs/modelos-pretreinados-resultados.md)

## 5. Resultados

### No teste (100 jogos, 2.479 lances)

| Método | Alertas | Acertos | Precisão | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regra de volume e tom (CP1) | 2.849 | 834 | 29,3% | 33,6% | 0,313 |
| Fusão com o wav2vec (CP2) | 5.337 | 1.424 | 26,7% | 57,4% | 0,364 |
| CNN 2D (CP3) | 3.023 | 1.018 | 33,7% | 41,1% | 0,370 |
| TCN 1D (CP3) | 2.932 | 1.200 | 40,9% | 48,4% | 0,444 |
| Gradient boosting (CP3) | 2.020 | 1.140 | 56,4% | 46,0% | 0,507 |
| PANNs + cabeça | 2.568 | 1.307 | 50,9% | 52,7% | 0,518 |
| WavLM + cabeça | 2.377 | 1.417 | 59,6% | 57,2% | 0,584 |
| **Whisper + cabeça** | 2.271 | 1.454 | **64,0%** | **58,7%** | **0,612** |

O teste foi aberto uma vez no CP3 e mais duas vezes para os modelos pré-treinados, sempre com a configuração já fixada no treino. Nos modelos pré-treinados, o F1 de teste ficou a ±0,01 do F1 fora da dobra, sem sinal de vazamento.

Recall por tipo de lance no teste, comparando o gradient boosting retreinado nas mesmas dobras com o Whisper:

| Tipo de lance | Gradient boosting | Whisper + cabeça |
| --- | ---: | ---: |
| Gol (343) | 89% | 77% |
| Finalização no alvo (1.092) | 38% | 52% |
| Finalização para fora (1.003) | 41% | 61% |
| Pênalti (31) | 26% | 39% |
| Expulsão (10) | 40% | 30% |

O ganho veio das finalizações: 346 a mais encontradas, contra 42 gols a menos. A queda em gols tem uma causa visível nos dados de treino: 1.171 dos 1.284 gols têm uma finalização no alvo anotada até 2 s antes. Como cada alerta só vale para um lance, o alerta que fica com a finalização deixa o gol sem par, mesmo quando o momento foi encontrado.

**Para quem assiste.** Nos jogos de treino, com o mesmo limiar do teste, os cortes de 30 s em volta dos alertas somam 12 min por jogo, contra 92 min do jogo inteiro, e trazem 58,6% dos lances e 76,5% dos gols. Sorteando 12 min de cortes, acharíamos 10,9% dos lances e 7,2% dos gols. Um limiar mais baixo dá 28 min de cortes com 78,3% dos lances (`python -m pretreinados.tempo_assistido`).

**Depois do teste, só no treino.** Na validação cruzada dos 393 jogos de treino, o Whisper do teste faz 0,602 (o gradient boosting, 0,510). A média de 3 cabeças com sementes diferentes leva a 0,613, a separação das 32 camadas em 4 blocos a 0,609, e as duas juntas a **0,620** (precisão 64,9%, recall 59,3%). Metas auxiliares por tipo de lance e a junção com as medidas do CP3 não ajudaram. Com a mesma cabeça, o Dasheng faz 0,614 e acha 81,5% dos gols (o Whisper, 76,5%); o emotion2vec fica em 0,353, e juntar qualquer um deles ao Whisper não passou de cada um sozinho. Paramos aqui, sem abrir o teste uma quarta vez.

## 6. Discussão

### Alcance dos objetivos

| Objetivo proposto | Resultado | Situação |
| --- | --- | --- |
| 1. Achar os lances pelo áudio | 58,7% dos lances com 64,0% de precisão no teste | Alcançado |
| 2. Reduzir os alarmes falsos | Precisão de 26,7% (CP2) para 64,0% nos mesmos jogos | Alcançado |
| 3. Subir de nível só com ganho de F1 | 0,313 → 0,507 → 0,518 → 0,612 | Alcançado |
| 4. Transformer com *fine-tuning* | Encoders congelados; só a cabeça foi treinada | Parcial |
| 5. Cortes automáticos | Cortes de 30 s por alerta (`python -m cp3.cortes`) | Alcançado |
| 6. Teste em outra transmissão | Não realizado | Não feito |

A proposta falava em ouvir a voz do narrador, mas o modelo recebe a trilha inteira. A hipótese de que um modelo de fala seria o melhor não se sustentou: o Dasheng, de sons em geral, empatou com o Whisper no treino, e o emotion2vec, de emoção na voz, ficou abaixo do gradient boosting. O que separa os encoders é o tamanho e a quantidade de áudio de treino, não o tipo de som; o PANNs, menor, quase empata com o gradient boosting.

### Comparação com a literatura

| Trabalho | Dados e medida | Resultado |
| --- | --- | --- |
| Xiong et al. (2003) | 1 jogo de futebol; trechos de torcida | 22 de 54 trechos achados; 15% das detecções corretas |
| Vanderplaetse e Dupont (2020) | SoccerNet, 3 classes; mAP médio com tolerância de 5 a 60 s | Só áudio 31,0%; só vídeo 50,2%; juntos 56,0% |
| Giancola e Ghanem (2021) | SoccerNet-v2, 17 classes; mAP médio | 53,4% com vídeo |
| Este trabalho | SoccerNet-v2, 100 jogos, 5 classes; ±15 s | Só áudio: precisão 64,0%, recall 58,7% |

Os números não se comparam diretamente, porque classes, medida e tolerância mudam de um trabalho para outro. Xiong et al. chamam de precisão o que aqui é recall. Três pontos, porém, vão na mesma direção da literatura:

- **A reação sonora marca o lance.** Xiong et al. usaram aplausos e torcida. Aqui, até a regra de volume do CP1 achou 36 dos 55 gols.
- **O áudio é mais forte em gols do que em cartões.** Na classificação de Vanderplaetse e Dupont, o áudio sozinho supera o vídeo em gols (mAP de 77,3 contra 67,7) e fica muito abaixo em cartões (19,2 contra 60,5). Aqui, gols têm o maior recall e expulsões ficam entre os menores.
- **O contexto em volta do lance importa.** Como no NetVLAD++, que separa o antes e o depois do lance, as medidas mais úteis do gradient boosting comparam o som com os 30 s anteriores e os 10 s seguintes, e a cabeça final olha 120 s.

Duas diferenças limitam a comparação. Não medimos o vídeo no mesmo protocolo, e não usamos o mAP médio do SoccerNet.

### Limites

Pênaltis (31) e expulsões (10) são poucos no teste, e o recall dessas classes varia muito. O pareamento um a um penaliza lances encadeados (finalização seguida de gol). Todos os jogos são do SoccerNet: não sabemos como o modelo se comporta com outro narrador, outra língua ou outra mixagem.

## 7. Conclusão

No mesmo teste de 100 jogos, o F1 subiu de 0,313 (regra do CP1) e 0,364 (fusão do CP2) para 0,507 com o gradient boosting do CP3 e **0,612 com o encoder do Whisper e uma cabeça temporal**. A precisão foi de 26,7% para 64,0%, o principal objetivo depois do CP1. Os encoders pré-treinados grandes, de fala ou de sons em geral, foram os mais úteis, e a emoção na voz sozinha não bastou. Faltam o *fine-tuning* do encoder e o teste em outra transmissão.

## Como reproduzir

Requer Python 3.12, FFmpeg e acesso ao SoccerNet no Hugging Face (`hf auth login`). Os detalhes estão nos documentos da Seção 4; os cortes saem com `python -m cp3.cortes`.

```bash
python -m cp3.divisao && python -m cp3.extrair && python -m cp3.classico && python -m cp3.teste
python -m pretreinados.extrair --n 393 --encoders whisper_large
python -m pretreinados.cv --experimento treino393 --encoder whisper_large
```

O teste tem trava por hash da configuração (`trava.json`).

## Referências

- BAEVSKI, A. et al. wav2vec 2.0: a framework for self-supervised learning of speech representations. NeurIPS, 2020.
- CHEN, S. et al. WavLM: large-scale self-supervised pre-training for full stack speech processing. IEEE JSTSP, 2022.
- DINKEL, H. et al. Scaling up masked audio encoder learning for general audio classification. Interspeech, 2024. [arXiv](https://arxiv.org/abs/2406.06992)
- DELIÈGE, A. et al. SoccerNet-v2: a dataset and benchmarks for holistic understanding of broadcast soccer videos. CVPR Workshops, 2021. [DOI](https://doi.org/10.1109/CVPRW53098.2021.00508)
- GIANCOLA, S. et al. SoccerNet: a scalable dataset for action spotting in soccer videos. CVPR Workshops, 2018.
- GIANCOLA, S.; GHANEM, B. Temporally-aware feature pooling for action spotting in soccer broadcasts. CVPR Workshops, 2021. [arXiv](https://arxiv.org/abs/2104.06779)
- KONG, Q. et al. PANNs: large-scale pretrained audio neural networks for audio pattern recognition. IEEE/ACM TASLP, 2020. [DOI](https://doi.org/10.1109/TASLP.2020.3030497)
- MA, Z. et al. emotion2vec: self-supervised pre-training for speech emotion representation. arXiv, 2023. [arXiv](https://arxiv.org/abs/2312.15185)
- MAUCH, M.; DIXON, S. pYIN: a fundamental frequency estimator using probabilistic threshold distributions. ICASSP, 2014. [DOI](https://doi.org/10.1109/ICASSP.2014.6853678)
- RADFORD, A. et al. Robust speech recognition via large-scale weak supervision. ICML, 2023.
- RUI, Y.; GUPTA, A.; ACERO, A. Automatically extracting highlights for TV baseball programs. ACM Multimedia, 2000.
- VANDERPLAETSE, B.; DUPONT, S. Improved soccer action spotting using both audio and video streams. CVPR Workshops, 2020. [arXiv](https://arxiv.org/abs/2011.04258)
- WAGNER, J. et al. Dawn of the transformer era in speech emotion recognition: closing the valence gap. IEEE TPAMI, 2023. [arXiv](https://arxiv.org/abs/2203.07378)
- XIONG, Z. et al. Audio events detection based highlights extraction from baseball, golf and soccer games in a unified framework. ICME, 2003. [DOI](https://doi.org/10.1109/ICME.2003.1221333)
