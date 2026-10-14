# Resultados da execução real

Execução: `20261002-203922-f95de0`, realizada em 02/10/2026. Consulte os valores completos em `reports/20261002-203922-f95de0/summary.json`.

Foram removidas 24 linhas duplicadas das 1.372 originais. Restaram 1.348 observações únicas, divididas em 808 para treino, 270 para validação e 270 para teste.

| Experimento | Melhor época | Acurácia de validação | F1 de validação | Log loss de validação |
|---|---:|---:|---:|---:|
| MLP sem padronização | 200 | 100% | 1,0000 | 0,000408 |
| MLP com padronização | 200 | 100% | 1,0000 | 0,000691 |

**Seleção:** os dois modelos empataram em F1; a MLP sem padronização foi escolhida pela menor log loss de validação, conforme o desempate definido antes da avaliação do teste.

**Teste final do modelo selecionado:** 270 acertos em 270 exemplos; acurácia de 100%, F1 de 1,0 e ROC AUC de 1,0. Log loss: 0,001295. A matriz de confusão está na pasta de relatórios.

**Resposta à pergunta:** nesta divisão, a padronização não melhorou F1 nem acurácia; ambos foram perfeitos. A configuração sem padronização teve menor log loss. Isso não demonstra que padronizar seja desnecessário em geral: o resultado é restrito a esta arquitetura, dataset e semente. Não se alteraram configurações após observar o teste.

## Rastro no MLflow

- Treino sem padronização: `ce4fce16aeca44abba1291e63516127d`.
- Treino com padronização: `fe8422d7db2c49ef9064bd103b586ae3`.
- Teste final: `8a78a8ba8da1499793637976a2ded469`.

O banco local também preserva tentativas FAILED relacionadas a permissões de arquivos temporários do ambiente de execução. Filtre pelo `batch_id` acima para encontrar a execução concluída. Os relatórios anteriores contêm apenas logs dessas tentativas.

## Verificação

Dois testes automatizados passaram: métricas em um caso conhecido e integridade/reprodutibilidade das divisões sem sobreposição. Execute `python -m src.verify_run` após o pipeline para verificar as runs persistidas, os históricos de 200 épocas e a reprodução das probabilidades pelo modelo recarregado.


