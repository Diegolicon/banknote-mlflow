# Banknote Authentication — pipeline com MLflow

Classificação binária com uma rede MLP e dois experimentos controlados: entradas originais versus entradas padronizadas, utilizando MLflow para rastreamento de parâmetros e métricas.

## Dataset

Dataset: [Banknote Authentication, UCI](https://archive.ics.uci.edu/dataset/267/banknote+authentication), Volker Lohweg, DOI [10.24432/C55P57](https://doi.org/10.24432/C55P57), licença CC BY 4.0. São 1.372 observações originais, quatro atributos numéricos extraídos de imagens por transformações wavelet e classe binária. O código preserva os rótulos 0/1; F1, precisão, recall e ROC AUC usam classe 1 como positiva.

## Executar (Python 3.12)

Abra um terminal nesta pasta:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.pipeline
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python -m src.verify_run
.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Acesse http://127.0.0.1:5000. No Linux/macOS, substitua `.venv\Scripts\python` por `.venv/bin/python`. A primeira execução baixa o dataset oficial, se não estiver presente. As seguintes usam o arquivo local. O ambiente virtual não acompanha o ZIP.

`requirements-lock.txt` registra também as versões transitivas do ambiente Windows usado na execução. Os resultados reais estão em `RESULTADOS.md`.

Para configurações alternativas:

```powershell
.venv\Scripts\python -m src.pipeline --configs configs/01_sem_padronizacao.json configs/02_com_padronizacao.json
```

## Método

1. Baixar e validar os dados; registrar SHA-256 e fonte; remover linhas duplicadas antes da divisão para evitar que cópias atravessem conjuntos.
2. Dividir aproximadamente 60%/20%/20%, com estratificação por classe e semente 42. Os dois experimentos usam os mesmos índices.
3. Treinar a mesma MLP (16 e 8 neurônios ocultos, ReLU, Adam, 200 épocas) em duas configurações. Somente a padronização muda. O StandardScaler é ajustado exclusivamente no treino.
4. A cada época, registrar loss de treino, log loss e F1 de validação. Guardar o checkpoint com menor log loss de validação de cada configuração.
5. Comparar checkpoints pelo maior F1 de validação, desempatar por menor log loss e depois pelo nome.
6. Avaliar somente o modelo escolhido no teste. A avaliação final aparece em uma execução separada, identificada por `phase=final_test` e `selected_run_id`.

Não há retreino com treino+validação: o teste mede o checkpoint selecionado. O limiar é fixo em 0,5. Loss de treino inclui regularização e é calculada pelo otimizador ao longo das atualizações; a log loss de validação é calculada no fim da época, sem regularização. As curvas não representam exatamente a mesma função.

Uma única divisão/semente é suficiente para esta demonstração, mas não prova superioridade estatística ou desempenho em notas reais fora deste dataset. Repetir sementes e usar validação cruzada seria uma extensão, sem ajustar decisões a partir do teste já observado.

## Estrutura e rastreamento

| Caminho | Conteúdo |
|---|---|
| `src/data.py` | Download, validação, deduplicação e divisão |
| `src/pipeline.py` | Treinamento, rastreamento, seleção e teste |
| `configs/` | Duas configurações independentes com perguntas |
| `tests/` | Integridade das divisões e verificação das métricas |
| `reports/` | Evidências reais: métricas, curvas, predições e logs |
| `data/` | Arquivo original da UCI |
| `mlflow.db` / `mlartifacts/` | Banco e artefatos locais gerados pelo MLflow |

Cada treinamento é uma run dentro de um MLflow Experiment distinto. O identificador `batch_id` reúne as runs da mesma execução completa. O pipeline registra parâmetros, métricas por época, duração, quantidade de linhas, fonte/hash dos dados, índices das divisões, configurações, código-fonte, dependências, curvas e modelo com pré-processamento. Erros dentro de uma run fazem o MLflow marcá-la como FAILED.

`reports/latest.txt` indica a pasta da execução mais recente. `summary.json` é a evidência principal; `comparison.csv` permite comparar os experimentos. O banco e os modelos locais não devem ser versionados; as evidências exportadas podem ser incluídas no GitHub. Ao extrair o projeto em outro local, execute o pipeline para recriar o banco e os caminhos de artefatos nesse computador.

## Referências

- [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)
- [API scikit-learn do MLflow](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.sklearn.html)
- [UCI Machine Learning Repository - Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication)
