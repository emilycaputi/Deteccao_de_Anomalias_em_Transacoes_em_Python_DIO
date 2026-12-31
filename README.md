# Deteccao_de_Anomalias_em_Transacoes_em_Python_DIO

## Detecção de Fraudes em Cartão de Crédito

Notebook desenvolvido no Google Colab para o desafio de detecção de fraudes em transações de cartão de crédito (trilha de Python com IA).

## O Problema e o Desbalanceamento

A base utilizada (`creditcard.csv`) é altamente desbalanceada: transações normais (`Class = 0`) dominam amplamente o conjunto, enquanto fraudes (`Class = 1`) correspondem a cerca de `0,17%` dos registros.

Nesse cenário, a acurácia engana: um modelo que prevê `0` para tudo acerta mais de `99%` das transações sem detectar fraudes. Por isso, a análise foca nas métricas da classe `1` (fraude):
- **Recall:** proporção de fraudes reais identificadas.
- **Precisão:** proporção de alertas de fraude que realmente eram fraudes.
- **F1-score:** equilíbrio entre precisão e recall.

## Base de Dados

O arquivo **não** está no repositório (ultrapassa o limite de 100 MB do GitHub). O notebook lê direto da URL:
- `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

Colunas: `Time`, `Amount`, `Class` (`0` = normal, `1` = fraude) e variáveis transformadas por PCA (`V1`–`V28`).

## Preparação dos Dados

No código enviado:
1. Carregamento via `pd.read_csv(url)` e inspeção com `df.head()` e `df["Class"].value_counts(normalize=True)`.
2. Criação de `Amount_log = np.log1p(df["Amount"])` e `Amount_scaled` via `StandardScaler().fit_transform(df[["Amount"]])` antes da divisão.
3. Separação `X = df.drop("Class", axis=1)` e `y = df["Class"]`, seguida de `train_test_split(..., stratify=y, test_size=0.3, random_state=42)`.
4. Padronização adicional com `StandardScaler` (`fit_transform` em `X_train`, `transform` em `X_test`) gerando `X_train_scaled` e `X_test_scaled`.
5. Testes de reamostragem criados no código: undersampling (`df_under` pareando fraudes e normais com `random_state=42`) e oversampling com `SMOTE()` (`X_res, y_res`).

## Modelos e Comparação

Configurações presentes no código enviado (preencher métricas a partir das saídas salvas no Colab):

| Modelo | Configuração no código | Precision (Classe 1) | Recall (Classe 1) | F1-score (Classe 1) | Avaliação extra |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Logistic Regression | `max_iter=1000`, treinado em `X_train` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | Curva ROC e AUC (`[preencher AUC]`) |
| Random Forest | `n_estimators=50`, `max_depth=10`, `class_weight="balanced"`, `n_jobs=-1`, `random_state=42` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | `classification_report` |
| XGBoost | `scale_pos_weight=10`, `use_label_encoder=False`, `eval_metric="logloss"` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | `feature_importances_` e SHAP |
| GridSearchCV (XGBoost) | `param_grid={"max_depth": [3, 5], "n_estimators": [50, 100]}`, `scoring="recall"`, `cv=3` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | `[preencher pela saída do Colab]` | `grid.best_params_`: `[preencher]` |

## Limiar de Decisão e Explicabilidade (SHAP)

- **Limiar de decisão:** no código enviado, as previsões usam o corte padrão de `.predict(...)` (não há ajuste explícito para `0.3` via `predict_proba` no trecho colado). `[Registrar aqui se você testou 0.3 manualmente e qual foi o efeito.]`
- **Importância de variáveis e SHAP:** o notebook gera o gráfico de barras de `xgb.feature_importances_` e calcula `shap.Explainer(xgb)` em `X_test[:100]` com `shap.plots.bar(shap_values)`. `[Descrever aqui as principais variáveis que apareceram no gráfico salvo.]`

## O Que Eu Mudei em Relação à Expert

- Mantive a estrutura de experimentos com undersampling (`df_under`) e `SMOTE` (`X_res, y_res`) no código.
- Configurei o `GridSearchCV` no `XGBClassifier` com grade `max_depth` `[3, 5]` e `n_estimators` `[50, 100]` otimizando `recall` (`cv=3`).
- **Pendências identificadas para próxima iteração:** adicionar `import shap`, comentar/remover a linha de texto solta antes do gráfico de importância, mover `StandardScaler` e `SMOTE` para dentro de `Pipeline` (evitando pré-processamento antes do split), incluir curva Precision-Recall e teste de limiar `0.3`.

## Como Executar

1. Abra o notebook no Google Colab (verifique se `shap` e `imblearn` estão instalados).
2. Execute **Ambiente de execução → Reiniciar e executar tudo**.
3. Confirme que tabelas, curvas e gráficos permanecem salvos antes do commit.
