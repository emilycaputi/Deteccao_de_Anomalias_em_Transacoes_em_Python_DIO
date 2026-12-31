# Detecção de Fraudes em Cartão de Crédito

*Notebook* desenvolvido no Google Colab para o desafio de detecção de fraudes em transações de cartão de crédito (trilha de Python com IA)[cite: 2].

## O Problema e o Desbalanceamento

A base utilizada (`creditcard.csv`) é altamente desbalanceada: de acordo com a verificação no *notebook*, as transações normais (`Class = 0`) representam `99,83%` (`0,998273`) e as fraudes (`Class = 1`) correspondem a `0,17%` (`0,001727`), com `148` fraudes no conjunto de teste (`85.443` registos no total)[cite: 2].

Nesse cenário, a acurácia isolada não basta: a avaliação foca-se nas métricas da classe `1` (fraude):
- **Precisão:** proporção de alertas de fraude que correspondiam a fraudes reais.
- **Recall:** proporção de fraudes reais identificadas pelo modelo.
- **F1-score:** equilíbrio entre precisão e *recall*.

## Base de Dados

O ficheiro **não** é versionado neste repositório. O *notebook* lê os dados diretamente da URL[cite: 2]:
- `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`[cite: 2]

Colunas: `Time`, `Amount`, `Class` (`0` = normal, `1` = fraude) e variáveis anonimizadas por PCA (`V1`–`V28`)[cite: 2].

## Preparação dos Dados

No *notebook* submetido[cite: 2]:
1. Carregamento via `pd.read_csv(url)` e inspeção com `df.head()` e `df["Class"].value_counts(normalize=True)`[cite: 2].
2. Criação de `Amount_log = np.log1p(df["Amount"])` e `Amount_scaled` via `StandardScaler().fit_transform(df[["Amount"]])` antes da divisão[cite: 2].
3. Separação `X = df.drop("Class", axis=1)` e `y = df["Class"]`, seguida de `train_test_split(..., stratify=y, test_size=0.3, random_state=42)`[cite: 2].
4. Padronização adicional com `StandardScaler` (`fit_transform` em `X_train` e `transform` em `X_test`)[cite: 2].
5. Testes de reamostragem implementados: *undersampling* (`df_under`) e *oversampling* com `SMOTE()` (`X_res, y_res`)[cite: 2].

## Modelos e Comparação

Resultados obtidos nas execuções registadas no *notebook* (conjunto de teste com `148` fraudes)[cite: 2]:

| Modelo | Configuração no código | Precisão (Classe 1) | Recall (Classe 1) | F1-score (Classe 1) | Avaliação extra |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Logistic Regression | `max_iter=1000`, treinado em `X_train` | `0,87` | `0,66` | `0,75` | Curva ROC e **AUC: `0,9297`** (aviso de convergência do *lbfgs*) |
| Random Forest | `n_estimators=50`, `max_depth=10`, `class_weight="balanced"`, `n_jobs=-1`, `random_state=42` | `0,84` | `0,76` | `0,79` | `classification_report` |
| XGBoost | `scale_pos_weight=10`, `use_label_encoder=False`, `eval_metric="logloss"` | `0,94` | `0,78` | `0,85` | `feature_importances_` e SHAP |
| GridSearchCV (XGBoost) | `param_grid={"max_depth": [3, 5], "n_estimators": [50, 100]}`, `scoring="recall"`, `cv=3` | — | — | — | Melhor modelo: `{"max_depth": 5, "n_estimators": 100}` |

## Limiar de Decisão e Explicabilidade (SHAP)

- **Limiar de decisão:** as previsões nos relatórios usam o corte padrão de `.predict(...)` (não há ajuste explícito para `0,3` via `predict_proba` nas células executadas)[cite: 2].
- **Importância de variáveis e SHAP:** o *notebook* gera o gráfico de barras de `xgb.feature_importances_` e calcula `shap.Explainer(xgb)` em `X_test[:100]` com `shap.plots.bar(shap_values)` (gráfico guardado no *output*)[cite: 2].

## Ajustes e Próximos Passos

- O **XGBoost** obteve o melhor equilíbrio entre os modelos avaliados (`precisão 0,94`, `recall 0,78`, `F1-score 0,85`)[cite: 2].
- Melhorias recomendadas para uma próxima revisão: mover `StandardScaler` e `SMOTE` para dentro de um `Pipeline`, resolver o aviso de convergência da Regressão Logística, remover `use_label_encoder=False`, adicionar curva de Precisão-Recall e avaliar o relatório final do melhor estimador do `GridSearchCV`[cite: 2].

## Como Executar

1. Abre o *notebook* no Google Colab (com `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `matplotlib` e `shap`)[cite: 2].
2. Executa **Ambiente de execução → Reiniciar e executar tudo**.
3. Confere que os relatórios, a curva ROC e os gráficos de importância/SHAP permanecem visíveis[cite: 2].
