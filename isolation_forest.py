import numpy as np
from sklearn.ensemble import IsolationForest


def remover_outliers_isolation_forest(
    df,
    contaminacao=0.05,
    n_estimators=100,
    random_state=42
):

    # Criar uma cópia da base
    df_trabalho = df.copy()

    # Selecionar somente as colunas numéricas
    colunas_numericas = df_trabalho.select_dtypes(
        include=np.number
    ).columns

    if len(colunas_numericas) == 0:
        raise ValueError(
            "A base não possui colunas numéricas."
        )

    # Selecionar os dados para análise
    X = df_trabalho[colunas_numericas]

    # Verificar valores ausentes
    if X.isna().any().any():
        raise ValueError(
            "Existem valores ausentes. "
            "Execute a imputação antes do Isolation Forest."
        )

    # Criar o modelo
    modelo = IsolationForest(
        n_estimators=n_estimators,
        contamination=contaminacao,
        random_state=random_state,
        n_jobs=-1
    )

    # Ajustar o modelo e classificar os registros
    classificacoes = modelo.fit_predict(X)

    # 1 = normal
    # -1 = outlier
    mascara = classificacoes == 1

    # Remover registros identificados como outliers
    df_limpo = (
        df_trabalho.loc[mascara]
        .reset_index(drop=True)
    )

    # Criar relatório
    relatorio = {
        "metodo": "Isolation Forest",
        "parametros": {
            "contaminacao": contaminacao,
            "n_estimators": n_estimators,
            "random_state": random_state
        },
        "registros_originais": len(df_trabalho),
        "registros_removidos": (
            len(df_trabalho) - len(df_limpo)
        ),
        "registros_finais": len(df_limpo)
    }

    return df_limpo, relatorio