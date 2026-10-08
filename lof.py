import numpy as np
from sklearn.neighbors import LocalOutlierFactor


def remover_outliers_lof(
    df,
    n_neighbors=20,
    contaminacao=0.05,
    n_jobs=-1
):

    # Criar cópia da base
    df_trabalho = df.copy()

    # Selecionar somente atributos numéricos
    colunas_numericas = df_trabalho.select_dtypes(
        include=np.number
    ).columns

    if len(colunas_numericas) == 0:
        raise ValueError(
            "A base não possui colunas numéricas."
        )

    X = df_trabalho[colunas_numericas]

    # Verificar valores ausentes
    if X.isna().any().any():
        raise ValueError(
            "Existem valores ausentes. "
            "Execute a imputação antes do LOF."
        )

    # Verificar quantidade de registros
    if len(X) <= n_neighbors:
        raise ValueError(
            "A quantidade de registros deve ser "
            "maior que n_neighbors."
        )

    # Criar o modelo LOF
    modelo = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contaminacao,
        n_jobs=n_jobs
    )

    # Identificar outliers
    classificacoes = modelo.fit_predict(X)

    # 1 = registro normal
    # -1 = outlier
    mascara = classificacoes == 1

    # Remover os registros classificados como outliers
    df_limpo = (
        df_trabalho.loc[mascara]
        .reset_index(drop=True)
    )

    # Criar relatório
    relatorio = {
        "metodo": "LOF",
        "parametros": {
            "n_neighbors": n_neighbors,
            "contaminacao": contaminacao,
            "n_jobs": n_jobs
        },
        "registros_originais": len(df_trabalho),
        "registros_removidos": (
            len(df_trabalho) - len(df_limpo)
        ),
        "registros_finais": len(df_limpo)
    }

    return df_limpo, relatorio