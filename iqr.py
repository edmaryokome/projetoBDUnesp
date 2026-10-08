import pandas as pd
import numpy as np


def remover_outliers_iqr(df, fator=1.5):

    df_trabalho = df.copy()

    colunas_numericas = df_trabalho.select_dtypes(
        include=np.number
    ).columns

    mascara = pd.Series(
        True,
        index=df_trabalho.index
    )

    for coluna in colunas_numericas:

        q1 = df_trabalho[coluna].quantile(0.25)
        q3 = df_trabalho[coluna].quantile(0.75)

        iqr = q3 - q1

        limite_inferior = q1 - fator * iqr
        limite_superior = q3 + fator * iqr

        mascara &= (
            (df_trabalho[coluna] >= limite_inferior) &
            (df_trabalho[coluna] <= limite_superior)
        )

    df_limpo = (
        df_trabalho.loc[mascara]
        .reset_index(drop=True)
    )

    relatorio = {
        "metodo": "IQR",
        "parametros": {
            "fator": fator
        },
        "registros_originais": len(df_trabalho),
        "registros_removidos": (
            len(df_trabalho) - len(df_limpo)
        ),
        "registros_finais": len(df_limpo)
    }

    return df_limpo, relatorio