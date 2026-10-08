import pandas as pd
import numpy as np


#limites nos percentis 5% e 95%
def tratar_outliers_winsor(df, limite_inferior=0.05,
                           limite_superior=0.95):

    df_trabalho = df.copy()

    colunas_numericas = df_trabalho.select_dtypes(
        include=np.number
    ).columns

    valores_alterados = 0

    for coluna in colunas_numericas:

        limite_inf = df_trabalho[coluna].quantile(
            limite_inferior
        )

        limite_sup = df_trabalho[coluna].quantile(
            limite_superior
        )

        valores_originais = df_trabalho[coluna].copy()

        df_trabalho[coluna] = df_trabalho[coluna].clip(
            lower=limite_inf,
            upper=limite_sup
        )

        valores_alterados += (
            valores_originais != df_trabalho[coluna]
        ).sum()

    relatorio = {
        "metodo": "Winsorizacao",
        "parametros": {
            "limite_inferior": limite_inferior,
            "limite_superior": limite_superior
        },
        "registros_originais": len(df),
        "registros_removidos": 0,
        "registros_finais": len(df_trabalho),
        "valores_alterados": int(valores_alterados)
    }

    return df_trabalho, relatorio