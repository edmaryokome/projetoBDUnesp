# ==========================================
# zscore.py
# Tratamento de outliers usando Z-Score
# =========================================

import pandas as pd
import numpy as np
from scipy.stats import zscore


def remover_outliers_zscore(df, limite=3):

    df_trabalho = df.copy()

    colunas_numericas = df_trabalho.select_dtypes(
        include=np.number
    ).columns

    z_scores = np.abs(
        zscore(
            df_trabalho[colunas_numericas],
            nan_policy="omit"
        )
    )

    if len(colunas_numericas) == 1:
        z_scores = z_scores.reshape(-1, 1)

    mascara = (z_scores <= limite).all(axis=1)

    df_limpo = df_trabalho.loc[mascara].reset_index(drop=True)

    relatorio = {
        "metodo": "Z-Score",
        "parametros": {
            "limite": limite
        },
        "registros_originais": len(df_trabalho),
        "registros_removidos": (
            len(df_trabalho) - len(df_limpo)
        ),
        "registros_finais": len(df_limpo)
    }

    return df_limpo, relatorio