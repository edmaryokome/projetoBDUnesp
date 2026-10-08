# ==========================================
# metadados.py
# Gerenciamento dos metadados dos experimentos
# ==========================================

import json
from pathlib import Path
from datetime import datetime


def criar_metadados(
    metodo,
    parametros,
    registros_originais,
    registros_removidos,
    registros_finais,
    tempo_execucao
):
    percentual_removido = (
        registros_removidos / registros_originais * 100
        if registros_originais > 0 else 0
    )

    metadados = {
        "metodo": metodo,
        "parametros": parametros,
        "registros_originais": registros_originais,
        "registros_removidos": registros_removidos,
        "registros_finais": registros_finais,
        "percentual_removido": round(percentual_removido, 4),
        "tempo_execucao_segundos": round(tempo_execucao, 4),
        "data_execucao": datetime.now().isoformat()
    }

    return metadados


def salvar_metadados(
    metadados,
    arquivo="tratamentos_outliers.json"
):
    raiz_projeto = Path(__file__).resolve().parent.parent.parent

    pasta_resultados = (
        raiz_projeto / "results" / "metadados"
    )

    pasta_resultados.mkdir(
        parents=True,
        exist_ok=True
    )

    caminho_arquivo = pasta_resultados / arquivo

    if caminho_arquivo.exists():

        with open(
            caminho_arquivo,
            "r",
            encoding="utf-8"
        ) as arquivo_json:

            registros = json.load(arquivo_json)

    else:
        registros = []

    registros.append(metadados)

    with open(
        caminho_arquivo,
        "w",
        encoding="utf-8"
    ) as arquivo_json:

        json.dump(
            registros,
            arquivo_json,
            indent=4,
            ensure_ascii=False
        )

    return caminho_arquivo