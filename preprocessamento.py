# ==========================================
# Pré-processamento da base de consumo elétrico
# ==========================================

import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Importa a função criada no módulo anterior
from carregar_dados import carregar_dados


def converter_tipos(df):
    """
    Converte Date e Time para DateTime
    e transforma colunas numéricas em float.
    """

    # Junta Data e Hora
    df["DateTime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )

    # Remove colunas antigas
    df = df.drop(columns=["Date", "Time"])

    # Converte demais colunas para float
    for coluna in df.columns:
        if coluna != "DateTime":
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    return df


def tratar_valores_ausentes(df):
    """
    Substitui valores ausentes pela mediana.
    """

    colunas_numericas = df.select_dtypes(include="number").columns

    imputador = SimpleImputer(strategy="median")

    df[colunas_numericas] = imputador.fit_transform(df[colunas_numericas])

    return df


def padronizar_dados(df):
    """
    Padroniza os atributos numéricos usando StandardScaler.
    """

    colunas_numericas = df.select_dtypes(include="number").columns

    scaler = StandardScaler()

    df[colunas_numericas] = scaler.fit_transform(df[colunas_numericas])

    return df


def salvar_base(df):
    """
    Salva a base processada.
    """

    raiz = Path(__file__).resolve().parent.parent
    destino = raiz / "data" / "processed"

    destino.mkdir(parents=True, exist_ok=True)

    arquivo_saida = destino / "base_preprocessada.csv"

    df.to_csv(arquivo_saida, index=False)

    print(f"\nBase salva em:\n{arquivo_saida}")


def executar_preprocessamento():

    print("=" * 50)
    print("INICIANDO PRÉ-PROCESSAMENTO")
    print("=" * 50)

    df = carregar_dados()

    print("\n1. Convertendo tipos...")
    df = converter_tipos(df)

    print("2. Tratando valores ausentes...")
    df = tratar_valores_ausentes(df)

    print("3. Padronizando atributos...")
    df = padronizar_dados(df)

    print("\nPré-processamento concluído!")

    print(f"Dimensão final: {df.shape}")

    salvar_base(df)


if __name__ == "__main__":
    executar_preprocessamento()