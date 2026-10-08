# Manipulação de dados
import pandas as pd
import numpy as np

# Visualização (será usada para inspeção inicial)
import matplotlib.pyplot as plt

# Caminhos de arquivos
from pathlib import Path

# ==========================================
# Carregamento da base Household Power Consumption
# ==========================================
def carregar_dados():
    """
    Carrega a base de consumo elétrico da pasta data/raw.

    Retorna:
        DataFrame com os dados carregados.
    """

    # Caminho da pasta raiz do projeto
    raiz_projeto = Path(__file__).resolve().parent.parent

    # Caminho do arquivo
    arquivo = raiz_projeto / "data" / "raw" / "household_power_consumption.txt"

    # Verifica se o arquivo existe
    if not arquivo.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado:\n{arquivo}"
        )

    # Leitura da base
    df = pd.read_csv(
        arquivo,
        sep=";",
        na_values="?",
        low_memory=False
    )

    return df


def inspecionar_dados(df):
    """
    Exibe informações iniciais da base.
    """

    print("=" * 50)
    print("INSPEÇÃO INICIAL DA BASE")
    print("=" * 50)

    print(f"\nDimensões: {df.shape[0]} linhas x {df.shape[1]} colunas")

    print("\nPrimeiras 5 linhas:")
    print(df.head())

    print("\nTipos das colunas:")
    print(df.dtypes)

    print("\nValores ausentes por coluna:")
    print(df.isnull().sum())


# Execução do arquivo
if __name__ == "__main__":

    dados = carregar_dados()
    inspecionar_dados(dados)