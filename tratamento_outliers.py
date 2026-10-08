import time

from carregar_dados import carregar_dados
from outliers.zscore import remover_outliers_zscore
from outliers.iqr import remover_outliers_iqr
from outliers.winsor import tratar_outliers_winsor
from outliers.isolation_forest import remover_outliers_isolation_forest
from utils.metadados import criar_metadados, salvar_metadados
from outliers.lof import remover_outliers_lof

from preprocessamento import converter_tipos, tratar_valores_ausentes


# ============================================================
# CARREGAMENTO DA BASE
# ============================================================

df = carregar_dados()

print("=" * 50)
#print("TRATAMENTO DE OUTLIERS - Z-SCORE")
#print("TRATAMENTO DE OUTLIERS - IRQ")
#print("TRATAMENTO DE OUTLIERS - Isolation Forest")
print("TRATAMENTO DE OUTLIERS - LOF")
print("=" * 50)

print(f"\nRegistros originais: {len(df)}")

# Converter os tipos
df = converter_tipos(df)

# Tratar os valores ausentes
df = tratar_valores_ausentes(df)

# Amostra para teste funcional do LOF
df_teste = df.sample(
    n=10000,
    random_state=42
).reset_index(drop=True)

###Fim carregamento

# ============================================================
# APLICAÇÃO REMOÇÃO OUTLIERS
# ============================================================


#inicio = time.perf_counter()

#df_zscore, relatorio = remover_outliers_zscore(df)
#df_iqr, relatorio = remover_outliers_iqr(df)
#df_winsor, relatorio = tratar_outliers_winsor(df)

##isolation_forest
#df_isolation, relatorio = remover_outliers_isolation_forest(
#    df,
#    contaminacao=0.05,
#    n_estimators=100,
#    random_state=42
#)

#fim = time.perf_counter()

#tempo = fim - inicio


#fim = time.perf_counter()

#tempo = fim - inicio

#fim isolation_forest


inicio = time.perf_counter()

df_lof, relatorio = remover_outliers_lof(
    df,
    n_neighbors=20,
    contaminacao=0.05
)

fim = time.perf_counter()

tempo = fim - inicio


#Fim aplicação Z-Score

# ============================================================
# EXIBIÇÃO DOS RESULTADOS
# ============================================================

#print("\nMétodo:", relatorio["metodo"])
#print("Fator:", relatorio["parametros"]["fator"])
#print("Limite:", relatorio["parametros"]["limite"])
#print("Registros originais:", relatorio["registros_originais"])
#print("Registros removidos:", relatorio["registros_removidos"])
#print("Registros finais:", relatorio["registros_finais"])
#print(f"Tempo de execução: {tempo:.4f} segundos")

#Exibição dos resultados para Winsorização
#print("Método:", relatorio["metodo"])
#print("Registros originais:", relatorio["registros_originais"])
#print("Registros removidos:", relatorio["registros_removidos"])
#print("Registros finais:", relatorio["registros_finais"])
#print("Valores alterados:", relatorio["valores_alterados"])
#print(f"Tempo de execução: {tempo:.4f} segundos")

#Exibição dos resultados para o isolation_forest
#print("\nMétodo:", relatorio["metodo"])

#print(
#    "Contaminação:",
#    relatorio["parametros"]["contaminacao"]
#)

#print(
#   "Registros originais:",
#    relatorio["registros_originais"]
#)

#print(
#    "Registros removidos:",
#    relatorio["registros_removidos"]
#)

#print(
#    "Registros finais:",
#    relatorio["registros_finais"]
#)

#print(f"Tempo de execução: {tempo:.4f} segundos")


#Exibir resultados LOF
print("\nMétodo:", relatorio["metodo"])

print(
    "Registros originais:",
    relatorio["registros_originais"]
)

print(
    "Registros removidos:",
    relatorio["registros_removidos"]
)

print(
    "Registros finais:",
    relatorio["registros_finais"]
)

print(f"Tempo de execução: {tempo:.4f} segundos")


#Fim exibição dos resultados

# ============================================================
# CRIAÇÃO DOS METADADOS
# ============================================================
metadados = criar_metadados(
    metodo=relatorio["metodo"],
    parametros=relatorio["parametros"],
    registros_originais=relatorio["registros_originais"],
    registros_removidos=relatorio["registros_removidos"],
    registros_finais=relatorio["registros_finais"],
    tempo_execucao=tempo
)

salvar_metadados(metadados)