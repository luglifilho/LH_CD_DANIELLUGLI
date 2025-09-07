import os
from glob import glob
import pandas as pd

print("Pasta atual:", os.getcwd())
print("Arquivos aqui:", os.listdir())

arquivos_csv = glob("**/*indicium*imdb*.csv", recursive=True)

if not arquivos_csv:
    arquivos_csv = glob("**/*.csv", recursive=True)

if not arquivos_csv:
    raise FileNotFoundError("Nenhum arquivo .csv encontrado nesta pasta ou subpastas.")

caminho_csv = arquivos_csv[0]
print("Usando o arquivo:", caminho_csv)

dados = pd.read_csv(caminho_csv)

if "Unnamed: 0" in dados.columns:
    dados = dados.drop("Unnamed: 0", axis=1)

dados["Certificate"] = dados["Certificate"].fillna("Desconhecido")
mediana_meta = dados["Meta_score"].median()
dados["Meta_score"] = dados["Meta_score"].fillna(mediana_meta)

dados["Runtime"] = dados["Runtime"].str.replace(" min", "")
dados["Runtime"] = dados["Runtime"].astype(int)

dados["Gross"] = dados["Gross"].str.replace(",", "")
dados["Gross"] = dados["Gross"].astype(float)

dados["Released_Year"] = pd.to_numeric(dados["Released_Year"], errors="coerce")
mediana_ano = dados["Released_Year"].median()
dados["Released_Year"] = dados["Released_Year"].fillna(mediana_ano)

print("Informações da tabela depois da limpeza:")
print(dados.info())

print("Valores ausentes por coluna:")
print(dados.isnull().sum())

print("Primeiras 5 linhas:")
print(dados.head())

saida = "dados_imdb_limpo.csv"
dados.to_csv(saida, index=False)
print("Arquivo salvo em:", os.path.abspath(saida))
