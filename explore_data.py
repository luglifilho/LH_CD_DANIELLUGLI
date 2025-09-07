import os
import pandas as pd


arquivo_csv = "desafio_indicium_imdb.csv"

if not os.path.exists(arquivo_csv):
    raise FileNotFoundError("Não foi encontrado o arquivo CSV esperado na pasta.")

tabela = pd.read_csv(arquivo_csv)
print("Informações da Tabela:")
print(tabela.info())

print("\nPrimeiras 5 linhas:")
print(tabela.head())

print("\nEstatísticas descritivas (todas as colunas):")
print(tabela.describe(include="all"))

print("\nValores ausentes em cada coluna:")
print(tabela.isnull().sum())
