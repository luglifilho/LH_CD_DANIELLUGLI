import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

arquivo_csv = "dados_imdb_limpo.csv"
if not os.path.exists(arquivo_csv):

    arquivo_csv = "cleaned_imdb_data.csv"

if not os.path.exists(arquivo_csv):
    raise FileNotFoundError("Arquivo CSV limpo não encontrado na pasta do projeto.")

dados = pd.read_csv(arquivo_csv)

mediana_gross = dados["Gross"].median()
dados["Gross"] = dados["Gross"].fillna(mediana_gross)

print("\nValores ausentes por coluna (depois de preencher Gross):")
print(dados.isnull().sum())

plt.figure(figsize=(10, 6))
sns.histplot(dados["IMDB_Rating"], kde=True)
plt.title("Distribuição das Notas IMDB")
plt.xlabel("Nota IMDB")
plt.ylabel("Frequência")
plt.tight_layout()
plt.savefig("dist_notas_imdb.png")

plt.figure(figsize=(10, 6))
sns.scatterplot(x="IMDB_Rating", y="Meta_score", data=dados)
plt.title("Relação entre Nota IMDB e Meta Score")
plt.xlabel("Nota IMDB")
plt.ylabel("Meta Score")
plt.tight_layout()
plt.savefig("relacao_imdb_metascore.png")

plt.figure(figsize=(12, 8))
generos_expandidos = dados["Genre"].apply(lambda x: str(x).split(", "))
generos_contagem = generos_expandidos.explode().value_counts().head(10)
generos_contagem.plot(kind="bar")
plt.title("Top 10 Gêneros de Filmes")
plt.xlabel("Gênero")
plt.ylabel("Número de Filmes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("top10_generos.png")

plt.figure(figsize=(12, 8))
diretores_contagem = dados["Director"].value_counts().head(10)
diretores_contagem.plot(kind="bar")
plt.title("Top 10 Diretores")
plt.xlabel("Diretor")
plt.ylabel("Número de Filmes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("top10_diretores.png")

plt.figure(figsize=(10, 6))
sns.scatterplot(x="Runtime", y="IMDB_Rating", data=dados)
plt.title("Relação entre Duração (min) e Nota IMDB")
plt.xlabel("Duração (minutos)")
plt.ylabel("Nota IMDB")
plt.tight_layout()
plt.savefig("relacao_runtime_imdb.png")

plt.figure(figsize=(10, 6))
sns.scatterplot(x="No_of_Votes", y="IMDB_Rating", data=dados)
plt.title("Relação entre Número de Votos e Nota IMDB")
plt.xlabel("Número de Votos")
plt.ylabel("Nota IMDB")
plt.tight_layout()
plt.savefig("relacao_votos_imdb.png")

plt.figure(figsize=(10, 6))
sns.scatterplot(x="Gross", y="IMDB_Rating", data=dados)
plt.title("Relação entre Faturamento (Gross) e Nota IMDB")
plt.xlabel("Faturamento")
plt.ylabel("Nota IMDB")
plt.tight_layout()
plt.savefig("relacao_gross_imdb.png")


dados_ordenados = dados.sort_values(
    by=["IMDB_Rating", "No_of_Votes", "Meta_score"],
    ascending=[False, False, False]
)
filme_recomendado = dados_ordenados.iloc[0]

print("\nFilme recomendado para uma pessoa desconhecida:")
print(filme_recomendado[["Series_Title", "IMDB_Rating", "No_of_Votes", "Meta_score"]])


print("\nCorrelação das variáveis numéricas com o Faturamento (Gross):")
correlacoes = dados.corr(numeric_only=True)["Gross"].sort_values(ascending=False)
print(correlacoes)

genero_faturamento = (
    dados.assign(Genre=dados["Genre"].str.split(", "))
         .explode("Genre")
         .groupby("Genre")["Gross"]
         .median()
         .sort_values(ascending=False)
         .head(10)
)
print("\nTop 10 Gêneros por Faturamento (mediana):")
print(genero_faturamento)


diretor_faturamento = (
    dados.groupby("Director")["Gross"]
         .median()
         .sort_values(ascending=False)
         .head(10)
)
print("\nTop 10 Diretores por Faturamento (mediana):")
print(diretor_faturamento)


estrela_faturamento = (
    dados.groupby("Star1")["Gross"]
         .median()
         .sort_values(ascending=False)
         .head(10)
)
print("\nTop 10 Estrelas (Star1) por Faturamento (mediana):")
print(estrela_faturamento)


print("\nSobre a coluna Overview e inferência de gênero:")
print("A coluna Overview tem resumos dos filmes. Para inferir gênero a partir desse texto,")
print("seria preciso usar técnicas de PLN: limpeza do texto, TF-IDF/embeddings e um")
print("classificador treinado (Naive Bayes, SVM, redes neurais etc.). Não dá para inferir")
print("diretamente sem um modelo de aprendizado de máquina treinado para isso.")
