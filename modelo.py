import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pickle

arquivo_csv = "dados_imdb_limpo.csv"
if not os.path.exists(arquivo_csv):
    arquivo_csv = "cleaned_imdb_data.csv"

if not os.path.exists(arquivo_csv):
    raise FileNotFoundError("CSV limpo não encontrado na pasta do projeto.")

tabela = pd.read_csv(arquivo_csv)

mediana_gross = tabela["Gross"].median()
tabela["Gross"] = tabela["Gross"].fillna(mediana_gross)

print("\n1. Definição do Problema:")
print("Prever a nota do IMDB é um problema de REGRESSÃO (valor contínuo).")

print("\n2. Variáveis e Transformações:")
print("- Numéricas: Runtime, No_of_Votes, Gross, Meta_score, Released_Year")
print("- Categóricas: Certificate, Genre, Director, Star1")


cod_certificado = LabelEncoder()
cod_genero = LabelEncoder()
cod_diretor = LabelEncoder()
cod_estrela1 = LabelEncoder()

tabela["Certificate_cod"] = cod_certificado.fit_transform(tabela["Certificate"])
tabela["Genre_cod"] = cod_genero.fit_transform(tabela["Genre"])
tabela["Director_cod"] = cod_diretor.fit_transform(tabela["Director"])
tabela["Star1_cod"] = cod_estrela1.fit_transform(tabela["Star1"])

colunas = [
    "Runtime",
    "No_of_Votes",
    "Gross",
    "Meta_score",
    "Released_Year",
    "Certificate_cod",
    "Genre_cod",
    "Director_cod",
    "Star1_cod",
]
X = tabela[colunas]
y = tabela["IMDB_Rating"]

print(f"Features usadas: {colunas}")
print("Transformação: Label Encoding nas colunas categóricas.")

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n3. Escolha do Modelo e Prós/Contras:")
print("Modelo: RandomForestRegressor")
print("Prós: boa precisão, robusto a outliers e relações não lineares; menos overfitting.")
print("Contras: mais pesado e menos interpretável que modelos simples.")

modelo = RandomForestRegressor(n_estimators=100, random_state=42)
modelo.fit(X_treino, y_treino)

previsoes = modelo.predict(X_teste)
mse = mean_squared_error(y_teste, previsoes)
r2 = r2_score(y_teste, previsoes)

print("\n4. Medida de Performance do Modelo:")
print("Métricas: MSE e R²")
print(f"MSE: {mse:.4f}")
print(f"R²: {r2:.4f}")


print("\n5. Previsão para o filme de exemplo:")

filme_exemplo = {
    "Series_Title": "The Shawshank Redemption",
    "Released_Year": "1994",
    "Certificate": "A",
    "Runtime": "142 min",
    "Genre": "Drama",
    "Overview": "Two imprisoned men bond over years...",
    "Meta_score": 80.0,
    "Director": "Frank Darabont",
    "Star1": "Tim Robbins",
    "Star2": "Morgan Freeman",
    "Star3": "Bob Gunton",
    "Star4": "William Sadler",
    "No_of_Votes": 2343110,
    "Gross": "28,341,469",
}

tabela_exemplo = pd.DataFrame([filme_exemplo])

tabela_exemplo["Runtime"] = tabela_exemplo["Runtime"].str.replace(" min", "").astype(int)
tabela_exemplo["Gross"] = tabela_exemplo["Gross"].str.replace(",", "").astype(float)
tabela_exemplo["Released_Year"] = pd.to_numeric(
    tabela_exemplo["Released_Year"], errors="coerce"
)

def codificar_seguro(encoder, valor):
    try:
        return encoder.transform([valor])[0]
    except ValueError:
        return -1 

tabela_exemplo["Certificate_cod"] = codificar_seguro(cod_certificado, tabela_exemplo["Certificate"].iloc[0])
tabela_exemplo["Genre_cod"] = codificar_seguro(cod_genero, tabela_exemplo["Genre"].iloc[0])
tabela_exemplo["Director_cod"] = codificar_seguro(cod_diretor, tabela_exemplo["Director"].iloc[0])
tabela_exemplo["Star1_cod"] = codificar_seguro(cod_estrela1, tabela_exemplo["Star1"].iloc[0])

X_exemplo = tabela_exemplo[colunas]
nota_prevista = modelo.predict(X_exemplo)[0]
print(f"A nota IMDB prevista para '{filme_exemplo['Series_Title']}' é: {nota_prevista:.2f}")

nome_modelo = "modelo_imdb_random_forest.pkl"
with open(nome_modelo, "wb") as arq:
    pickle.dump(modelo, arq)
print(f"Modelo salvo como {nome_modelo}")

with open("encoder_certificate.pkl", "wb") as arq:
    pickle.dump(cod_certificado, arq)

with open("encoder_genre.pkl", "wb") as arq:
    pickle.dump(cod_genero, arq)

with open("encoder_director.pkl", "wb") as arq:
    pickle.dump(cod_diretor, arq)

with open("encoder_star1.pkl", "wb") as arq:
    pickle.dump(cod_estrela1, arq)

print("Codificadores salvos.")
