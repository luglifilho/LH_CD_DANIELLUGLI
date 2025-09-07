# LH_CD_DANIELLUGLI

Este repositório contém a solução para o desafio de cientista de dados d, que consiste em analisar um banco de dados cinematográfico para orientar qual tipo de filme deve ser o próximo a ser desenvolvido pelo estúdio PProductions.

## Estrutura do Repositório

- `desafio_indicium_imdb.csv`: Dataset original com informações sobre filmes.
- `dados_indicium_imdb.csv`: Dataset após limpeza.
- `explore_data.py`: Script utilizado para exploração inicial dos dados.
- `clean_data.py`: Script utilizado para limpeza dos dados.
- `eda.py`: Script utilizado para análise e geração das respostas às perguntas do desafio.
- `model.py`: Script utilizado para desenvolvimento do modelo de previsão de nota.
- `relatorio_final.pdf`: relatório final contendo todas as análises e respostas solicitadas no desafio e imagens geradas com base nas análises.
- `modelo_imdb_random_forest.pkl`: Modelo treinado para previsão de nota IMDB.
- `encoder_certificate.pkl`, `encoder_genre.pkl`, `encoder_director.pkl`, `encoder_star1.pkl`: Encoders para variáveis categóricas.
- `*.png`: Visualizações geradas durante a análise exploratória.

## Requisitos

Para executar os scripts deste projeto, você precisará das seguintes bibliotecas Python:

```
pandas==2.3.0
numpy==2.3.0
matplotlib==3.9.2
seaborn==0.13.2
scikit-learn==1.7.1
```

## Instalação

1. Clone este repositório:
```bash
git clone https://github.com/seu-usuario/desafio-cientista-de-dados.git
cd desafio-cientista-de-dados
```

2. Instale as dependências:
```bash
pip install -r requisitos.txt
```
##Observação: Os requisitos estão configurados para funcionar com o python v. 3.X.X, caso utilize uma versão anterior a essa, será necessário adequar as versões dos requisitos.

## Execução

Para reproduzir a análise completa, execute os scripts na seguinte ordem:

1. Limpeza dos dados:
```bash
python clean_data.py
```

2. EDA e respostas às perguntas:
```bash
python eda.py
```

3. Desenvolvimento e avaliação do modelo:
```bash
python modelo.py
```

## Resultados

### Análise Exploratória de Dados (EDA)

A análise exploratória revelou insights importantes sobre os filmes, incluindo distribuição de notas, relações entre variáveis e padrões de gênero e diretores.

### Respostas às Perguntas

1. **Qual filme você recomendaria para uma pessoa que você não conhece?**
   
- The Godfather (O Poderoso Chefão), por ter a maior nota IMDB (9.2), alto número de votos (1.620.367) e Meta score máximo (100.0).

2. **Quais são os principais fatores que estão relacionados com alta expectativa de faturamento de um filme?**

   - Número de votos (correlação de 0.60)
   - Ano de lançamento (correlação de 0.23)
   - Duração (correlação de 0.14)
   - Gêneros como Aventura, Ficção Científica e Ação
   - Diretores como Anthony Russo, Gareth Edwards e Josh Cooley

3. **Quais insights podem ser tirados com a coluna Overview? É possível inferir o gênero do filme a partir dessa coluna?**
   
- É possível inferir o gênero a partir da coluna Overview utilizando técnicas de Processamento de Linguagem Natural (NLP), como TF-IDF, Word Embeddings e modelos de classificação de texto.

### Modelo de Previsão

- **Tipo de problema**: Regressão
- **Modelo utilizado**: RandomForestRegressor
- **Métricas de performance**: MSE = 0.0389, R² = 0.4082
- **Previsão para "The Shawshank Redemption"**: 8.76

##Autor

- Daniel Lugli Filho