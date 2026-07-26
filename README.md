# Análise de Crédito com Machine Learning

Projeto de classificação para estimar o risco de inadimplência de clientes,
utilizando dados públicos de empréstimos do LendingClub.com.

## Sobre este projeto

Este projeto foi desenvolvido como exercício prático do curso **Asimov Academy**,
utilizando o dataset público do LendingClub (plataforma de empréstimo
peer-to-peer que conecta pessoas que precisam de dinheiro com investidores).

O objetivo é prever se um cliente vai pagar o empréstimo integralmente ou não
(`not.fully.paid`), comparando o desempenho de dois modelos de classificação:
uma Árvore de Decisão e uma Floresta Aleatória (Random Forest).

## Tecnologias utilizadas

- Python
- Pandas (manipulação de dados)
- Matplotlib e Seaborn (visualização)
- Scikit-learn (modelagem: `DecisionTreeClassifier`, `RandomForestClassifier`)

## Modelos comparados

O projeto treina e compara dois modelos de classificação:
1. **Árvore de Decisão** (`DecisionTreeClassifier`) — modelo base, mais simples
2. **Random Forest** (`RandomForestClassifier`, 300 árvores) — combina várias
   árvores treinadas com subconjuntos diferentes dos dados, geralmente
   reduzindo o overfitting da árvore única

## O que foi feito

### 1. Análise Exploratória de Dados (EDA)
- Comparação da distribuição do score FICO entre clientes dentro e fora da
  política de crédito (`credit.policy`)
- Comparação da distribuição do FICO entre clientes que pagaram e não pagaram
  o empréstimo integralmente
- Contagem de empréstimos por finalidade (`purpose`), segmentado por
  inadimplência
- Relação entre score FICO e taxa de juros cobrada

**Minhas observações sobre os gráficos:**

Observou-se que empréstimos destinados à categoria `small_business`
apresentaram a maior taxa de inadimplência (aproximadamente 28%),
significativamente superior a categorias como `credit_card` e
`major_purchase`, próximas de 11%. Esse comportamento é coerente com o
maior risco associado ao financiamento de novos negócios.

Observou-se também uma relação inversa entre o score FICO e a taxa de
juros: clientes com menor score tendem a receber empréstimos com taxas
mais elevadas, refletindo a precificação do risco de crédito.

### 2. Preparação dos dados
- Transformação da variável categórica `purpose` em variáveis dummy
  (one-hot encoding), para que o modelo consiga interpretá-la numericamente
- Divisão dos dados em treino (70%) e teste (30%)

### 3. Modelagem e comparação
- Treinamento de uma **Árvore de Decisão** (`DecisionTreeClassifier`) como
  modelo base
- Treinamento de uma **Floresta Aleatória** com 300 árvores
  (`RandomForestClassifier`)
- Avaliação e comparação dos dois modelos com `classification_report` e
  `confusion_matrix`, olhando métricas como precision e recall para cada
  classe

**Comparação dos modelos:**

Embora a Random Forest tenha apresentado maior acurácia global (85%), seu
desempenho na identificação dos clientes inadimplentes foi inferior, devido
ao desbalanceamento das classes. Já a Árvore de Decisão apresentou menor
acurácia (72%), porém maior capacidade de identificar casos de
inadimplência (maior recall da classe positiva), característica relevante
em cenários de análise de risco de crédito.

| Modelo | Acurácia | Destaque |
|---|---|---|
| Árvore de Decisão | 72% | Maior recall para inadimplentes |
| Random Forest | 85% | Maior acurácia geral |

## Resultado

Desenvolvi um pipeline completo de Machine Learning para classificação de
risco de crédito, envolvendo análise exploratória, preparação dos dados,
engenharia de variáveis, treinamento de modelos supervisionados e avaliação
comparativa baseada em métricas de classificação. O projeto demonstrou a
importância de analisar, além da acurácia, métricas como precision e recall
em problemas com classes desbalanceadas.

## Estrutura do projeto

```
analise-credito-ml/
├── data/
│   └── loan_data.csv
├── images/
│   ├── fico_por_inadimplencia.png
│   ├── finalidade_por_inadimplencia.png
│   └── fico_x_taxa_juros.png
├── projeto-arvores-de-decisao-e-florestas-aleatorias-solucoes.ipynb
├── README.md
└── requirements.txt
```

## Gráficos

**Distribuição do FICO por inadimplência**

![Distribuição do FICO por inadimplência](Random%20Forests%20para%20Dados%20de%20Financiamento%20Pessoal/images/fico_por_inadimplencia.png)

**Inadimplência por finalidade do empréstimo**

![Inadimplência por finalidade](Random%20Forests%20para%20Dados%20de%20Financiamento%20Pessoal/images/finalidade_por_inadimplencia.png)

**FICO x Taxa de juros**

![FICO x taxa de juros](Random%20Forests%20para%20Dados%20de%20Financiamento%20Pessoal/images/fico_x_taxa_juros.png)

## Principais aprendizados

- Realização de análise exploratória de dados (EDA)
- Tratamento de variáveis categóricas com One-Hot Encoding
- Treinamento e avaliação de modelos supervisionados
- Interpretação de métricas como Accuracy, Precision, Recall e F1-score
- Impacto do desbalanceamento de classes na avaliação de modelos de
  classificação

## Como rodar

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook projeto-arvores-de-decisao-e-florestas-aleatorias-solucoes.ipynb
```

## Créditos

Exercício baseado no curso **Asimov Academy**, utilizando dados públicos
disponibilizados pelo LendingClub.com.
