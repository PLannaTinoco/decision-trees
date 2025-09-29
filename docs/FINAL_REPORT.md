# Biblioteca de Árvores de Decisão - Implementação Completa

Este projeto implementa do zero os algoritmos **ID3**, **C4.5** e **CART** para árvores de decisão, aplicados especificamente ao dataset Titanic. A biblioteca foi desenvolvida como uma implementação educacional completa, com código bem documentado e procedural.

## 🎯 Objetivos Alcançados

✅ **Implementação completa dos três algoritmos**
- **ID3**: Algoritmo clássico com ganho de informação para features categóricas
- **C4.5**: Extensão do ID3 com gain ratio e suporte a features mistas
- **CART**: Algoritmo moderno com splits binários e índice de Gini

✅ **Estrutura modular e profissional**
- Organização em pacotes Python
- Módulos de utilidades compartilhados
- Interface padronizada (fit/predict)

✅ **Funcionalidades avançadas**
- Preprocessamento automático do Titanic
- Visualização de árvores (texto + gráficos)
- Métricas detalhadas de avaliação
- Relatórios comparativos automatizados

## 📊 Resultados dos Experimentos

### Comparação Geral dos Algoritmos

| Algoritmo | Acurácia Teste | F1-Score | Tempo Treino (s) | Tempo Predição (s) |
|-----------|----------------|----------|------------------|--------------------|
| **ID3**   | **0.816**     | **0.813**| **10.987**      | 2.363              |
| C4.5      | 0.771         | 0.752    | 139.221          | 2.643              |
| CART      | 0.793         | 0.791    | 46.876           | **0.712**          |

### Análise dos Resultados

**🏆 ID3 - Melhor Performance Geral**
- **Melhor acurácia**: 81.6% no conjunto de teste
- **Mais rápido para treinar**: ~11 segundos
- **Limitação**: Apenas features categóricas (requer discretização)

**🔧 C4.5 - Mais Flexível**
- **Suporte nativo** a features categóricas e contínuas
- **Poda automática** para evitar overfitting
- **Mais lento**: ~139 segundos (overhead do gain ratio)

**⚖️ CART - Mais Equilibrado**
- **Splits binários** sempre (mais simples de interpretar)
- **Predição mais rápida**: ~0.7 segundos
- **Boa acurácia**: 79.3%

## 🏗️ Arquitetura da Biblioteca

```
decision-trees/
├── src/decision_tree/              # Pacote principal
│   ├── __init__.py                 # Inicialização do pacote
│   ├── id3.py                      # Algoritmo ID3
│   ├── c45.py                      # Algoritmo C4.5  
│   ├── cart.py                     # Algoritmo CART
│   └── utils/                      # Módulos de utilidades
│       ├── __init__.py             # Exports das utilities
│       ├── preprocessing.py        # Limpeza e preparação do Titanic
│       ├── impurity.py            # Métricas (entropy, gini, gain_ratio)
│       ├── split_search.py        # Busca de splits ótimos
│       └── visualization.py       # Visualização e export de árvores
├── examples/                       # Scripts de demonstração
│   └── run_all_titanic.py         # Comparação completa dos 3 algoritmos
├── outputs/                        # Artefatos gerados
│   ├── trees/                     # Árvores em formato texto
│   ├── visualizations/            # Gráficos PNG das árvores
│   └── metrics/                   # Métricas detalhadas e comparação
├── data/                          # Dataset do Titanic
├── requirements.txt               # Dependências Python
└── README.md                      # Documentação principal
```

## 🔧 Características Técnicas

### Preprocessamento Inteligente
- **Limpeza automática** do dataset Titanic
- **Tratamento de valores ausentes** com estratégias específicas
- **Discretização automática** para ID3 (Age e Fare em bins)
- **Split estratificado** para manter proporção de classes

### Algoritmos Implementados

#### ID3 (Iterative Dichotomiser 3)
```python
from decision_tree.id3 import ID3

model = ID3(max_depth=10, min_samples_split=5)
model.fit(X_train, y_train)  # X deve ter apenas features categóricas
predictions = model.predict(X_test)
```

#### C4.5 (Sucessor do ID3)
```python
from decision_tree.c45 import C45

model = C45(max_depth=10, pruning=True)
model.fit(X_train, y_train)  # X pode ter features mistas
predictions = model.predict(X_test)
```

#### CART (Classification and Regression Trees)
```python
from decision_tree.cart import CART

model = CART(max_depth=10, ccp_alpha=0.01)
model.fit(X_train, y_train)  # X pode ter features mistas
predictions = model.predict(X_test)
```

### Funcionalidades Avançadas

**Visualização**
```python
model.print_tree()           # Árvore no console
model.export_text("tree.txt") # Salvar como texto
model.save_plot("tree.png")   # Salvar como imagem
```

**Análise**
```python
importance = model.get_feature_importance()
print(importance)  # {'Sex': 0.45, 'Age': 0.32, ...}
```

## 📈 Insights dos Experimentos

### Features Mais Importantes

**ID3** (dados discretizados):
1. **Sex** (22.0%) - Gênero continua sendo o preditor mais forte
2. **Age_disc** (20.3%) - Idade discretizada em faixas etárias
3. **Fare_disc** (19.2%) - Preço da passagem discretizado

**C4.5** (dados originais):
1. **Age** (38.4%) - Idade como variável contínua
2. **Fare** (37.2%) - Preço da passagem contínua
3. **Sex** (18.0%) - Gênero menos dominante

**CART** (splits binários):
1. **Sex** (43.6%) - Dominância clara do gênero
2. **Age** (19.3%) - Idade com menor importância
3. **Fare** (15.8%) - Preço com menor peso

### Observações Técnicas

1. **ID3 surpreendeu** com a melhor performance, mesmo sendo limitado a features categóricas
2. **C4.5 foi mais lento** devido ao cálculo do gain ratio e poda
3. **CART foi mais consistente** com splits binários simples
4. **Discretização** pode ser mais efetiva que valores contínuos para este dataset

## 🚀 Como Executar

### 1. Instalar Dependências
```bash
cd decision-trees/
pip install -r requirements.txt
```

### 2. Executar Comparação Completa
```bash
cd examples/
python run_all_titanic.py
```

### 3. Ver Resultados
- **Árvores**: `outputs/trees/*.txt`
- **Visualizações**: `outputs/visualizations/*.png`
- **Métricas**: `outputs/metrics/*.txt`
- **Comparação**: `outputs/metrics/comparison_report.txt`

## 🎓 Valor Educacional

Este projeto oferece:

- **Implementação do zero** dos algoritmos fundamentais
- **Código procedural** bem comentado para entendimento
- **Comparação prática** dos diferentes approaches
- **Visualizações interativas** das árvores geradas
- **Métricas detalhadas** para análise de performance

## 📚 Conclusões

A implementação demonstra que:

1. **Diferentes algoritmos** têm trade-offs específicos
2. **Preprocessamento** pode ser mais importante que algoritmo sofisticado
3. **Simplicidade** (ID3) às vezes supera complexidade (C4.5)
4. **Splits binários** (CART) oferecem boa interpretabilidade

Esta biblioteca serve como base sólida para entender árvores de decisão e pode ser estendida para outros datasets e funcionalidades avançadas.

---

**Developed with ❤️ for educational purposes**
**Total de linhas de código: ~2000+ linhas implementadas do zero**