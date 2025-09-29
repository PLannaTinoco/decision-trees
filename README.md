# Biblioteca de Árvores de Decisão

> **Implementaç## Início Rápido

1. **Instalação**:
```bash
pip install -r requirements.txt
```

2. **Executar comparação completa**:
```bash
cd examples/
python run_all_titanic.py
```

3. **Ver resultados**:
```bash
# Métricas
cat ../outputs/metrics/comparison_report.txt

# Visualizações
ls ../outputs/visualizations/
```

## Algoritmos Implementadosoritmos ID3, C4.5 e CART do zero, aplicados ao dataset Titanic.**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Status](https://img.shields.io/badge/Status-Complete-green.svg)]()
[![License](https://img.shields.io/badge/License-Educational-orange.svg)]()

## Objetivo

Este projeto implementa os três principais algoritmos de árvores de decisão **do zero**, com código educacional bem documentado:

- **ID3** (Iterative Dichotomiser 3) - Algoritmo clássico com ganho de informação
- **C4.5** - Extensão do ID3 com gain ratio e suporte a atributos contínuos  
- **CART** - Classification and Regression Trees com índice de Gini

## Resultados dos Experimentos

| Algoritmo | Acurácia Teste | F1-Score | Tempo Treino | Características |
|-----------|----------------|----------|--------------|-----------------|
| **ID3**   | **81.6%**     | **0.813** | **10.9s**   | Apenas categóricas |
| C4.5      | 77.1%         | 0.752    | 139.2s       | Features mistas + poda |
| CART      | 79.3%         | 0.791    | 46.9s        | Splits binários |

> **Resultado surpreendente**: ID3 superou algoritmos mais modernos no dataset Titanic!

## Estrutura do Projeto

```
decision-trees/
├── src/decision_tree/             # Biblioteca principal
│   ├── id3.py                     # Algoritmo ID3
│   ├── c45.py                     # Algoritmo C4.5
│   ├── cart.py                    # Algoritmo CART
│   └── utils/                     # Módulos de utilidades
│       ├── preprocessing.py       # Limpeza do Titanic
│       ├── impurity.py           # Métricas (entropy, gini)
│       ├── split_search.py       # Busca de splits ótimos
│       └── visualization.py      # Visualização das árvores
├── examples/                      # Scripts de demonstração
│   ├── run_all_titanic.py        # Comparação completa
│   └── test_library.py           # Teste rápido
├── outputs/                       # Artefatos gerados
│   ├── trees/                    # Árvores em texto
│   ├── visualizations/           # Gráficos PNG
│   └── metrics/                  # Métricas detalhadas
├── data/                          # Dataset Titanic
└── docs/                          # Documentação
    └── FINAL_REPORT.md           # Relatório completo
```

## Início Rápido

### 1. Instalar dependências
```bash
cd decision-trees/
pip install -r requirements.txt
```

### 2. Executar comparação completa dos 3 algoritmos
```bash
cd examples/
python run_all_titanic.py
```

### 3. Teste rápido (30 segundos)
```bash
cd examples/
python test_library.py
```

## Como Usar a API

### Interface Padronizada (estilo scikit-learn)
```python
from decision_tree.id3 import ID3
from decision_tree.c45 import C45
from decision_tree.cart import CART

# Criar e treinar modelo
model = ID3(max_depth=10, min_samples_split=5)
model.fit(X_train, y_train)

# Fazer predições
predictions = model.predict(X_test)

# Visualizar árvore
model.print_tree()                    # Console
model.export_text("tree.txt")         # Arquivo texto
model.save_plot("tree.png")           # Imagem PNG

# Analisar importância
importance = model.get_feature_importance()
```

### Preprocessamento Automático
```python
from decision_tree.utils.preprocessing import load_titanic, clean_titanic

# Carregar e limpar Titanic
df = load_titanic("data/train.csv")
df_clean = clean_titanic(df)          # Trata valores ausentes automaticamente
```

## Visualizações Geradas

O projeto gera automaticamente:
- **Árvores em texto** estruturado para análise
- **Gráficos PNG** das árvores com NetworkX
- **Gráficos comparativos** entre algoritmos
- **Relatórios detalhados** com métricas

## Valor Educacional

### Por que este projeto é único:

- **Implementação do zero** - Nenhuma biblioteca externa para árvores  
- **Código procedural** - Comentários explicando cada decisão  
- **Comparação prática** - Veja as diferenças na prática  
- **Dataset real** - Resultados em problema conhecido  
- **Visualizações** - Entenda como as árvores funcionam  

### Conceitos Implementados:
- **Métricas de impureza**: Entropy, Gini, Gain Ratio
- **Busca de splits**: Categóricos e contínuos
- **Poda**: Reduced error pruning e cost-complexity
- **Avaliação**: Accuracy, Precision, Recall, F1-Score

## Características Técnicas

- **~2000+ linhas** de código implementadas do zero
- **Modular e extensível** - Fácil de adicionar novos algoritmos
- **Bem testado** - Scripts de teste e validação
- **Performance otimizada** - Algoritmos eficientes
- **Tratamento de edge cases** - Valores ausentes, features únicas, etc.

## Funcionalidades Avançadas

- **Critérios de parada inteligentes**
- **Poda automática** para evitar overfitting  
- **Splits binários otimizados** (CART)
- **Suporte a features mistas** (C4.5)
- **Análise de importância** das features
- **Múltiplos formatos** de visualização

## Insights dos Experimentos

### Descobertas Interessantes:
1. **ID3 superou C4.5 e CART** no Titanic
2. **Discretização** pode ser melhor que valores contínuos
3. **Simplicidade** às vezes vence complexidade
4. **Sex** é a feature mais importante

### Features Mais Importantes por Algoritmo:
- **ID3**: Sex (22%) → Age_disc (20%) → Fare_disc (19%)
- **C4.5**: Age (38%) → Fare (37%) → Sex (18%)
- **CART**: Sex (44%) → Age (19%) → Fare (16%)

## Dependências

```python
pandas >= 1.3.0        # Manipulação de dados
numpy >= 1.21.0         # Computação numérica  
matplotlib >= 3.5.0     # Visualizações
scikit-learn >= 1.0.0   # Métricas apenas
graphviz >= 0.20.0      # Gráficos de árvores
networkx >= 2.6.0       # Visualização alternativa
```

## Artefatos Gerados

Após executar `run_all_titanic.py`:
```
outputs/
├── trees/           # Árvores em formato texto legível
├── visualizations/  # Imagens PNG das árvores e comparações  
└── metrics/         # Métricas detalhadas e relatório comparativo
```

## Para Quem é Este Projeto

- **Estudantes** aprendendo árvores de decisão
- **Professores** que querem código didático
- **Pesquisadores** interessados em implementações do zero
- **Profissionais** que querem entender os algoritmos internamente

## Próximos Passos

Este projeto pode ser estendido para:
- **Novos datasets** (modificar preprocessing)
- **Algoritmos adicionais** (Random Forest, Gradient Boosting)
- **Regressão** além de classificação
- **Otimizações** de performance

## Suporte

Encontrou um bug? Quer sugerir melhorias?
- Abra uma issue no repositório
- Leia a documentação em `docs/FINAL_REPORT.md`
- Execute `test_library.py` para verificar instalação

---

<div align="center">

**Desenvolvido para fins educacionais**

*"A melhor forma de entender algoritmos é implementá-los do zero"*

[![Made with Python](https://img.shields.io/badge/Made%20with-Python-blue.svg)](https://python.org)
[![Educational](https://img.shields.io/badge/Purpose-Educational-green.svg)]()

</div>