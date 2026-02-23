# LAB P1-01: Self-Attention (Scaled Dot-Product)

Implementação do mecanismo **Scaled Dot-Product Attention** de *"Attention Is All You Need"* (Vaswani et al., 2017), usando apenas NumPy para as operações entre matrizes.

## Fórmula

```
Attention(Q, K, V) = softmax((Q . K^T) / √dimensao(q)) . V
```

- **Q** (query), **K** (key) e **V** (value): matrizes de entrada.
- O softmax é aplicado em da matriz `(Q . K^T) / √dimensao`.
- **dimensao** é a dimensão das chaves (número de colunas de Q e K).

## Requisitos

- NumPy

## Como rodar

Crie um ambiente virtual, instale as deps e rode os testes (que também exibem a matriz de pesos de atenção ao final):

```
python -m venv venv
pip install -r requirements.txt
python test_attention.py
```

Saída esperada: os quatro testes passam e, em seguida, é mostrada a **matriz de pesos de atenção** (linhas = consultas, colunas = chaves).

## Uso no código

### Resultado da attention

```python
import numpy as np
from attention import scaled_dot_product_attention

Q = np.random.randn(4, 8)
K = np.random.randn(4, 8)
V = np.random.randn(4, 6)

resultado = scaled_dot_product_attention(Q, K, V)
```

### Resultado e matriz de pesos (para visualizar)

```python
from attention import scaled_dot_product_attention, mostrar_matriz_atencao

resultado, pesos = scaled_dot_product_attention(Q, K, V, retornar_pesos=True)
mostrar_matriz_atencao(pesos)
```


## Estrutura do repositório

| Arquivo           | Descrição                                      |
|-------------------|------------------------------------------------|
| `attention.py`     | Softmax, `scaled_dot_product_attention`, `mostrar_matriz_atencao` |
| `test_attention.py`| Testes e exibição da matriz de pesos           |
| `requirements.txt`| NumPy                                                               |

## Ajuda de LLM

- README.md (Organização de ideias e melhorias no markdown)
- Matriz de pesos

## Referências

- Vaswani et al., *"Attention Is All You Need"*, NeurIPS 2017.
- [Softmax em Python](https://www.datacamp.com/pt/tutorial/softmax-activation-function-in-python)
- [Self-Attention simplificado](https://patotricks15.medium.com/building-a-simplified-self-attention-mechanism-in-python-748ee8909b41)
