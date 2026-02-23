# LAB P1-01: Self-Attention (Scaled Dot-Product)

Implementação do mecanismo **Scaled Dot-Product Attention** do paper *"Attention Is All You Need"* (Vaswani et al., 2017), feita só com NumPy — sem PyTorch nem TensorFlow.

## A fórmula

```
Attention(Q, K, V) = softmax((Q . K^T) / √d_k) . V
```

**Q** (query), **K** (key) e **V** (value) são as três matrizes de entrada. O softmax é aplicado em cada *linha* da matriz que resulta de `(Q . K^T) / √d_k`, assim as linhas viram distribuições de probabilidade (somam 1). O **d_k** é a dimensão dos vetores de query/key (a última dimensão de Q e de K). Dividir por √d_k evita que, quando d_k é grande, os valores antes do softmax fiquem enormes e o gradiente suma.

## Explicação do código

### `attention.py`

**`softmax(x)`** — Recebe uma matriz e aplica softmax em cada linha. Primeiro subtrai o máximo da linha (evita overflow de `exp` com números grandes). Depois aplica `exp`, soma os valores da linha e divide cada elemento pela soma. No fim cada linha soma 1 e os valores são não negativos.

**`scaled_dot_product_attention(q, k, v, retornar_pesos=False)`** — Faz o passo a passo da fórmula:

1. Pega a dimensão `d` como a última dimensão de Q (`q.shape[-1]`).
2. Calcula as pontuações brutas: `Q . K.T`. Cada entrada (i, j) é o produto interno da query i com a key j.
3. Divide essas pontuações por `√dimensao`.
4. Aplica softmax em cada *linha* da matriz escalada, vira a matriz de pesos de atenção (cada linha soma 1).
5. Multiplica essa matriz de pesos por V: `pesos . V`. Cada linha do resultado é uma combinação convexa das linhas de V, com pesos dados pela atenção. O shape do resultado é (número de queries, dimensão dos valores).

Se `retornar_pesos=True`, devolve também a matriz de pesos (útil para debugar ou visualizar).

**`mostrar_matriz_atencao(pesos_atencao)`** — Só formata e imprime a matriz de pesos: linhas rotuladas Q0, Q1, … e colunas K0, K1, … para ficar fácil ver quanto cada query “pesa” em cada key.

### `test_attention.py`

- **Teste1** — Checa o softmax: entrada 2×3, saída 2×3 com cada linha somando 1.
- **Teste2** — Checa o shape: 3 queries, 4 keys, d_k=8, d_v=6 → saída (3, 6).
- **Teste3** — Exemplo numérico pequeno (2×2) com Q, K, V fixos; verifica shape e que as linhas do resultado somam 1.
- **Teste4** — Usa d_k=64 e sequência de tamanho 4 para garantir que o fator de escala evita explosão (valores finitos e limitados).
- No final chama `mostrar_matriz_final()` e imprime a matriz de pesos para um exemplo 3×3.


## Como rodar

```
python -m venv venv
pip install -r requirements.txt
python test_attention.py
```

Os quatro testes rodam e no final aparece a **matriz de pesos de atenção**: cada linha é uma query e cada coluna uma key; o valor é quanto aquela query “olha” para aquela key.

## Uso no código

Só o resultado:

```python
import numpy as np
from attention import scaled_dot_product_attention

Q = np.random.randn(4, 8)   # 4 consultas, dim 8
K = np.random.randn(4, 8)   # 4 chaves, dim 8
V = np.random.randn(4, 6)   # 4 valores, dim 6

resultado = scaled_dot_product_attention(Q, K, V)  # shape (4, 6)
```

Resultado + matriz de pesos (para inspecionar):

```python
from attention import scaled_dot_product_attention, mostrar_matriz_atencao

resultado, pesos = scaled_dot_product_attention(Q, K, V, retornar_pesos=True)
mostrar_matriz_atencao(pesos)
```

## Arquivos

| Arquivo            | O que tem |
|--------------------|-----------|
| `attention.py`     | `softmax`, `scaled_dot_product_attention`, `mostrar_matriz_atencao` |
| `test_attention.py`| Testes + impressão da matriz de pesos no final |
| `requirements.txt`| NumPy |

*(README e ideia da matriz de pesos foram organizados com ajuda de LLM.)*

## Referências

- Vaswani et al., *"Attention Is All You Need"*, NeurIPS 2017.
- [Softmax em Python](https://www.datacamp.com/pt/tutorial/softmax-activation-function-in-python)
- [Self-Attention simplificado](https://patotricks15.medium.com/building-a-simplified-self-attention-mechanism-in-python-748ee8909b41)
