import numpy as np
from attention import scaled_dot_product_attention, softmax, mostrar_matriz_atencao

# Se espera que a saída seja 2x1 e que as linhas somem 1
def testar_softmax_por_linha():
    entrada = np.array([[1.0, 2.0, 3.0], [0.5, 1.0, 1.5]])
    saida = softmax(entrada)
    somas_linhas = np.sum(saida, axis=1)
    np.testing.assert_array_almost_equal(somas_linhas, np.ones(2))
    print("Resultado Teste1: \n", saida, "\n")

# Se espera que a saída seja 3x6
def testar_formato_atencao():
    num_consultas, num_chaves, dim_chaves, dim_valores = 3, 4, 8, 6
    np.random.seed(42)
    Q = np.random.randn(num_consultas, dim_chaves).astype(np.float64)
    K = np.random.randn(num_chaves, dim_chaves).astype(np.float64)
    V = np.random.randn(num_chaves, dim_valores).astype(np.float64)

    saida = scaled_dot_product_attention(Q, K, V)
    assert saida.shape == (num_consultas, dim_valores)
    print("Resultado Teste2: \n", saida.shape, "\n")

# Se espara que a saída seja 2x2 e que as linhas somem 1
def testar_exemplo_numerico():
    Q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    K = np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float64)
    V = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

    saida = scaled_dot_product_attention(Q, K, V)

    assert saida.shape == (2, 2)
    np.testing.assert_array_almost_equal(np.sum(saida, axis=1), np.ones(2), decimal=5)
    print("Resultado Teste3: \n", saida, "\n")

# Se espera que a saída seja 4x4 e que as linhas somem 1
def testar_fator_escala():
    dim_chaves = 64
    tam_sequencia = 4
    np.random.seed(123)
    Q = np.random.randn(tam_sequencia, dim_chaves).astype(np.float64) * 0.1
    K = np.random.randn(tam_sequencia, dim_chaves).astype(np.float64) * 0.1
    V = np.eye(tam_sequencia).astype(np.float64)

    saida = scaled_dot_product_attention(Q, K, V)
    assert np.all(np.isfinite(saida))
    assert np.max(np.abs(saida)) < 1e3
    print("Resultado Teste4: \n", saida, "\n")

# Matriz com os pesos
def mostrar_matriz_final():
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float64)
    K = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float64)
    V = np.random.randn(3, 4).astype(np.float64)
    resultado, pesos = scaled_dot_product_attention(Q, K, V, retornar_pesos=True)
    mostrar_matriz_atencao(pesos)
    print("Resultado Teste5: \n", resultado.shape, "\n")


if __name__ == "__main__":
    testar_softmax_por_linha()
    testar_formato_atencao()
    testar_exemplo_numerico()
    testar_fator_escala()
    print("\nTodos os testes passaram.")
    print("\n--- Matriz com os pesos de atenção ---")
    mostrar_matriz_final()
