import numpy as np

def softmax(x):
    # Subtrai o valor máximo de cada vetor de entrada
    x_deslocado = x - np.max(x, axis=-1, keepdims=True)

    # calcula  e^x  para cada elemento do vetor ou matriz
    exp_x = np.exp(x_deslocado)

    # Calcula a soma de exp_x para normalização
    soma_exp_x = np.sum(exp_x, axis=-1, keepdims=True)

    # Normalizar para obter probabilidades
    probabilidades = exp_x / soma_exp_x

    return probabilidades
    
def scaled_dot_product_attention(q, k, v, retornar_pesos=False):
    # Dimensão de Q, K e V já são iguais
    dimensao = q.shape[-1]
    print(f"dimensao Q: {dimensao}")

    # Multiplica Q pela transposta de K
    pontuacoes_brutas = np.dot(q, k.T)

    # Fator de escala (raiz de d_k) para evitar valores muito grandes no softmax
    fator_escala = np.sqrt(dimensao)

    # Q . K^T / raiz de dimensao
    pontuacoes_escaladas = pontuacoes_brutas / fator_escala

    # Softmax
    pesos_atencao = softmax(pontuacoes_escaladas)

    # Combinação ponderada dos valores usando os pesos de atenção
    resultado = np.dot(pesos_atencao, v)

    if retornar_pesos:
        return resultado, np.asarray(pesos_atencao)
    return resultado

# Pedi ajuda para o GPT me ajudar a gerar uma forma de visualizar a matriz de pesos de atenção
def mostrar_matriz_atencao(pesos_atencao):
    M = np.asarray(pesos_atencao)
    n_lin, n_col = M.shape
    print("     " + "".join(f"  K{j}   " for j in range(n_col)))
    print("    " + "-" * (8 * n_col))
    for i in range(n_lin):
        linha = "  ".join(f"{M[i, j]:.4f}" for j in range(n_col))
        print(f" Q{i} | {linha}")
    print()