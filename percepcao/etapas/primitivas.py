"""
Ajuste de primitivas: a etapa final do pipeline (o "Michelangelo" que tira
o "David" do mármore).

Contrato (regra 3 do combinado em percepcao/nuvem.py):

  Entrada: uma Nuvem já filtrada e COM normais (o RANSAC de cilindro usa
           as normais; sem elas a função reclama).
  Saída:   uma LISTA de primitivas, cada uma um dicionário no MESMO formato
           das "primitivas" do GT (ver percepcao/simulacao/cenas.py):

      {"tipo": "cilindro", "centro": [x, y, z], "eixo": [ex, ey, ez],
       "raio": r, "altura": h}
      {"tipo": "plano", "normal": [nx, ny, nz], "d": d}
          (o plano é o conjunto de pontos x com  normal · x + d = 0)

  Tudo em metros, no referencial do mundo; eixo e normal com tamanho 1.
  Assim a mesma função de erro (em percepcao/avaliacao.py) compara
  estimativa e GT.

  Campo extra: "_inliers", os índices (na nuvem de entrada) dos pontos que
  explicam a primitiva. Começa com "_" para dizer "não faz parte do
  formato do GT": quem só quer o modelo ignora; a avaliação usa para ver
  qual objeto a primitiva pegou.

Os RÓTULOS da nuvem NÃO são usados aqui: o robô de verdade não tem GT.

O roteiro (ajustar, no fim do arquivo):
  1. planos:    RANSAC do Open3D (segment_plane) + refinamento; tira os
                pontos do plano antes de procurar cilindros
  2. cilindros: RANSAC com normais (Schnabel et al., 2007), um cilindro
                por vez: acha o melhor, refina, tira os inliers, repete
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. Ferramentas pequenas
# ---------------------------------------------------------------------------
def _unitario(v):
    return v / np.linalg.norm(v)


# Dois vetores u, w de tamanho 1, perpendiculares ao eixo e entre si: um
# "sistema de coordenadas" no plano da seção do cilindro.
def _base_perpendicular(eixo):
    ref = np.array([1.0, 0.0, 0.0]) if abs(eixo[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unitario(np.cross(eixo, ref))
    w = np.cross(eixo, u)
    return u, w


# O sinal de um eixo não importa (e e -e são a mesma reta). Para a saída
# ser sempre igual, escolhemos o sinal que deixa positiva a maior
# componente em módulo: o pilar sai [0, 0, 1], e não [0, 0, -1].
def _sinal_canonico(eixo):
    return eixo if eixo[np.argmax(np.abs(eixo))] > 0 else -eixo


# ---------------------------------------------------------------------------
# 2. Plano
#
# O segment_plane do Open3D faz o RANSAC: sorteia 3 pontos, monta o plano,
# conta quantos pontos ficam a menos de "dist" dele, e fica com o melhor.
#
# Problema: ele NÃO aceita semente (Open3D 0.20), e nem o
# o3d.utility.random.seed() o deixa repetível, porque ele roda em paralelo.
# A saída dele varia um pouco a cada chamada. Para o resultado final ser
# repetível, usamos o plano do Open3D só como ponto de partida e
# REFINAMOS (que é determinístico):
#   a) inliers = pontos a menos de "dist" do plano E com a normal paralela
#      à do plano (até tol_ang). O critério da normal impede que o plano
#      leve junto a "barriga" de um tubo deitado no piso, cujos pontos de
#      baixo ficam a menos de 1 cm do chão mas têm normal de lado;
#   b) plano de mínimos quadrados nesses inliers: o centroide está no
#      plano, e a normal é a direção de MENOR variação dos pontos (o menor
#      autovetor da covariância, via SVD);
#   c) repete a) e b) algumas vezes. Como o plano refinado quase não
#      depende de onde começou, os inliers convergem para o mesmo conjunto.
# ---------------------------------------------------------------------------
def _ajustar_plano(pontos, normais, origens, dist, tol_ang, iteracoes_o3d,
                   refinamentos=3):
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pontos)
    modelo, _ = pcd.segment_plane(distance_threshold=dist, ransac_n=3,
                                  num_iterations=iteracoes_o3d)
    normal, d = np.array(modelo[:3]), float(modelo[3])
    escala = np.linalg.norm(normal)
    normal, d = normal / escala, d / escala

    cos_tol = np.cos(np.radians(tol_ang))
    for _ in range(refinamentos):
        perto = np.abs(pontos @ normal + d) < dist
        alinhada = np.abs(normais @ normal) > cos_tol
        inliers = np.flatnonzero(perto & alinhada)
        if len(inliers) < 3:
            return None
        sel = pontos[inliers]
        centroide = sel.mean(axis=0)
        _, _, vt = np.linalg.svd(sel - centroide, full_matrices=False)
        normal = vt[-1]
        d = -float(normal @ centroide)

    # Sentido: a normal aponta para o lado de onde o plano foi visto (as
    # câmeras). Sem origens não há como saber; escolhemos o sinal canônico.
    if origens is not None:
        para_camera = (origens[inliers] - pontos[inliers]).mean(axis=0)
        if normal @ para_camera < 0:
            normal, d = -normal, -d
    elif not np.array_equal(normal, _sinal_canonico(normal)):
        normal, d = -normal, -d

    return {"tipo": "plano", "normal": normal.tolist(), "d": d,
            "_inliers": inliers}


# ---------------------------------------------------------------------------
# 3. Cilindro a partir de 2 pontos com normais (o "candidato")
#
# Num cilindro, toda normal é perpendicular ao eixo. Então, com duas
# normais n1 e n2 do mesmo cilindro, o eixo é perpendicular às duas:
#     eixo = n1 × n2 (normalizado)
# Se n1 e n2 forem quase paralelas, o produto vetorial é quase zero e a
# direção fica sem sentido: descartamos.
#
# Olhando o cilindro "de ponta" (projetando no plano perpendicular ao
# eixo), ele vira um círculo, e cada normal vira uma reta que passa pelo
# centro. O centro é a interseção das duas retas:
#     p1 + t·n1 = p2 + s·n2
# São 3 equações (x, y, z) e 2 incógnitas (t, s): resolvemos por mínimos
# quadrados, que no caso ideal dá a solução exata. Com r = q2 - q1 e
# b = n1 · n2 (as normais têm tamanho 1), as "equações normais" são
#     t - b·s = n1 · r
#    -b·t + s = -n2 · r
# um sistema 2x2 com solução fechada (det = 1 - b², que não é zero porque
# as normais não são paralelas). Escrever a conta à mão em vez de chamar
# np.linalg.lstsq deixou o RANSAC quase 2x mais rápido: ele roda milhares
# de vezes, e cada chamada do lstsq tem um custo fixo alto.
# O raio é a distância de p1 ao centro (usamos a média com p2).
#
# Com as normais apontando para FORA (orientadas para a câmera), o centro
# fica "atrás" dos pontos: t e s negativos. Se não, é um candidato absurdo
# (por exemplo, dois pontos de objetos diferentes).
# ---------------------------------------------------------------------------
def _candidato(p1, n1, p2, n2, com_sentido):
    eixo = np.cross(n1, n2)
    tam = np.linalg.norm(eixo)
    if tam < np.sin(np.radians(5)):          # normais quase paralelas
        return None
    eixo /= tam

    # n1 e n2 já são perpendiculares ao eixo (o produto vetorial garante);
    # só os pontos precisam ser projetados.
    q1 = p1 - (p1 @ eixo) * eixo
    q2 = p2 - (p2 @ eixo) * eixo
    r = q2 - q1
    b = n1 @ n2
    n1r, n2r = n1 @ r, n2 @ r
    det = 1.0 - b * b
    t = (n1r - b * n2r) / det
    s = (b * n1r - n2r) / det
    if com_sentido and (t > 0 or s > 0):
        return None
    centro = q1 + t * n1
    raio = 0.5 * (np.linalg.norm(q1 - centro) + np.linalg.norm(q2 - centro))
    return centro, eixo, raio


# ---------------------------------------------------------------------------
# 4. Consenso: quais pontos concordam com um cilindro (centro, eixo, raio)?
#
# Um ponto é inlier se:
#   - está na casca: |distância ao eixo - raio| < tol_dist
#   - a sua normal aponta na direção radial (saindo do eixo), com erro
#     menor que tol_ang. Com as normais orientadas, exigimos o sentido
#     também (n · radial > cos); sem orientação, só a direção (|n · radial|).
# O critério da normal é o que separa o tubo dos pontos de outro objeto
# que por acaso caem na casca (por exemplo, o piso cortando o cilindro).
# ---------------------------------------------------------------------------
def _consenso(pontos, normais, centro, eixo, raio, tol_dist, cos_tol,
              com_sentido):
    rel = pontos - centro
    radial = rel - np.outer(rel @ eixo, eixo)
    dist = np.linalg.norm(radial, axis=1)
    cos = np.einsum("ij,ij->i", normais, radial) / np.maximum(dist, 1e-12)
    if not com_sentido:
        cos = np.abs(cos)
    return (np.abs(dist - raio) < tol_dist) & (cos > cos_tol)


# ---------------------------------------------------------------------------
# 5. Refinamento: o cilindro que melhor passa pelos inliers
#
# O candidato vem de só 2 pontos e 2 normais, e as normais têm erro de ~1°.
# O refinamento usa TODOS os inliers e só as posições (não as normais):
# minimiza a soma de (distância ao eixo - raio)² por Gauss-Newton.
#
# Parâmetros (5, o mínimo para um cilindro infinito): partindo do eixo e0
# e do centro c0 atuais, com a base u, w perpendicular a e0,
#     eixo   = normalizar(e0 + α·u + β·w)    (inclina o eixo)
#     centro = c0 + x·u + y·w                (desloca o eixo de lado)
#     raio   = r
# A cada passo: resíduos, Jacobiana por diferenças finitas (5 colunas, uma
# por parâmetro), e o passo de mínimos quadrados J·δ = -resíduos. Depois
# recentra a base no novo eixo e repete. Converge em poucas iterações
# porque o candidato já começa perto.
# ---------------------------------------------------------------------------
def _residuos(pontos, c0, e0, u, w, params):
    alfa, beta, x, y, r = params
    eixo = _unitario(e0 + alfa * u + beta * w)
    centro = c0 + x * u + y * w
    rel = pontos - centro
    radial = rel - np.outer(rel @ eixo, eixo)
    return np.linalg.norm(radial, axis=1) - r, centro, eixo


def _refinar_cilindro(pontos, centro, eixo, raio, iteracoes=10, h=1e-6):
    for _ in range(iteracoes):
        u, w = _base_perpendicular(eixo)
        p0 = np.array([0.0, 0.0, 0.0, 0.0, raio])
        res, _, _ = _residuos(pontos, centro, eixo, u, w, p0)
        J = np.empty((len(pontos), 5))
        for k in range(5):
            dp = p0.copy()
            dp[k] += h
            J[:, k] = (_residuos(pontos, centro, eixo, u, w, dp)[0] - res) / h
        passo, *_ = np.linalg.lstsq(J, -res, rcond=None)
        _, centro, eixo = _residuos(pontos, centro, eixo, u, w, p0 + passo)
        raio = raio + passo[4]
        if np.abs(passo).max() < 1e-9:
            break
    return centro, eixo, raio


# ---------------------------------------------------------------------------
# 6. RANSAC de UM cilindro sobre os pontos que sobraram
#
#   - sorteia 2 pontos (com as normais) -> candidato (seção 3)
#   - descarta candidatos com raio fora de [raio_min, raio_max]
#   - pontua o candidato contando inliers numa AMOSTRA de no máximo
#     "amostra_consenso" pontos (sorteada uma vez). Contar em todos os
#     pontos a cada iteração é o que mais custa; a amostra só serve para
#     ordenar os candidatos, e o vencedor é conferido na nuvem toda
#     (Schnabel et al. fazem algo parecido).
#   - o melhor candidato é refinado (seção 5) e os inliers recalculados na
#     nuvem toda com o cilindro refinado (2 voltas, porque inliers melhores
#     dão um ajuste melhor)
# ---------------------------------------------------------------------------
def _ransac_cilindro(pontos, normais, rng, iteracoes, tol_dist, tol_ang,
                     raio_min, raio_max, amostra_consenso, com_sentido):
    n = len(pontos)
    cos_tol = np.cos(np.radians(tol_ang))
    if n > amostra_consenso:
        amostra = rng.choice(n, amostra_consenso, replace=False)
    else:
        amostra = np.arange(n)

    # Todos os pares sorteados de uma vez (mais rápido que sortear dentro do
    # laço); pares com o mesmo ponto duas vezes são pulados.
    pares = rng.integers(n, size=(iteracoes, 2))

    melhor, melhor_n = None, 0
    for i, j in pares:
        if i == j:
            continue
        cand = _candidato(pontos[i], normais[i], pontos[j], normais[j],
                          com_sentido)
        if cand is None or not raio_min <= cand[2] <= raio_max:
            continue
        votos = _consenso(pontos[amostra], normais[amostra], *cand,
                          tol_dist, cos_tol, com_sentido).sum()
        if votos > melhor_n:
            melhor, melhor_n = cand, votos
    if melhor is None:
        return None

    centro, eixo, raio = melhor
    inliers = _consenso(pontos, normais, centro, eixo, raio, tol_dist,
                        cos_tol, com_sentido)
    for _ in range(2):
        if inliers.sum() < 6:
            return None
        centro, eixo, raio = _refinar_cilindro(pontos[inliers], centro, eixo, raio)
        if not raio_min <= raio <= raio_max:
            return None
        inliers = _consenso(pontos, normais, centro, eixo, raio, tol_dist,
                            cos_tol, com_sentido)
    return centro, eixo, raio, np.flatnonzero(inliers)


# Centro e altura: o cilindro do RANSAC é infinito. A parte que existe é a
# que tem pontos: projetamos os inliers no eixo e ficamos com o trecho do
# menor ao maior. O centro é o meio desse trecho.
# (Com a cena vista só em parte, a altura é a do trecho VISTO.)
def _limitar(pontos_inliers, centro, eixo):
    eixo = _sinal_canonico(eixo)
    t = (pontos_inliers - centro) @ eixo
    meio = centro + eixo * (t.min() + t.max()) / 2
    return meio, eixo, float(t.max() - t.min())


# ---------------------------------------------------------------------------
# 7. A etapa
#
# Parâmetros (distâncias em metros, ângulos em graus):
#   semente:          o RANSAC é aleatório; a mesma semente dá o mesmo
#                     resultado (np.random.default_rng(semente))
#   max_planos:       quantos planos procurar (a cena tem só o piso)
#   dist_plano:       distância máxima ao plano para ser inlier
#   min_pontos_plano: um plano com menos inliers que isso não conta
#   iteracoes_plano:  iterações do segment_plane
#   tol_dist, tol_ang: o consenso do cilindro (seção 4)
#   raio_min, raio_max: limites de raio aceitos, para descartar candidatos
#                     absurdos (dependem da cena: aqui, tubos de 5 a 15 cm)
#   min_pontos:       um cilindro com menos inliers que isso não conta, e
#                     a busca para quando sobram menos pontos que isso
#   max_cilindros:    limite de segurança para o laço
#   iteracoes:        sorteios do RANSAC por cilindro
#   amostra_consenso: pontos usados para pontuar os candidatos (seção 6)
#   tol_ang_plano:    tolerância da normal no refinamento do plano
#
# A busca para quando: sobram poucos pontos, o RANSAC não acha candidato
# válido, o melhor tem menos que min_pontos inliers, ou chegou a
# max_cilindros. O que sobra no fim são pontos não explicados (cantos,
# tampas, ruído).
# ---------------------------------------------------------------------------
def ajustar(nuvem, semente=0, max_planos=1, dist_plano=0.01,
            min_pontos_plano=1000, iteracoes_plano=1000, tol_ang_plano=20.0,
            tol_dist=0.01, tol_ang=20.0, raio_min=0.02, raio_max=0.5,
            min_pontos=100, max_cilindros=10, iteracoes=1000,
            amostra_consenso=3000):
    if nuvem.normais is None:
        raise ValueError("o ajuste de primitivas precisa das normais: rode a "
                         "etapa de normais antes (estimar_normais)")

    rng = np.random.default_rng(semente)
    pontos, normais = nuvem.pontos, nuvem.normais
    com_sentido = nuvem.origens is not None
    # "restantes" são os índices (na nuvem de entrada) ainda não explicados
    restantes = np.arange(len(nuvem))
    primitivas = []

    for _ in range(max_planos):
        if len(restantes) < min_pontos_plano:
            break
        orig = None if nuvem.origens is None else nuvem.origens[restantes]
        plano = _ajustar_plano(pontos[restantes], normais[restantes], orig,
                               dist_plano, tol_ang_plano, iteracoes_plano)
        if plano is None or len(plano["_inliers"]) < min_pontos_plano:
            break
        plano["_inliers"] = restantes[plano["_inliers"]]
        primitivas.append(plano)
        restantes = np.setdiff1d(restantes, plano["_inliers"])

    for _ in range(max_cilindros):
        if len(restantes) < min_pontos:
            break
        achou = _ransac_cilindro(pontos[restantes], normais[restantes], rng,
                                 iteracoes, tol_dist, tol_ang, raio_min,
                                 raio_max, amostra_consenso, com_sentido)
        if achou is None or len(achou[3]) < min_pontos:
            break
        centro, eixo, raio, inliers = achou
        centro, eixo, altura = _limitar(pontos[restantes][inliers], centro, eixo)
        primitivas.append({"tipo": "cilindro", "centro": centro.tolist(),
                           "eixo": eixo.tolist(), "raio": float(raio),
                           "altura": altura, "_inliers": restantes[inliers]})
        restantes = np.delete(restantes, inliers)

    return primitivas
