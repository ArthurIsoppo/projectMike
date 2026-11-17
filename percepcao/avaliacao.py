"""
Avaliação contra o ground truth: tudo que compara o que o pipeline produziu
com a "verdade" da cena simulada.

  conferir:       a projeção está certa? (piso em z = 0, cilindros no raio)
  medir_quadro:   o que a aranha viu do galho em um quadro
  normais:        normais_verdadeiras, erro_normais, resumo_normais
  primitivas:     associar_primitivas, erro_primitivas
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. Conferência da projeção: os pontos de cada cilindro estão mesmo a
#    "raio" do eixo?
#
# Para cada ponto, calculamos a distância até a reta do eixo do GT.
# Se a conversão estiver certa, essa distância é igual ao raio.
# Os pontos das tampas (pontas do cilindro) ficam fora da conta, porque
# lá a distância ao eixo vai de 0 até o raio.
# O plano (o piso) é conferido pela altura: tem que estar em z = 0.
# ---------------------------------------------------------------------------
def conferir(pontos, rotulos, gt):
    for c in gt["primitivas"]:
        if c["tipo"] == "plano":
            piso = pontos[rotulos == c["id_pybullet"]]
            print(f"  piso: {len(piso):6d} pontos, |z| máximo = "
                  f"{np.abs(piso[:, 2]).max() * 1000:.2f} mm (deveria ser ~0)")
            continue

        sel = pontos[rotulos == c["id_pybullet"]]
        if len(sel) == 0:
            print(f"  {c['nome']}: nenhum ponto!")
            continue
        eixo, centro = np.array(c["eixo"]), np.array(c["centro"])
        rel = sel - centro
        t = rel @ eixo                              # posição ao longo do eixo
        lateral = np.abs(t) < c["altura"] / 2 - 0.005   # tira as tampas
        dist = np.linalg.norm(rel - np.outer(t, eixo), axis=1)[lateral]
        erro = (dist - c["raio"]) * 1000

        # Cobertura: quantos graus da volta do cilindro têm pontos.
        # Montamos dois vetores u e w perpendiculares ao eixo (um "relógio"
        # em volta do eixo), medimos o ângulo de cada ponto nesse relógio e
        # contamos quantas fatias de 10° têm pelo menos um ponto.
        ref = [1.0, 0.0, 0.0] if abs(eixo[0]) < 0.9 else [0.0, 1.0, 0.0]
        u = np.cross(eixo, ref)
        u /= np.linalg.norm(u)
        w = np.cross(eixo, u)
        radial = (rel - np.outer(t, eixo))[lateral]
        angulo = np.degrees(np.arctan2(radial @ w, radial @ u))   # -180 a 180
        fatias = np.unique(((angulo + 180) // 10).astype(int))
        cobertura = 10 * len(fatias)

        print(f"  {c['nome']:13s} {len(sel):6d} pontos, raio GT "
              f"{c['raio'] * 1000:.0f} mm, medido {np.median(dist) * 1000:.1f} mm "
              f"(erro máx {np.abs(erro).max():.1f} mm), "
              f"cobertura {cobertura}° de 360°")


# ---------------------------------------------------------------------------
# 2. O que a aranha viu do galho em um quadro
#
#   cil:    a primitiva do galho no GT; cima: o "cima" da pose da aranha
#           (ver simulacao/trajetoria.py)
#
#   arco:   quantos graus da volta do tubo aparecem. A aranha vê uma faixa
#           contínua em volta do topo, então basta o maior ângulo menos o
#           menor (o topo é 0°, um lado é negativo e o outro positivo)
#   trecho: de onde até onde, ao longo do tubo, aparecem pontos
#   teorico: o maior arco que dá para ver de um ponto a uma distância D do
#            eixo é 2 * arccos(raio / D). Com raio 0,10 e D = 0,25, dá 133°.
#            Serve para conferir se o arco medido faz sentido.
#   raio:   mediana da distância dos pontos ao eixo (deveria ser o raio)
# ---------------------------------------------------------------------------
def medir_quadro(pontos, rotulos, cil, cima):
    eixo = np.array(cil["eixo"])
    base = np.array(cil["centro"]) - eixo * cil["altura"] / 2
    sel = pontos[rotulos == cil["id_pybullet"]]
    if len(sel) == 0:
        return None

    rel = sel - base
    t = rel @ eixo                         # posição ao longo do tubo
    radial = rel - np.outer(t, eixo)       # parte perpendicular ao eixo
    dist = np.linalg.norm(radial, axis=1)

    # Ângulo de cada ponto em volta do eixo, com 0° = topo do tubo ("cima")
    lado = np.cross(eixo, cima)
    angulo = np.degrees(np.arctan2(radial @ lado, radial @ cima))

    return {
        "pontos_galho": int(len(sel)),
        "arco_graus": float(angulo.max() - angulo.min()),
        "trecho_m": [float(t.min()), float(t.max())],
        "raio_mediano_mm": float(np.median(dist) * 1000),
    }


# ---------------------------------------------------------------------------
# 3. A normal VERDADEIRA de cada ponto, calculada a partir do GT
#
#   plano:    a normal do plano, a mesma para todos os pontos dele
#   cilindro: na lateral, a direção que sai do eixo e passa pelo ponto
#             (a "parte de lado" da conta da distância ao eixo, com
#             tamanho 1). Nas tampas, o próprio eixo, para cima ou para
#             baixo conforme a tampa.
#   rótulo sem primitiva (-1): NaN (não entra nas contas)
#
# Todas apontam para FORA do objeto, que é o sentido que queremos nas
# normais estimadas.
# ---------------------------------------------------------------------------
def normais_verdadeiras(nuvem, gt):
    verdade = np.full((len(nuvem), 3), np.nan)

    for pr in gt["primitivas"]:
        sel = nuvem.rotulos == pr["id_pybullet"]
        if not sel.any():
            continue

        if pr["tipo"] == "plano":
            verdade[sel] = pr["normal"]

        elif pr["tipo"] == "cilindro":
            eixo, centro = np.array(pr["eixo"]), np.array(pr["centro"])
            rel = nuvem.pontos[sel] - centro
            t = rel @ eixo                       # posição ao longo do eixo
            lateral = rel - np.outer(t, eixo)    # parte perpendicular ao eixo
            n = lateral / np.linalg.norm(lateral, axis=1, keepdims=True)

            # Tampas: pontos perto das pontas (a menos de 2 mm do fim) e
            # mais para dentro que o raio
            tampa = (np.abs(t) > pr["altura"] / 2 - 0.002) & \
                    (np.linalg.norm(lateral, axis=1) < pr["raio"] * 0.98)
            n[tampa] = np.outer(np.sign(t[tampa]), eixo)
            verdade[sel] = n

    return verdade


# ---------------------------------------------------------------------------
# 4. Erro angular entre a normal estimada e a verdadeira, em graus
#
#   direcao:  ignora o sentido (uma normal para dentro e uma para fora na
#             mesma reta dão erro 0). Mede se a RETA está certa:
#                 arccos(|n_est · n_gt|)          vai de 0° a 90°
#   sentido:  com o sentido. Uma normal invertida dá ~180°:
#                 arccos(n_est · n_gt)            vai de 0° a 180°
#
# Separar os dois mostra se o problema está na estimativa (a direção) ou só
# na orientação (o sentido).
# ---------------------------------------------------------------------------
def erro_normais(normais_est, normais_gt):
    cos = np.einsum("ij,ij->i", normais_est, normais_gt)   # produto escalar por linha
    cos = np.clip(cos, -1.0, 1.0)
    return {
        "direcao": np.degrees(np.arccos(np.abs(cos))),
        "sentido": np.degrees(np.arccos(cos)),
    }


# Resumo por objeto: mediana e percentil 90 do erro de direção, e a
# porcentagem de normais com o sentido certo (erro com sentido < 90°)
def resumo_normais(nuvem, gt):
    verdade = normais_verdadeiras(nuvem, gt)
    erro = erro_normais(nuvem.normais, verdade)
    resumo = {}
    for pr in gt["primitivas"]:
        sel = (nuvem.rotulos == pr["id_pybullet"]) & ~np.isnan(verdade[:, 0])
        if not sel.any():
            continue
        d = erro["direcao"][sel]
        resumo[pr["nome"]] = {
            "pontos": int(sel.sum()),
            "erro_mediano": float(np.median(d)),
            "erro_p90": float(np.percentile(d, 90)),
            "sentido_certo_%": float(100 * np.mean(erro["sentido"][sel] < 90)),
        }
    return resumo


# ---------------------------------------------------------------------------
# 5. Erro das primitivas: o modelo estimado contra o do GT
#
# Primeiro é preciso saber QUAL estimada corresponde a QUAL do GT (a
# "associação"); só depois dá para comparar números. Duas formas:
#
#   a) pelos rótulos (se vier a nuvem e a estimada tiver "_inliers"): o
#      objeto do GT é o rótulo da maioria dos pontos que a primitiva
#      explicou. É o jeito mais direto, e só a AVALIAÇÃO olha os rótulos
#      (o ajuste não).
#   b) pela geometria (sem nuvem): para cilindros, a distância do centro
#      estimado à reta do eixo do GT; para planos, a diferença de "d" (com
#      as normais parecidas). Serve para primitivas inventadas e para
#      quando não houver rótulos.
#
# Em ambos, um par só vale se o tipo bate, e cada primitiva (do GT e
# estimada) entra em no máximo um par. Escolhemos os pares do "melhor" para
# o "pior" (guloso): o par mais convincente é fechado primeiro.
#   - em a), "melhor" = mais pontos do objeto. Se o ajuste partir um tubo em
#     dois cilindros, fica o maior, e o outro vira falso positivo.
#   - em b), "melhor" = menor distância. Um par longe demais (mais longe que
#     o raio do GT, ou eixos/normais a mais de max_ang graus) não vale: a
#     estimada vira falso positivo e o GT fica não encontrado.
#
# Por que a distância do CENTRO estimado à reta do GT, e não a distância
# entre as duas retas? Duas retas infinitas podem se cruzar longe dos
# objetos (o eixo do pilar e o de um tubo inclinado, por exemplo) e dar
# distância 0 entre objetos diferentes. O centro estimado é um ponto no meio
# do pedaço que a câmera viu, então ele só fica perto da reta do GT se o
# cilindro estiver mesmo lá.
# ---------------------------------------------------------------------------
def _distancia_a_reta(ponto, centro, eixo):
    rel = np.asarray(ponto) - np.asarray(centro)
    eixo = np.asarray(eixo)
    return float(np.linalg.norm(rel - (rel @ eixo) * eixo))


def _angulo_retas(a, b):
    # arccos(|a · b|): o sinal do eixo (ou da normal) não importa
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a, b)), 0.0, 1.0))))


def associar_primitivas(estimadas, gt, nuvem=None, max_ang=30.0):
    gts = gt["primitivas"]
    candidatos = []          # (custo, i_est, j_gt): menor custo = melhor

    for i, est in enumerate(estimadas):
        if nuvem is not None and "_inliers" in est:
            rotulos = nuvem.rotulos[est["_inliers"]]
            for j, g in enumerate(gts):
                n = int(np.sum(rotulos == g["id_pybullet"]))
                if g["tipo"] == est["tipo"] and n > len(rotulos) / 2:
                    candidatos.append((-n, i, j))       # maioria
            continue

        for j, g in enumerate(gts):
            if g["tipo"] != est["tipo"]:
                continue
            if est["tipo"] == "cilindro":
                if _angulo_retas(est["eixo"], g["eixo"]) > max_ang:
                    continue
                dist = _distancia_a_reta(est["centro"], g["centro"], g["eixo"])
                if dist < g["raio"]:
                    candidatos.append((dist, i, j))
            else:
                if _angulo_retas(est["normal"], g["normal"]) > max_ang:
                    continue
                d_est = est["d"] if np.dot(est["normal"], g["normal"]) >= 0 \
                    else -est["d"]
                candidatos.append((abs(d_est - g["d"]), i, j))

    pares, usadas_est, usadas_gt = {}, set(), set()
    for _, i, j in sorted(candidatos):
        if i not in usadas_est and j not in usadas_gt:
            pares[j] = i
            usadas_est.add(i)
            usadas_gt.add(j)
    falsos = [i for i in range(len(estimadas)) if i not in usadas_est]
    return pares, falsos


# ---------------------------------------------------------------------------
# 6. Os erros de um par
#
# Cilindro (mm e graus; os erros COM SINAL são estimado - GT, então um
# negativo diz "ficou menor", que é o que o achatamento do voxel faz):
#   raio_mm, raio_%:  erro de raio, absoluto e relativo ao raio do GT
#   eixo_graus:       arccos(|e_est · e_gt|), de 0° a 90°
#   dist_eixo_mm:     distância do centro estimado à reta do eixo do GT.
#                     Dois eixos paralelos mas deslocados têm eixo_graus = 0;
#                     só esta medida mostra o deslocamento.
#   altura_mm:        erro de altura. Atenção: a altura estimada é a do
#                     trecho VISTO; num tubo visto só em parte (o galho),
#                     este erro mede o que a câmera não viu, não o ajuste.
# Plano:
#   normal_graus:     arccos(|n_est · n_gt|)
#   d_mm:             erro de d, depois de virar a estimada para o mesmo
#                     lado da do GT (n e -n descrevem o mesmo plano, desde
#                     que d troque de sinal junto)
# ---------------------------------------------------------------------------
def _erros_par(est, g):
    if g["tipo"] == "cilindro":
        return {
            "raio_mm": 1000 * (est["raio"] - g["raio"]),
            "raio_%": 100 * (est["raio"] - g["raio"]) / g["raio"],
            "eixo_graus": _angulo_retas(est["eixo"], g["eixo"]),
            "dist_eixo_mm": 1000 * _distancia_a_reta(est["centro"], g["centro"],
                                                     g["eixo"]),
            "altura_mm": 1000 * (est["altura"] - g["altura"]),
        }
    d_est = est["d"] if np.dot(est["normal"], g["normal"]) >= 0 else -est["d"]
    return {
        "normal_graus": _angulo_retas(est["normal"], g["normal"]),
        "d_mm": 1000 * (d_est - g["d"]),
    }


# Erro de cada primitiva do GT, por nome (como o resumo_normais):
#     {"pilar": {"tipo": "cilindro", "encontrada": True, "raio_mm": ...}, ...}
# Uma primitiva do GT sem par fica {"tipo": ..., "encontrada": False}.
#
# Devolve (por_objeto, falsos_positivos). Os falsos positivos ficam numa
# lista à parte porque não têm nome no GT: cada um é a primitiva estimada
# (sem o "_inliers") mais "pontos" (quantos inliers, se houver).
# "pontos" também aparece nas encontradas, quando a estimada tem _inliers.
def erro_primitivas(estimadas, gt, nuvem=None, max_ang=30.0):
    pares, falsos = associar_primitivas(estimadas, gt, nuvem, max_ang)

    def pontos(est):
        return {"pontos": len(est["_inliers"])} if "_inliers" in est else {}

    por_objeto = {}
    for j, g in enumerate(gt["primitivas"]):
        if j not in pares:
            por_objeto[g["nome"]] = {"tipo": g["tipo"], "encontrada": False}
            continue
        est = estimadas[pares[j]]
        por_objeto[g["nome"]] = {"tipo": g["tipo"], "encontrada": True,
                                 **_erros_par(est, g), **pontos(est)}

    falsos_positivos = [
        {**{k: v for k, v in estimadas[i].items() if k != "_inliers"},
         **pontos(estimadas[i])}
        for i in falsos]
    return por_objeto, falsos_positivos
