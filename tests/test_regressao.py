"""
Testes de regressão: os números de referência, medidos ANTES da
reorganização em pacote, têm que continuar saindo iguais.

Rodar (com o venv ativo, da raiz do projeto):
    pytest

Não precisa de data/: cada teste gera as nuvens na hora (com o PyBullet em
modo DIRECT, sem janela) e grava só em pastas temporárias. Leva uns 15 s.

Tolerância: as contagens de pontos têm que bater exatamente; as medidas em
mm e em graus podem variar só na última casa decimal mostrada.
"""
import re
from dataclasses import replace

import numpy as np
import pybullet as p
import pytest

from percepcao.avaliacao import (conferir, erro_primitivas, medir_quadro,
                                 resumo_normais)
from percepcao.etapas.filtros import reduzir_voxel
from percepcao.etapas.normais import estimar_normais
from percepcao.etapas.primitivas import ajustar
from percepcao.nuvem import Nuvem
from percepcao.pipeline import PIPELINE_PADRAO, Etapa, rodar, sem
from percepcao.simulacao import cenas, trajetoria
from percepcao.simulacao.projecao import fotografar


# Uma conexão com o PyBullet para o arquivo todo. Cada teste monta a sua
# cena do zero (resetSimulation), então a ordem dos testes não importa.
@pytest.fixture(scope="module", autouse=True)
def pybullet_direct():
    p.connect(p.DIRECT)
    yield
    p.disconnect()


def montar(nome):
    p.resetSimulation()
    return cenas.montar_tubos() if nome == "tubos" else cenas.montar_galho()


def galho_do(gt):
    return [pr for pr in gt["primitivas"] if pr["tipo"] == "cilindro"][0]


# ---------------------------------------------------------------------------
# gerar_teste.py: quantos pontos de cada objeto em cada nuvem do conjunto fixo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_vistas, total, contagem", [
    (1, 168402, {0: 151289, 1: 8686, 2: 3248, 3: 5179}),
    (3, 506976, {0: 445036, 1: 38138, 2: 12245, 3: 11557}),
])
def test_conjunto_tubos(n_vistas, total, contagem):
    montar("tubos")
    nv = fotografar(cenas.VISTAS_TUBOS[:n_vistas])
    assert len(nv) == total
    assert nv.contagem() == contagem


@pytest.mark.parametrize("altura, total, contagem", [
    (0.05, 238414, None),        # a referência só tem o total
    (0.15, 152868, {0: 29592, 1: 123276}),
    (0.30, 111324, {0: 38380, 1: 72944}),
])
def test_conjunto_galho(altura, total, contagem):
    cil = galho_do(montar("galho"))
    olho, alvo, cima = trajetoria.pose_aranha(cil, 2.0, altura=altura,
                                              frente=altura)
    nv = fotografar([(olho, alvo, cima)], near=trajetoria.NEAR,
                    prof_max=trajetoria.PROF_MAX)
    assert len(nv) == total
    if contagem is not None:
        assert nv.contagem() == contagem


# ---------------------------------------------------------------------------
# gerar_nuvem.py 3: a conferência contra o GT
#
# O conferir() só imprime, então lemos os números do texto impresso
# (capsys guarda o que foi para o terminal).
# ---------------------------------------------------------------------------
def test_conferencia_3_vistas(capsys):
    gt = montar("tubos")
    nv = fotografar(cenas.VISTAS_TUBOS[:3])
    assert len(nv) == 506976

    conferir(nv.pontos, nv.rotulos, gt)
    saida = capsys.readouterr().out

    m = re.search(r"piso:.*\|z\| máximo = ([\d.]+) mm", saida)
    assert m, "o piso não apareceu na conferência"
    assert float(m.group(1)) <= 0.01

    esperado = {"pilar": (150.0, 360), "tubo_piso": (80.0, 290),
                "tubo_elevado": (50.0, 360)}
    for nome, (raio, cobertura) in esperado.items():
        m = re.search(rf"{nome}\s.*medido ([\d.]+) mm \(erro máx ([\d.]+) mm\), "
                      rf"cobertura (\d+)°", saida)
        assert m, f"{nome} não apareceu na conferência"
        assert float(m.group(1)) == pytest.approx(raio, abs=0.1)
        assert float(m.group(2)) <= 0.1
        assert int(m.group(3)) == cobertura


# ---------------------------------------------------------------------------
# aranha.py: o primeiro quadro da subida
# ---------------------------------------------------------------------------
def test_quadro_0_da_aranha():
    cil = galho_do(montar("galho"))
    olho, alvo, cima = trajetoria.pose_aranha(cil, trajetoria.INICIO)
    nv = fotografar([(olho, alvo, cima)], near=trajetoria.NEAR,
                    prof_max=trajetoria.PROF_MAX)
    assert len(nv) == 200163

    m = medir_quadro(nv.pontos, nv.rotulos, cil, cima)
    assert m is not None
    arco = m["arco_graus"]
    assert isinstance(arco, float)
    assert round(arco) == 135
    assert m["raio_mediano_mm"] == pytest.approx(100.0, abs=0.1)


# ---------------------------------------------------------------------------
# exp_voxel_normais.py: voxel de 1 cm + normais com raio de 3 cm, e um ponto
# da grade (voxel 3 cm x raio 2 cm)
#
# Passa pelo .ply (salvar e carregar), como o experimento faz com o
# data/teste/tubos_3vistas.ply.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tubos_3vistas(tmp_path_factory):
    gt = montar("tubos")
    caminho = tmp_path_factory.mktemp("teste") / "tubos_3vistas.ply"
    fotografar(cenas.VISTAS_TUBOS[:3]).salvar(caminho)
    return Nuvem.carregar(caminho), gt


def test_voxel_e_normais(tubos_3vistas):
    nuvem, gt = tubos_3vistas
    red = reduzir_voxel(nuvem, tamanho=0.01)
    assert len(red) == 219384

    res = resumo_normais(estimar_normais(red, raio=0.03), gt)
    esperado = {"pilar": 0.47, "tubo_piso": 0.89, "tubo_elevado": 1.37}
    for nome, erro in esperado.items():
        assert res[nome]["erro_mediano"] == pytest.approx(erro, abs=0.01)
    # A referência "99.7%" é o valor arredondado da tabela: o código antigo
    # dá 99.68 no tubo_piso. Por isso compara com 1 casa, como é impresso.
    for nome in ["tubo_piso", "tubo_elevado"]:
        assert round(res[nome]["sentido_certo_%"], 1) >= 99.7


def test_grade_voxel3_raio2(tubos_3vistas):
    nuvem, gt = tubos_3vistas
    red = reduzir_voxel(nuvem, tamanho=0.03)
    res = resumo_normais(estimar_normais(red, raio=0.02), gt)
    assert res["tubo_elevado"]["erro_mediano"] == pytest.approx(55.75, abs=0.01)


# ---------------------------------------------------------------------------
# pipeline.py: as contagens de cada etapa do pipeline padrão
#
# repeticoes=1 para o teste não ficar lento: aqui só interessam as
# contagens (os tempos dependem da máquina e não são testados).
# ---------------------------------------------------------------------------
def test_pipeline_padrao(tubos_3vistas):
    nuvem, _ = tubos_3vistas
    assert nuvem.contagem() == {0: 445036, 1: 38138, 2: 12245, 3: 11557}

    final, primitivas, relatorio = rodar(nuvem, PIPELINE_PADRAO, repeticoes=1)
    linhas = {r["etapa"]: r for r in relatorio}
    assert [r["etapa"] for r in relatorio] == ["outliers", "voxel", "normais",
                                               "primitivas"]

    esperado = {
        "outliers": (506976, 482675, {0: 421133, 1: 38071, 2: 12005, 3: 11466}),
        "voxel":    (482675, 196572, {0: 166871, 1: 18543, 2: 5547, 3: 5611}),
        "normais":  (196572, 196572, {0: 166871, 1: 18543, 2: 5547, 3: 5611}),
    }
    for nome, (entrada, saida, por_objeto) in esperado.items():
        assert linhas[nome]["ligada"]
        assert linhas[nome]["pontos_entrada"] == entrada
        assert linhas[nome]["pontos_saida"] == saida
        assert linhas[nome]["por_objeto"] == por_objeto

    # O voxel é cronometrado pela funcao_tempo (sem rótulos); o resto, pela
    # própria funcao. As contagens acima vêm sempre da funcao.
    assert {n: linhas[n]["tempo_de"] for n in esperado} == {
        "outliers": "funcao", "voxel": "funcao_tempo", "normais": "funcao"}

    assert linhas["primitivas"]["ligada"] is False
    assert linhas["primitivas"]["tempo_ms"] is None
    assert primitivas is None
    assert final.normais is not None and len(final) == 196572


def test_pipeline_sem_outliers(tubos_3vistas):
    nuvem, _ = tubos_3vistas
    _, _, relatorio = rodar(nuvem, sem(PIPELINE_PADRAO, "outliers"),
                            repeticoes=1)
    linhas = {r["etapa"]: r for r in relatorio}
    assert linhas["outliers"]["ligada"] is False
    assert linhas["voxel"]["pontos_saida"] == 219384
    # sem() devolve uma cópia: o PIPELINE_PADRAO continua igual
    assert PIPELINE_PADRAO[0].ligada


# Antes do ajuste existir, este teste ligava a etapa de primitivas e
# esperava o NotImplementedError. Agora o ajuste existe, então o teste
# virou dois:
#   - a mensagem de "etapa não implementada" continua valendo para qualquer
#     etapa futura: testamos com uma etapa de mentira;
#   - a etapa de primitivas ligada de verdade (test_pipeline_primitivas_ligada)
def test_pipeline_etapa_nao_implementada(tubos_3vistas):
    nuvem, _ = tubos_3vistas

    def ainda_nao(n):
        raise NotImplementedError("falta fazer")

    with pytest.raises(RuntimeError, match="ainda não foi implementada"):
        rodar(nuvem, [Etapa("futura", ainda_nao)], repeticoes=1)


# A etapa de primitivas ligada, na ordem voxel -> outliers -> normais
# (decidida na Etapa 1 do ponto de operação). Voxel de 2 cm só para o teste
# ser rápido, com o raio das normais em 3x o voxel (6 cm). Com 2x (4 cm), as
# normais da parte de baixo do tubo_piso entortam por causa dos vizinhos do
# piso, e o ajuste acha um 2º cilindro falso ali (~145 pontos, r = 65 mm).
#
# Não conferimos contagens exatas de pontos: elas variam um pouco entre
# máquinas (ver a linha de base). Conferimos o que importa: 1 plano e 3
# cilindros, cada um pegando um objeto só, com raio a menos de 1% do GT.
# Os rótulos só são usados aqui, na avaliação: o ajustar não os vê.
def test_pipeline_primitivas_ligada(tubos_3vistas):
    nuvem, gt = tubos_3vistas
    e = {x.nome: x for x in PIPELINE_PADRAO}
    etapas = [replace(e["voxel"], parametros={"tamanho": 0.02}),
              e["outliers"],
              replace(e["normais"], parametros={"raio": 0.06}),
              replace(e["primitivas"], ligada=True)]
    final, primitivas, relatorio = rodar(nuvem, etapas, repeticoes=1)
    assert relatorio[-1]["etapa"] == "primitivas" and relatorio[-1]["ligada"]

    assert sorted(p["tipo"] for p in primitivas) == ["cilindro"] * 3 + ["plano"]
    por_id = {g["id_pybullet"]: g for g in gt["primitivas"]}
    achados = set()
    for p in primitivas:
        rotulos = final.rotulos[p["_inliers"]]
        ids, n = np.unique(rotulos, return_counts=True)
        assert n.max() / n.sum() > 0.99          # pegou um objeto só
        g = por_id[int(ids[n.argmax()])]
        assert g["tipo"] == p["tipo"]
        achados.add(g["nome"])
        if p["tipo"] == "plano":
            assert np.dot(p["normal"], g["normal"]) > np.cos(np.radians(0.5))
            assert abs(p["d"] - g["d"]) < 0.002
        else:
            assert np.linalg.norm(p["eixo"]) == pytest.approx(1.0)
            assert abs(np.dot(p["eixo"], g["eixo"])) > np.cos(np.radians(1))
            assert p["raio"] == pytest.approx(g["raio"], rel=0.01)
    assert achados == {"piso", "pilar", "tubo_piso", "tubo_elevado"}


# ---------------------------------------------------------------------------
# ajustar() numa cena inventada: um piso e um cilindro deitado, com
# normais e origens perfeitas. Sem PyBullet e sem voxel, o ajuste tem que
# recuperar os números exatos (a menos de arredondamento).
# ---------------------------------------------------------------------------
def cena_inventada(semente=0):
    rng = np.random.default_rng(semente)
    # piso z = 0, 2 m x 2 m
    piso = np.column_stack([rng.uniform(-1, 1, (4000, 2)), np.zeros(4000)])
    n_piso = np.tile([0.0, 0.0, 1.0], (4000, 1))
    # cilindro r = 0,1, eixo x, centro (0, 0, 0,5), comprimento 1 m;
    # só a metade de cima (a que uma câmera no alto veria)
    ang = rng.uniform(0, np.pi, 3000)
    x = rng.uniform(-0.5, 0.5, 3000)
    radial = np.column_stack([np.zeros(3000), np.cos(ang), np.sin(ang)])
    cil = np.array([0.0, 0.0, 0.5]) + 0.1 * radial + np.outer(x, [1, 0, 0])
    pontos = np.vstack([piso, cil])
    return Nuvem(pontos=pontos, rotulos=np.repeat([0, 1], [4000, 3000]),
                 normais=np.vstack([n_piso, radial]),
                 origens=np.tile([0.0, 0.0, 3.0], (len(pontos), 1)))


def test_ajustar_cena_inventada():
    prims = ajustar(cena_inventada(), semente=0)
    assert [p["tipo"] for p in prims] == ["plano", "cilindro"]
    plano, cil = prims
    assert plano["normal"] == pytest.approx([0, 0, 1], abs=1e-9)
    assert plano["d"] == pytest.approx(0, abs=1e-9)
    assert len(plano["_inliers"]) == 4000
    assert cil["raio"] == pytest.approx(0.1, abs=1e-6)
    assert cil["eixo"] == pytest.approx([1, 0, 0], abs=1e-6)
    assert cil["centro"] == pytest.approx([0, 0, 0.5], abs=0.01)
    assert cil["altura"] == pytest.approx(1.0, abs=0.01)
    assert len(cil["_inliers"]) == 3000


def test_ajustar_mesma_semente_mesmo_resultado():
    nuvem = cena_inventada()
    a, b = ajustar(nuvem, semente=7), ajustar(nuvem, semente=7)
    for pa, pb in zip(a, b):
        assert np.array_equal(pa["_inliers"], pb["_inliers"])
        assert {k: v for k, v in pa.items() if k != "_inliers"} == \
               {k: v for k, v in pb.items() if k != "_inliers"}


def test_ajustar_sem_normais():
    nuvem = replace(cena_inventada(), normais=None)
    with pytest.raises(ValueError, match="precisa das normais"):
        ajustar(nuvem)


def test_pipeline_filtro_que_nao_devolve_nuvem(tubos_3vistas):
    nuvem, _ = tubos_3vistas
    errada = Etapa("errada", lambda n: [n])      # devolve lista, não Nuvem
    with pytest.raises(TypeError, match="tem que devolver uma Nuvem"):
        rodar(nuvem, [errada], repeticoes=1)


# ---------------------------------------------------------------------------
# avaliacao.erro_primitivas com primitivas inventadas, cujos erros dá para
# calcular de cabeça.
#
# GT: piso z = 0; cilindro "a" em pé (r = 10 cm, eixo z, centro (0, 0, 1),
# 2 m); cilindro "b" deitado (r = 5 cm, eixo x, centro (1, 1, 0,5), 1 m).
# ---------------------------------------------------------------------------
GT_INVENTADO = {"unidade": "m", "primitivas": [
    {"tipo": "plano", "nome": "piso", "id_pybullet": 0,
     "normal": [0, 0, 1], "d": 0.0},
    {"tipo": "cilindro", "nome": "a", "id_pybullet": 1, "raio": 0.10,
     "altura": 2.0, "centro": [0, 0, 1], "eixo": [0, 0, 1]},
    {"tipo": "cilindro", "nome": "b", "id_pybullet": 2, "raio": 0.05,
     "altura": 1.0, "centro": [1, 1, 0.5], "eixo": [1, 0, 0]},
]}

ANG = np.radians(10)
ESTIMADAS = [
    # o plano z = 0,003 escrito com a normal para BAIXO: -z + 0,003 = 0.
    # Virado para o lado do GT: z - 0,003 = 0, d = -3 mm.
    {"tipo": "plano", "normal": [0, 0, -1], "d": 0.003},
    # "a": raio 5 mm maior (+5%), eixo inclinado 10°, centro 2 mm de lado,
    # 10 cm mais curto
    {"tipo": "cilindro", "raio": 0.105, "altura": 1.9,
     "centro": [0.002, 0, 1], "eixo": [np.sin(ANG), 0, np.cos(ANG)]},
    # "b": tudo certo, mas o eixo com o sinal trocado (não importa) e
    # PARALELO e deslocado 3 mm: erro angular 0, distância 3 mm
    {"tipo": "cilindro", "raio": 0.05, "altura": 1.0,
     "centro": [1, 1.003, 0.5], "eixo": [-1, 0, 0]},
    # longe de tudo: falso positivo
    {"tipo": "cilindro", "raio": 0.08, "altura": 1.0,
     "centro": [5, 5, 1], "eixo": [0, 0, 1]},
]


def test_erro_primitivas_de_cabeca():
    por_objeto, falsos = erro_primitivas(ESTIMADAS, GT_INVENTADO)

    piso = por_objeto["piso"]
    assert piso["encontrada"]
    assert piso["normal_graus"] == pytest.approx(0, abs=1e-6)
    assert piso["d_mm"] == pytest.approx(-3)

    a = por_objeto["a"]
    assert a["encontrada"]
    assert a["raio_mm"] == pytest.approx(5)
    assert a["raio_%"] == pytest.approx(5)
    assert a["eixo_graus"] == pytest.approx(10)
    assert a["dist_eixo_mm"] == pytest.approx(2)
    assert a["altura_mm"] == pytest.approx(-100)

    b = por_objeto["b"]
    assert b["encontrada"]
    assert b["raio_mm"] == pytest.approx(0, abs=1e-9)
    assert b["eixo_graus"] == pytest.approx(0, abs=1e-6)
    assert b["dist_eixo_mm"] == pytest.approx(3)

    assert len(falsos) == 1 and falsos[0]["centro"] == [5, 5, 1]


def test_erro_primitivas_nao_encontrada():
    # sem a estimada do "b" (e sem o falso positivo)
    por_objeto, falsos = erro_primitivas(ESTIMADAS[:2], GT_INVENTADO)
    assert por_objeto["b"] == {"tipo": "cilindro", "encontrada": False}
    assert falsos == []


def test_erro_primitivas_tipo_tem_que_bater():
    # um plano no lugar do "a" não serve para o "a"
    plano = {"tipo": "plano", "normal": [1, 0, 0], "d": 0.0}
    por_objeto, falsos = erro_primitivas([plano], GT_INVENTADO)
    assert not por_objeto["a"]["encontrada"]
    assert not por_objeto["piso"]["encontrada"]     # normal a 90° do piso
    assert len(falsos) == 1


def test_erro_primitivas_pelos_rotulos():
    # Associação pelo rótulo da maioria dos inliers. Dois cilindros pegaram
    # o "a" (o ajuste partiu o tubo em dois): fica o com mais pontos, e o
    # outro vira falso positivo.
    rotulos = np.array([1] * 10 + [1] * 4 + [2] * 6)
    nuvem = Nuvem(pontos=np.zeros((20, 3)), rotulos=rotulos)
    grande = {**ESTIMADAS[1], "_inliers": np.arange(0, 10)}
    pequeno = {**ESTIMADAS[1], "raio": 0.2, "_inliers": np.arange(10, 14)}
    b = {**ESTIMADAS[2], "_inliers": np.arange(14, 20)}
    por_objeto, falsos = erro_primitivas([pequeno, b, grande], GT_INVENTADO,
                                         nuvem)
    assert por_objeto["a"]["raio_mm"] == pytest.approx(5)    # o grande
    assert por_objeto["a"]["pontos"] == 10
    assert por_objeto["b"]["pontos"] == 6
    assert not por_objeto["piso"]["encontrada"]
    assert len(falsos) == 1 and falsos[0]["raio"] == 0.2
    assert "_inliers" not in falsos[0] and falsos[0]["pontos"] == 4
