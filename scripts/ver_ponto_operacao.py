"""
Mostra em 3D o pipeline no ponto de operação, com as primitivas desenhadas
por cima da nuvem.

Rodar (com o venv ativo):
    python scripts/gerar_teste.py              (uma vez, se data/teste/ não existir)
    python scripts/ver_ponto_operacao.py                     # tubos, voxel 4 cm, normais 1,5x
    python scripts/ver_ponto_operacao.py galho_alt15
    python scripts/ver_ponto_operacao.py --voxel 1 --fator 3 # o pipeline antigo, para comparar
    python scripts/ver_ponto_operacao.py --sem-bruta         # sem a nuvem bruta ao lado
    python scripts/ver_ponto_operacao.py --normais           # desenha as normais (tecla N)

O que aparece na janela:
  - à esquerda, a nuvem BRUTA em cinza (deslocada em X), para comparar a
    densidade;
  - no lugar, a nuvem FILTRADA (voxel -> outliers -> normais), colorida
    por objeto (as cores do GT);
  - em VERMELHO, as primitivas ESTIMADAS pelo ajuste (wireframe);
  - em PRETO, as primitivas do GT (wireframe), para ver o encaixe.

Ordem e regra das normais: as da proposta para a reunião (voxel -> outliers,
raio das normais = max(fator x voxel, 2 cm)).

Teclas do Open3D: arrastar gira, roda dá zoom, +/- mudam o tamanho dos
pontos, N mostra as normais, Q fecha.
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

from percepcao.avaliacao import erro_primitivas
from percepcao.etapas.filtros import reduzir_voxel, remover_outliers
from percepcao.etapas.normais import estimar_normais
from percepcao.etapas.primitivas import ajustar
from percepcao.nuvem import Nuvem, carregar_gt

RAIZ = Path(__file__).resolve().parent.parent
TESTE = RAIZ / "data" / "teste"
RAIO_NORMAIS_MIN = 0.02

# As mesmas cores do rodar_pipeline.py e dos gráficos
CORES = {"piso": "#2a78d6", "pilar": "#eb6834", "tubo_piso": "#1baf7a",
         "tubo_elevado": "#eda100", "galho": "#eb6834"}
COR_OUTRO = "#3d3d3a"
COR_BRUTA = [0.7, 0.7, 0.7]
COR_ESTIMADA = [0.85, 0.1, 0.1]     # vermelho
COR_GT = [0.0, 0.0, 0.0]            # preto


def rgb(hexa):
    return [int(hexa[i:i + 2], 16) / 255 for i in (1, 3, 5)]


# Matriz de rotação que leva o eixo z até o vetor "eixo" (fórmula de
# Rodrigues). O cilindro do Open3D nasce em pé, ao longo de z, centrado na
# origem; basta girar e transladar para o lugar da primitiva.
def girar_z_para(eixo):
    z = np.array([0.0, 0.0, 1.0])
    a = np.asarray(eixo, dtype=float)
    a = a / np.linalg.norm(a)
    v = np.cross(z, a)
    c = float(z @ a)
    if c < -0.999999:                       # eixo para baixo: meia volta em x
        return np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


# Um cilindro (no formato do GT) como wireframe
def cilindro_wireframe(pr, cor):
    malha = o3d.geometry.TriangleMesh.create_cylinder(
        radius=pr["raio"], height=pr["altura"], resolution=32, split=4)
    malha.rotate(girar_z_para(pr["eixo"]), center=(0, 0, 0))
    malha.translate(pr["centro"])
    linhas = o3d.geometry.LineSet.create_from_triangle_mesh(malha)
    linhas.paint_uniform_color(cor)
    return linhas


# Um plano como uma grade quadrada, do tamanho dos pontos do piso. O plano é
# infinito; desenhamos só o pedaço onde há pontos. "centro" é o meio dos
# pontos do objeto, projetado no plano.
def plano_grade(pr, centro, lado, cor, divisoes=10):
    n = np.asarray(pr["normal"], dtype=float)
    centro = centro - (n @ centro + pr["d"]) * n     # projeta no plano
    ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    t = np.linspace(-lado / 2, lado / 2, divisoes + 1)
    pontos, linhas = [], []
    for s in t:
        for a, b in ((u, w), (w, u)):              # linhas nas duas direções
            pontos += [centro + s * a - lado / 2 * b, centro + s * a + lado / 2 * b]
            linhas.append([len(pontos) - 2, len(pontos) - 1])
    ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.array(pontos)),
                              o3d.utility.Vector2iVector(np.array(linhas)))
    ls.paint_uniform_color(cor)
    return ls


def desenhar_primitivas(primitivas, nuvem, cor):
    geos = []
    for pr in primitivas:
        if pr["tipo"] == "cilindro":
            geos.append(cilindro_wireframe(pr, cor))
        elif pr["tipo"] == "plano":
            # o pedaço do plano onde a nuvem está
            minimo, maximo = nuvem.pontos.min(0), nuvem.pontos.max(0)
            lado = float(np.max(maximo - minimo))
            geos.append(plano_grade(pr, (minimo + maximo) / 2, lado, cor))
    return geos


def imprimir_erros(estimadas, gt, nuvem):
    por_objeto, falsos = erro_primitivas(estimadas, gt, nuvem)
    print("\nErro contra o GT (estimado - GT):")
    for nome, e in por_objeto.items():
        if not e["encontrada"]:
            print(f"  {nome:13s} NÃO ENCONTRADO")
        elif e["tipo"] == "cilindro":
            print(f"  {nome:13s} raio {e['raio_mm']:+6.2f} mm ({e['raio_%']:+5.2f}%), "
                  f"eixo {e['eixo_graus']:5.2f}°, "
                  f"dist. entre eixos {e['dist_eixo_mm']:5.2f} mm")
        else:
            print(f"  {nome:13s} normal {e['normal_graus']:5.2f}°, "
                  f"d {e['d_mm']:+6.2f} mm")
    print(f"  falsos positivos: {len(falsos)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pipeline no ponto de operação, "
                                 "em 3D, com as primitivas desenhadas.")
    ap.add_argument("nuvem", nargs="?", default="tubos_3vistas",
                    help="nome em data/teste/ (tubos_3vistas, galho_alt15...)")
    ap.add_argument("--voxel", type=float, default=4.0, help="voxel em cm (padrão 4)")
    ap.add_argument("--fator", type=float, default=1.5,
                    help="raio das normais = max(fator x voxel, 2 cm) (padrão 1,5)")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--sem-bruta", action="store_true",
                    help="não mostra a nuvem bruta ao lado")
    ap.add_argument("--normais", action="store_true", help="liga as normais")
    args = ap.parse_args()

    cena = args.nuvem.split("_")[0]
    gt = carregar_gt(TESTE / f"{cena}_gt.json")
    nomes = {pr["id_pybullet"]: pr["nome"] for pr in gt["primitivas"]}
    bruta = Nuvem.carregar(TESTE / f"{args.nuvem}.ply")

    voxel = args.voxel / 100
    raio_normais = max(args.fator * voxel, RAIO_NORMAIS_MIN)
    print(f"{args.nuvem}: voxel {args.voxel:g} cm, normais {raio_normais * 100:g} cm")

    nuvem = reduzir_voxel(bruta, tamanho=voxel)
    nuvem = remover_outliers(nuvem)
    nuvem = estimar_normais(nuvem, raio=raio_normais)
    estimadas = ajustar(nuvem, semente=args.semente)
    print(f"  {len(bruta)} pontos -> {len(nuvem)} "
          f"({100 * len(nuvem) / len(bruta):.1f}%), "
          f"{len(estimadas)} primitivas ajustadas")
    imprimir_erros(estimadas, gt, nuvem)

    # --- a cena 3D ---------------------------------------------------------
    filtrada = nuvem.para_o3d()
    cores = np.array([rgb(COR_OUTRO)] * len(nuvem))
    for i, nome in nomes.items():
        cores[nuvem.rotulos == i] = rgb(CORES.get(nome, COR_OUTRO))
    filtrada.colors = o3d.utility.Vector3dVector(cores)
    if not args.normais:
        filtrada.normals = o3d.utility.Vector3dVector()   # sem as setinhas

    geometrias = [filtrada]
    geometrias += desenhar_primitivas(estimadas, nuvem, COR_ESTIMADA)
    geometrias += desenhar_primitivas(gt["primitivas"], nuvem, COR_GT)

    if not args.sem_bruta:
        b = bruta.para_o3d()
        b.paint_uniform_color(COR_BRUTA)
        largura = float(np.ptp(bruta.pontos[:, 0]))
        b.translate([-1.2 * largura, 0, 0])
        geometrias.append(b)

    print("\nVermelho = estimado, preto = GT. Arraste para girar, Q fecha.")
    o3d.visualization.draw_geometries(
        geometrias, window_name=f"{args.nuvem} | voxel {args.voxel:g} cm",
        point_show_normal=args.normais)
