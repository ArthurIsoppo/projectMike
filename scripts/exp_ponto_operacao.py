"""
Ponto de operação do pipeline: o maior voxel (menos pontos, mais rápido)
em que o ajuste de primitivas ainda acerta todos os cilindros.

Rodar (com o venv ativo):
    python scripts/gerar_teste.py          (uma vez, se data/teste/ não existir)
    python scripts/exp_ponto_operacao.py   (uns 5 minutos)

Para cada cena, cada fator do raio das normais e cada voxel:
  1. voxel -> outliers -> normais, com raio das normais = max(fator x voxel,
     2 cm). A ordem voxel -> outliers foi a escolhida na Etapa 1 (mais
     rápida, come menos dos tubos finos). Essas etapas são determinísticas:
     rodam uma vez (com o rodar() medindo o tempo).
  2. o ajuste de primitivas com várias sementes (o RANSAC é aleatório) e o
     erro de cada primitiva contra o GT (avaliacao.erro_primitivas).

Critério de escolha (no PIOR caso das sementes, não na mediana):
  - todos os cilindros encontrados,
  - |erro de raio| < 5% em todos,
  - nenhum falso positivo. Não estava no plano, mas um cilindro fantasma
    é um tubo que não existe no modelo do robô.
O ponto de operação é o MAIOR voxel que passa.
A altura não entra: no galho, ela mede o trecho que a câmera não viu.

Por que comparar 2 fatores de normais? A pesquisa do limiar mostrou que,
com o fator 3x, o que derruba o ajuste nos voxels grandes é a NORMAL, e não a
falta de pontos. Com voxel de 5 cm, o raio das normais vira 15 cm, mais que
o diâmetro do tubo_elevado (10 cm): a vizinhança "vê" o tubo inteiro, a
normal entorta (~46°) e o RANSAC (tol_ang = 20°) deixa de achar o tubo. Com
1,5x, o mesmo tubo é encontrado até ~6 cm de voxel.

Salva em data/resultados/:
  ponto_operacao_rodadas.csv   uma linha por (cena, fator, voxel, semente)
  ponto_operacao_resumo.csv    uma linha por (cena, fator, voxel): mediana e
                               pior caso, e se passou no critério
  ponto_operacao_<cena>.png    erro de raio x pontos e tempo x pontos
"""
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # só salva os gráficos, não abre janela
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

from percepcao.avaliacao import erro_primitivas          # noqa: E402
from percepcao.nuvem import Nuvem, carregar_gt           # noqa: E402
from percepcao.pipeline import PIPELINE_PADRAO, rodar    # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
TESTE = RAIZ / "data" / "teste"
SAIDA = RAIZ / "data" / "resultados"

# 4, 6 e 7 cm além dos do plano: é ali que fica a fronteira
VOXELS_CM = [0.5, 1, 2, 3, 4, 5, 6, 7, 8]
# raio das normais = max(fator x voxel, RAIO_NORMAIS_MIN)
FATORES_NORMAIS = [3.0, 1.5]
RAIO_NORMAIS_MIN = 0.02
SEMENTES = range(5)
LIMITE_RAIO_PCT = 5.0
# repetições do cronômetro no pré-processamento (o ajuste roda 1 vez medida
# por semente, mais o aquecimento do rodar())
REPETICOES_TEMPO = 3

CENAS = [("tubos_3vistas", "tubos_gt.json"), ("galho_alt15", "galho_gt.json")]

# As mesmas cores e marcadores fixos por objeto do exp_voxel_normais.py
CORES = {"piso": "#2a78d6", "pilar": "#eb6834",
         "tubo_piso": "#1baf7a", "tubo_elevado": "#eda100", "galho": "#eb6834"}
MARCAS = {"piso": "o", "pilar": "s", "tubo_piso": "^", "tubo_elevado": "D",
          "galho": "s"}
# Cores das etapas no gráfico de tempo (cinzas, para não confundir com os
# objetos; o total em preto)
CORES_ETAPAS = {"voxel": "#b4b4b0", "outliers": "#8c8c88",
                "normais": "#5f5f5b", "primitivas": "#2a78d6"}

ETAPAS = {e.nome: e for e in PIPELINE_PADRAO}


def pre_processamento(voxel, raio_normais):
    return [replace(ETAPAS["voxel"], parametros={"tamanho": voxel}),
            ETAPAS["outliers"],
            replace(ETAPAS["normais"], parametros={"raio": raio_normais})]


# ---------------------------------------------------------------------------
# 1. Um voxel: pré-processa uma vez e ajusta com cada semente
#
# Devolve uma linha por semente, com:
#   pontos, pontos de cada objeto e quantos o outliers jogou fora;
#   o tempo de cada etapa (ms, média do rodar());
#   para cada primitiva do GT: encontrada?, e os erros;
#   os falsos positivos (quantos e os raios, para ver o que são).
# ---------------------------------------------------------------------------
def rodar_voxel(bruta, gt, cena, fator, voxel_cm):
    voxel = voxel_cm / 100
    raio_normais = max(fator * voxel, RAIO_NORMAIS_MIN)
    final, _, rel = rodar(bruta, pre_processamento(voxel, raio_normais),
                          repeticoes=REPETICOES_TEMPO)
    etapa = {r["etapa"]: r for r in rel}
    apos_voxel = etapa["voxel"]["por_objeto"]
    contagem = final.contagem()

    linhas = []
    for s in SEMENTES:
        primitivas = replace(ETAPAS["primitivas"], ligada=True,
                             parametros={"semente": s})
        _, prims, rel_aj = rodar(final, [primitivas], repeticoes=1)
        por_objeto, falsos = erro_primitivas(prims, gt, final)

        linha = {"cena": cena, "fator_normais": fator, "voxel_cm": voxel_cm,
                 "raio_normais_cm": round(100 * raio_normais, 2),
                 "semente": s, "pontos": len(final),
                 **{f"tempo_{n}_ms": etapa[n]["tempo_ms"]
                    for n in ["voxel", "outliers", "normais"]},
                 "tempo_primitivas_ms": rel_aj[0]["tempo_ms"],
                 "falsos_positivos": len(falsos),
                 "fp_raios_mm": " ".join(f"{1000 * f['raio']:.0f}"
                                         for f in falsos
                                         if f["tipo"] == "cilindro")}
        linha["tempo_total_ms"] = sum(linha[f"tempo_{n}_ms"] for n in
                                      ["voxel", "outliers", "normais",
                                       "primitivas"])
        for g in gt["primitivas"]:
            nome, r = g["nome"], por_objeto[g["nome"]]
            linha[f"{nome}_pontos"] = contagem.get(g["id_pybullet"], 0)
            linha[f"{nome}_perdidos_outliers"] = (
                apos_voxel.get(g["id_pybullet"], 0)
                - contagem.get(g["id_pybullet"], 0))
            linha[f"{nome}_encontrada"] = r["encontrada"]
            campos = (["raio_mm", "raio_%", "eixo_graus", "dist_eixo_mm",
                       "altura_mm"] if g["tipo"] == "cilindro"
                      else ["normal_graus", "d_mm"])
            for c in campos:
                linha[f"{nome}_{c}"] = r.get(c)
        linhas.append(linha)
    return linhas


# ---------------------------------------------------------------------------
# 2. Resumo de um voxel: mediana e pior caso das sementes
#
# "Pior" do erro de raio = o de maior módulo, guardando o sinal (negativo =
# o raio saiu menor, que é o achatamento do voxel). Se o cilindro não foi
# encontrado em alguma semente, o pior caso é "não encontrado" (NaN no
# erro, e a contagem em nao_encontrada).
# ---------------------------------------------------------------------------
def pior_com_sinal(valores):
    return max(valores, key=abs) if valores else float("nan")


def resumir(linhas, gt):
    cilindros = [g["nome"] for g in gt["primitivas"] if g["tipo"] == "cilindro"]
    planos = [g["nome"] for g in gt["primitivas"] if g["tipo"] == "plano"]
    l0 = linhas[0]
    res = {k: l0[k] for k in ["cena", "fator_normais", "voxel_cm",
                              "raio_normais_cm", "pontos"]}
    for n in ["voxel", "outliers", "normais", "primitivas", "total"]:
        res[f"tempo_{n}_ms"] = float(np.median([l[f"tempo_{n}_ms"]
                                                for l in linhas]))
    res["falsos_positivos_max"] = max(l["falsos_positivos"] for l in linhas)

    passou = res["falsos_positivos_max"] == 0
    for c in cilindros:
        achadas = [l for l in linhas if l[f"{c}_encontrada"]]
        res[f"{c}_pontos"] = l0[f"{c}_pontos"]
        res[f"{c}_perdidos_outliers"] = l0[f"{c}_perdidos_outliers"]
        res[f"{c}_nao_encontrada"] = len(linhas) - len(achadas)
        raios = [l[f"{c}_raio_%"] for l in achadas]
        res[f"{c}_raio_%_mediana"] = (float(np.median(raios)) if raios
                                      else float("nan"))
        res[f"{c}_raio_%_pior"] = pior_com_sinal(raios)
        for e in ["eixo_graus", "dist_eixo_mm"]:
            res[f"{c}_{e}_pior"] = max((l[f"{c}_{e}"] for l in achadas),
                                       default=float("nan"))
        if res[f"{c}_nao_encontrada"] > 0 or \
                abs(res[f"{c}_raio_%_pior"]) >= LIMITE_RAIO_PCT:
            passou = False
    for p in planos:
        achados = [l for l in linhas if l[f"{p}_encontrada"]]
        res[f"{p}_nao_encontrada"] = len(linhas) - len(achados)
        res[f"{p}_normal_graus_pior"] = max(
            (l[f"{p}_normal_graus"] for l in achados), default=float("nan"))
    res["passou"] = passou
    return res


# O ponto de operação: o MAIOR voxel que passa. Avisa se algum voxel
# MENOR que ele não passou (o comportamento não seria "monótono", e o ponto
# escolhido ficaria entre dois que falham, o que pede cuidado).
def escolher(resumos):
    passaram = [r for r in resumos if r["passou"]]
    if not passaram:
        return None, []
    escolhido = max(passaram, key=lambda r: r["voxel_cm"])
    buracos = [r["voxel_cm"] for r in resumos
               if not r["passou"] and r["voxel_cm"] < escolhido["voxel_cm"]]
    return escolhido, buracos


# Qual objeto limita: no primeiro voxel acima do escolhido, quem falhou
def limitante(resumos, escolhido, cilindros):
    acima = sorted((r for r in resumos
                    if r["voxel_cm"] > escolhido["voxel_cm"]),
                   key=lambda r: r["voxel_cm"])
    if not acima:
        return "nenhum (o maior voxel testado passou)"
    r = acima[0]
    motivos = []
    for c in cilindros:
        if r[f"{c}_nao_encontrada"]:
            motivos.append(f"{c} não encontrado em "
                           f"{r[f'{c}_nao_encontrada']}/{len(SEMENTES)}")
        elif abs(r[f"{c}_raio_%_pior"]) >= LIMITE_RAIO_PCT:
            motivos.append(f"{c} com erro de raio de "
                           f"{r[f'{c}_raio_%_pior']:+.1f}%")
    if r["falsos_positivos_max"]:
        motivos.append(f"{r['falsos_positivos_max']} falso(s) positivo(s)")
    return f"em {r['voxel_cm']:g} cm: " + "; ".join(motivos)


# ---------------------------------------------------------------------------
# 3. Gráficos de uma cena: uma linha de painéis por fator das normais
#
#   esquerda: |erro de raio| no pior caso x pontos, uma linha por cilindro,
#             com a linha dos 5%. Não encontrado = "x" no topo do gráfico.
#   direita:  tempo de cada etapa e o total x pontos.
#   O ponto escolhido fica destacado (círculo e linha vertical).
# O eixo x é o número de pontos (escala log), como pede o plano; o voxel
# de cada ponto aparece escrito ao lado.
# ---------------------------------------------------------------------------
def estilo(ax, titulo, xlabel, ylabel):
    ax.set_title(titulo, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e6e6e3", linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)


def grafico(cena, resumos_por_fator, cilindros):
    fatores = list(resumos_por_fator)
    fig, eixos = plt.subplots(len(fatores), 2,
                              figsize=(12, 4.6 * len(fatores)), squeeze=False)
    teto = 2 * LIMITE_RAIO_PCT          # topo do gráfico de erro

    for (ax_e, ax_t), fator in zip(eixos, fatores):
        resumos = sorted(resumos_por_fator[fator], key=lambda r: r["pontos"])
        escolhido, _ = escolher(resumos)
        x = [r["pontos"] for r in resumos]

        for c in cilindros:
            y = [abs(r[f"{c}_raio_%_pior"]) if not r[f"{c}_nao_encontrada"]
                 else np.nan for r in resumos]
            ax_e.plot(x, y, color=CORES[c], marker=MARCAS[c], markersize=7,
                      linewidth=2, label=c)
            # "Não encontrado" fica como um x no topo, um pouco mais baixo
            # para cada cilindro, para os x não se taparem
            perdidos = [xi for xi, r in zip(x, resumos)
                        if r[f"{c}_nao_encontrada"]]
            altura_x = teto * (0.95 - 0.05 * cilindros.index(c))
            ax_e.scatter(perdidos, [altura_x] * len(perdidos), marker="x",
                         s=60, color=CORES[c], linewidths=2)
        ax_e.scatter([], [], marker="x", color="#3d3d3a", linewidths=2,
                     label="não encontrado")       # só para a legenda
        ax_e.axhline(LIMITE_RAIO_PCT, color="#c0392b", linestyle="--",
                     linewidth=1.2)
        ax_e.text(x[-1], LIMITE_RAIO_PCT, "limite de 5%", color="#c0392b",
                  fontsize=8, va="bottom", ha="right")
        ax_e.set_ylim(0, teto)

        for n, cor in CORES_ETAPAS.items():
            ax_t.plot(x, [r[f"tempo_{n}_ms"] for r in resumos], color=cor,
                      marker="o", markersize=4, linewidth=1.5, label=n)
        ax_t.plot(x, [r["tempo_total_ms"] for r in resumos], color="#1f1f1d",
                  marker="o", markersize=6, linewidth=2.2, label="total")
        ax_t.set_yscale("log")

        for ax in (ax_e, ax_t):
            ax.set_xscale("log")
            ax.set_xlim(min(x) / 1.3, max(x) * 1.3)
            if escolhido is not None:
                ax.axvline(escolhido["pontos"], color="#3d3d3a",
                           linestyle=":", linewidth=1.2)
            # Eixo de cima: o voxel de cada ponto (o de baixo é o número de
            # pontos). twiny cria um eixo x novo que divide o mesmo y.
            topo = ax.twiny()
            topo.set_xscale("log")
            topo.set_xlim(ax.get_xlim())
            topo.set_xticks(x)
            topo.set_xticklabels([f"{r['voxel_cm']:g}" for r in resumos],
                                 fontsize=7, color="#77776f")
            topo.minorticks_off()
            topo.set_xlabel("voxel (cm)", fontsize=8, color="#77776f")
            for lado in ["right"]:
                topo.spines[lado].set_visible(False)
        if escolhido is not None:
            for c in cilindros:
                ax_e.scatter([escolhido["pontos"]],
                             [abs(escolhido[f"{c}_raio_%_pior"])], s=220,
                             facecolors="none", edgecolors="#1f1f1d",
                             linewidths=1.5, zorder=5)
            ax_t.scatter([escolhido["pontos"]], [escolhido["tempo_total_ms"]],
                         s=220, facecolors="none", edgecolors="#1f1f1d",
                         linewidths=1.5, zorder=5)
            sufixo = (f"escolhido: voxel {escolhido['voxel_cm']:g} cm, "
                      f"{escolhido['pontos']} pontos")
        else:
            sufixo = "nenhum voxel passou"

        estilo(ax_e, f"Erro de raio, pior de {len(SEMENTES)} sementes "
                     f"(normais {fator:g}x o voxel)\n{sufixo}",
               "pontos depois do pipeline (escala log)", "|erro de raio| (%)")
        estilo(ax_t, f"Tempo por etapa (normais {fator:g}x o voxel)\n"
                     f"{sufixo}",
               "pontos depois do pipeline (escala log)",
               "tempo (ms, escala log)")
        ax_e.legend(frameon=False, fontsize=9, loc="upper right")
        ax_t.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle(cena, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    caminho = SAIDA / f"ponto_operacao_{cena}.png"
    fig.savefig(caminho, dpi=130)
    plt.close(fig)
    return caminho


def salvar_csv(linhas, nome):
    campos = []
    for l in linhas:                    # as cenas têm objetos diferentes
        campos += [k for k in l if k not in campos]
    with open(SAIDA / nome, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


def imprimir(cena, fator, resumos, cilindros):
    print(f"\n{cena}, normais = max({fator:g} x voxel, "
          f"{100 * RAIO_NORMAIS_MIN:g} cm)")
    cab = "".join(f"{c[:12]:>16s}" for c in cilindros)
    print(f"{'voxel':>6s} {'normais':>7s} {'pontos':>7s}{cab} {'FP':>3s} "
          f"{'tempo':>8s} passou")
    for r in resumos:
        cel = ""
        for c in cilindros:
            nf = r[f"{c}_nao_encontrada"]
            cel += (f"{'não achou ' + str(nf) + '/' + str(len(SEMENTES)):>16s}"
                    if nf else f"{r[f'{c}_raio_%_pior']:+15.2f}%")
        print(f"{r['voxel_cm']:4g}cm {r['raio_normais_cm']:5.1f}cm "
              f"{r['pontos']:7d}{cel} {r['falsos_positivos_max']:3d} "
              f"{r['tempo_total_ms']:6.0f}ms {'sim' if r['passou'] else 'não'}")
    escolhido, buracos = escolher(resumos)
    if escolhido is None:
        print("  -> nenhum voxel passou no critério")
        return
    print(f"  -> ponto de operação: voxel {escolhido['voxel_cm']:g} cm, "
          f"normais {escolhido['raio_normais_cm']:g} cm, "
          f"{escolhido['pontos']} pontos, "
          f"{escolhido['tempo_total_ms']:.0f} ms")
    print(f"     limitado por: {limitante(resumos, escolhido, cilindros)}")
    if buracos:
        print(f"     atenção: voxels menores que falharam: {buracos}")


if __name__ == "__main__":
    SAIDA.mkdir(parents=True, exist_ok=True)
    print("(o erro de raio é o PIOR caso das sementes, com sinal: negativo "
          "= raio menor que o GT)")
    rodadas, resumos = [], []
    for cena, arq_gt in CENAS:
        gt = carregar_gt(TESTE / arq_gt)
        bruta = Nuvem.carregar(TESTE / f"{cena}.ply")
        cilindros = [g["nome"] for g in gt["primitivas"]
                     if g["tipo"] == "cilindro"]
        por_fator = {}
        for fator in FATORES_NORMAIS:
            por_fator[fator] = []
            for v in VOXELS_CM:
                linhas = rodar_voxel(bruta, gt, cena, fator, v)
                rodadas += linhas
                por_fator[fator].append(resumir(linhas, gt))
            imprimir(cena, fator, por_fator[fator], cilindros)
            resumos += por_fator[fator]
        print(f"  gráfico: {grafico(cena, por_fator, cilindros)}")

    salvar_csv(rodadas, "ponto_operacao_rodadas.csv")
    salvar_csv(resumos, "ponto_operacao_resumo.csv")
    print(f"\nResultados em {SAIDA}")
