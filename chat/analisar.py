#!/usr/bin/env python3
"""Análise de série por vídeo – versão 2.

O que mudou em relação à v1 (e por quê):
  * Modelo de pose "heavy" (o mais preciso do MediaPipe) quando disponível; cai para o lite se faltar.
  * Escolha do lado pela profundidade (o lado mais perto da câmera), não só pela "visibilidade".
  * Limpeza do sinal: filtro de Hampel (tira saltos do esqueleto) + Butterworth passa-baixa
    de fase zero (padrão em biomecânica; Winter, 2009), no lugar da média móvel que achatava o fundo.
  * Contagem por picos com proeminência (scipy.find_peaks), no lugar de limiares fixos:
    aguenta repetição parcial, pausa em pé e vídeo curto. Repetições parciais são marcadas.
  * Fases: excêntrica, pausa no fundo e concêntrica, com velocidade angular média da concêntrica
    e perda de velocidade ao longo da série (indicador de fadiga, como no treino por velocidade).
  * Detecta a vista da câmera (perfil / oblíqua / frente) e avisa quando o ângulo 2D não é confiável;
    nesse caso usa também o ângulo 3D estimado pelo modelo.
  * Checagens por exercício (tronco, profundidade, calcanhar, joelho à frente do pé, alinhamento do
    corpo na flexão, roubo na rosca, trajetória da mão no terra/stiff).
  * Saídas extras: CSV quadro a quadro (como a exportação para planilha do PlaybackLab), imagem
    comparando o fundo da 1ª e da última repetição, vídeo em câmera lenta opcional, comparação
    com uma análise anterior do mesmo aluno.
  * Lê o vídeo duas vezes em vez de guardar todos os quadros na memória (vídeos longos não travam).

Uso:
  python3 analisar.py VIDEO --exercicio agacha|rosca|flexao|stiff [--aluno NOME] [--lado esquerdo|direito]
                       [--saida PASTA] [--lento 0.5] [--comparar PASTA_ANTERIOR] [--sem-video]
Saídas em PASTA: resumo.txt, dados.json, quadros.csv, grafico.png, fundo_1_vs_ultima.jpg,
                 video_anotado.mp4 (e video_lento.mp4 com --lento)
"""
import argparse, csv, json, math, subprocess, sys, shutil
from datetime import date
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visual

AQUI = Path(__file__).resolve().parent
REPO = 'https://github.com/hugotakeshiro/analise-movimento'
MAX_SEG = 180
LADO_MAX = 960          # maior lado do quadro processado
FC_HZ = 4.0             # corte do filtro passa-baixa (Hz); testado em sinais sintéticos com ruído e saltos

# Índices do MediaPipe Pose (33 pontos)
OMB, COT, PUN, QUA, JOE, TOR, CALC, PE = (11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)
OSSOS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]


def tri(a, b, c):
    return [[a[0], b[0], c[0]], [a[1], b[1], c[1]]]


EXERCICIOS = {
    'agacha': dict(nome='Agachamento', junta='joelho', pts=tri(QUA, JOE, TOR), flexa='descida', estende='subida', trilha=OMB),
    'rosca':  dict(nome='Rosca de bíceps', junta='cotovelo', pts=tri(OMB, COT, PUN), flexa='subida', estende='descida', trilha=PUN),
    'flexao': dict(nome='Flexão de braço', junta='cotovelo', pts=tri(OMB, COT, PUN), flexa='descida', estende='subida', trilha=OMB),
    'remada': dict(nome='Remada curvada', junta='cotovelo', pts=tri(OMB, COT, PUN), flexa='subida', estende='descida', trilha=PUN),
    'stiff':  dict(nome='Levantamento terra / stiff', junta='quadril', pts=tri(OMB, QUA, JOE), flexa='descida', estende='subida', trilha=PUN),
}


# ----------------------------------------------------------------------------- utilidades
def fmt(n, d=0):
    if n is None or (isinstance(n, float) and math.isnan(n)):
        return '–'
    s = f'{n:,.{d}f}'
    return s.replace(',', 'X').replace('.', ',').replace('X', '.')


def media(a):
    a = [x for x in a if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(a) / len(a) if a else None


def r1(n):
    return None if n is None or (isinstance(n, float) and math.isnan(n)) else round(float(n), 1)


def ang2d(P, i, j, k):
    """Ângulo interno em j (graus) a partir de pontos em pixels; P: array (33,2)."""
    v1, v2 = P[i] - P[j], P[k] - P[j]
    d = np.linalg.norm(v1) * np.linalg.norm(v2)
    if d < 1e-6:
        return np.nan
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / d, -1, 1))))


def inclin_vertical(P, a, b):
    """Inclinação do segmento a->b em relação à vertical (0 = em pé)."""
    dx, dy = P[a][0] - P[b][0], P[b][1] - P[a][1]
    return math.degrees(math.atan2(abs(dx), abs(dy) + 1e-9))


# ----------------------------------------------------------------------------- modelo
def achar_modelo():
    for nome in ('pose_landmarker_heavy.task', 'pose_landmarker_full.task'):
        for pasta in (AQUI, AQUI.parent, AQUI.parent / 'models', Path.home() / '.cache' / 'analise-movimento'):
            if (pasta / nome).exists():
                return pasta / nome, nome.split('_')[2].split('.')[0]
    # tenta baixar o heavy do repositório do Hugo (git funciona mesmo quando downloads diretos são bloqueados)
    cache = Path.home() / '.cache' / 'analise-movimento'
    try:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cache / 'repo'
        if not tmp.exists():
            subprocess.run(['git', 'clone', '-q', '--depth', '1', '--filter=blob:none', '--no-checkout', REPO, str(tmp)],
                           check=True, timeout=300, env={'GIT_LFS_SKIP_SMUDGE': '1', 'PATH': '/usr/bin:/bin:/usr/local/bin'})
        alvo = 'models/pose_landmarker_heavy.task'
        if subprocess.run(['git', '-C', str(tmp), 'checkout', '-q', 'HEAD', '--', alvo], timeout=300).returncode:
            subprocess.run(['git', '-C', str(tmp), 'fetch', '-q', '--depth', '1', 'origin', 'v2-analise'], check=True, timeout=300)
            subprocess.run(['git', '-C', str(tmp), 'checkout', '-q', 'FETCH_HEAD', '--', alvo], check=True, timeout=300)
        shutil.copy(tmp / 'models' / 'pose_landmarker_heavy.task', cache / 'pose_landmarker_heavy.task')
        return cache / 'pose_landmarker_heavy.task', 'heavy'
    except Exception:
        pass
    for pasta in (AQUI, AQUI.parent):
        if (pasta / 'pose_landmarker_lite.task').exists():
            return pasta / 'pose_landmarker_lite.task', 'lite'
    sys.exit('Modelo de pose não encontrado.')


# ----------------------------------------------------------------------------- passo 1: pose
def detectar(video):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    modelo, tipo = achar_modelo()
    opts = vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(modelo)), running_mode=vision.RunningMode.VIDEO,
        num_poses=3, min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.6)
    det = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit('Não consegui abrir o vídeo.')
    fps_meta = cap.get(cv2.CAP_PROP_FPS) or 30
    T, C = [], []
    W = H = None
    ult_ms = -1
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if not ms or ms <= ult_ms:                       # alguns vídeos de celular não trazem tempo confiável
            ms = (ult_ms + 1000 / fps_meta) if ult_ms >= 0 else 0.0
        if ms / 1000 > MAX_SEG:
            break
        ult_ms = ms
        h, w = img.shape[:2]
        esc = min(1, LADO_MAX / max(w, h))
        if esc < 1:
            img = cv2.resize(img, (round(w * esc) // 2 * 2, round(h * esc) // 2 * 2), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), int(ms))
        T.append(ms / 1000)
        cands = []
        for k, lm in enumerate(r.pose_landmarks or []):
            p2 = np.array([(p.x * W, p.y * H) for p in lm], float)
            wl = r.pose_world_landmarks[k] if r.pose_world_landmarks and k < len(r.pose_world_landmarks) else None
            cands.append(dict(p2=p2, vis=np.array([p.visibility if p.visibility is not None else 1.0 for p in lm], float),
                              z=np.array([p.z for p in lm], float),
                              p3=np.array([(p.x, p.y, p.z) for p in wl], float) if wl else np.full((33, 3), np.nan),
                              area=float(np.ptp(p2[:, 0]) * np.ptp(p2[:, 1])), c=p2[[11, 12, 23, 24]].mean(0)))
        C.append(cands)
        n += 1
    cap.release()
    det.close()
    if not T:
        sys.exit('O vídeo não tem quadros legíveis.')
    T = np.array(T)
    # academia costuma ter gente ao fundo: segue uma pessoa só. Começa pela maior pessoa do vídeo
    # e liga quadro a quadro pela proximidade (evita pular de pessoa no meio da série).
    n = len(T)
    P2, VIS = np.full((n, 33, 2), np.nan), np.zeros((n, 33))
    Z, P3 = np.full((n, 33), np.nan), np.full((n, 33, 3), np.nan)
    # monta trilhas (pessoa a pessoa, ligando pela proximidade) e fica com a de maior "área × tempo":
    # quem está fazendo a série fica grande e presente o vídeo todo; quem só passa perto da câmera, não
    trilhas = []          # cada uma: dict(ult=cand, ult_f=f, itens={f: i}, soma=area)
    for f, cs in enumerate(C):
        livres = set(range(len(cs)))
        for tr in sorted(trilhas, key=lambda x: -x['soma']):
            if f - tr['ult_f'] > int(1.5 * fps_meta) or not livres:
                continue
            lim = (0.12 + 0.03 * (f - tr['ult_f'] - 1)) * max(W, H)
            d = [(np.linalg.norm(cs[i]['c'] - tr['ult']['c']), i) for i in livres
                 if cs[i]['area'] > 0.4 * tr['ult']['area'] and cs[i]['area'] < 2.5 * tr['ult']['area']]
            d = [x for x in d if x[0] < lim]
            if d:
                i = min(d)[1]
                tr['itens'][f] = i; tr['ult'] = cs[i]; tr['ult_f'] = f; tr['soma'] += cs[i]['area']
                livres.discard(i)
        for i in livres:
            trilhas.append(dict(ult=cs[i], ult_f=f, itens={f: i}, soma=cs[i]['area']))
    if trilhas:
        escolha = max(trilhas, key=lambda x: x['soma'])['itens']
        for f, i in escolha.items():
            c = C[f][i]
            P2[f], VIS[f], Z[f], P3[f] = c['p2'], c['vis'], c['z'], c['p3']
    fps = (len(T) - 1) / (T[-1] - T[0]) if len(T) > 1 and T[-1] > T[0] else fps_meta
    return dict(t=T, p2=P2, vis=VIS, z=Z, p3=P3, npessoas=max((len(c) for c in C), default=0),
                W=W, H=H, fps=float(fps), modelo=tipo)


# ----------------------------------------------------------------------------- passo 2: sinal
def hampel(y, meia, nsig=3.0, minimo=8.0):
    y = y.copy()
    out = np.zeros(len(y), bool)
    for i in range(len(y)):
        if np.isnan(y[i]):
            continue
        w = y[max(0, i - meia): i + meia + 1]
        w = w[~np.isnan(w)]
        if len(w) < 3:
            continue
        med = np.median(w)
        lim = max(minimo, nsig * 1.4826 * np.median(np.abs(w - med)))
        if abs(y[i] - med) > lim:
            out[i] = True
    y[out] = np.nan
    return y, int(out.sum())


def preencher(y, max_buraco):
    y = y.copy()
    idx = np.where(~np.isnan(y))[0]
    if len(idx) < 2:
        return y
    i = 0
    while i < len(y):
        if np.isnan(y[i]):
            j = i
            while j < len(y) and np.isnan(y[j]):
                j += 1
            if i > 0 and j < len(y) and j - i <= max_buraco:
                y[i:j] = np.interp(np.arange(i, j), [i - 1, j], [y[i - 1], y[j]])
            i = j
        else:
            i += 1
    return y


def filtrar(y, fps, fc=FC_HZ):
    """Butterworth 2ª ordem, fase zero (filtfilt), aplicado em cada trecho contínuo."""
    from scipy.signal import butter, filtfilt, medfilt
    out = np.full_like(y, np.nan)
    fc = min(fc, 0.4 * fps)
    b, a = butter(2, fc / (fps / 2))
    ok = ~np.isnan(y)
    i = 0
    while i < len(y):
        if ok[i]:
            j = i
            while j < len(y) and ok[j]:
                j += 1
            seg = y[i:j]
            if len(seg) > 3 * max(len(a), len(b)) + 1:
                out[i:j] = filtfilt(b, a, seg)
            elif len(seg) >= 3:
                out[i:j] = medfilt(seg, 3)
            else:
                out[i:j] = seg
            i = j
        else:
            i += 1
    return out


def ancorar_pernas(D, janela_s=3.0, tol=0.15):
    """Na remada o quadril, o joelho e o tornozelo ficam praticamente parados. Quando a barra/anilha passa na
    frente deles, o modelo "puxa" esses pontos para cima da carga e o ângulo do tronco sai errado. Aqui, ponto
    das pernas que se afasta da mediana dos últimos segundos mais que 15% do comprimento do tronco é trocado
    pela mediana. Devolve quantos pontos foram corrigidos."""
    P, V, fps = D['p2'], D['vis'], D['fps']
    tronco = np.nanmedian(np.linalg.norm((P[:, 11] + P[:, 12]) / 2 - (P[:, 23] + P[:, 24]) / 2, axis=1))
    if not np.isfinite(tronco):
        return 0
    meia = int(janela_s * fps / 2)
    n, corr = len(P), 0
    for k in range(23, 33):
        orig = P[:, k].copy()
        for f in range(n):
            if not np.isfinite(orig[f]).all():
                continue
            w = orig[max(0, f - meia): f + meia + 1]
            w = w[np.isfinite(w).all(1)]
            if len(w) < 5:
                continue
            med = np.median(w, axis=0)
            if np.linalg.norm(orig[f] - med) > tol * tronco:
                P[f, k] = med
                V[f, k] = min(V[f, k], 0.5)
                corr += 1
    D['pernas_corrigidas'] = corr
    return corr


def escolher_lado(D, E, forcado=None):
    if forcado:
        return (0 if forcado == 'esquerdo' else 1), 'forçado'
    pts = E['pts']
    zs = [np.nanmean(D['z'][:, pts[s]]) for s in (0, 1)]
    vs = [np.nanmean(D['vis'][:, pts[s]]) for s in (0, 1)]
    # z menor = mais perto da câmera. Profundidade decide quando a diferença é clara; senão, visibilidade.
    if not any(np.isnan(zs)) and abs(zs[0] - zs[1]) > 0.05:
        return (0 if zs[0] < zs[1] else 1), 'profundidade'
    return (0 if vs[0] >= vs[1] else 1), 'visibilidade'


def vista_camera(D):
    """Razão largura dos ombros / comprimento do tronco na imagem. Pequena = perfil."""
    P = D['p2']
    larg = np.abs(P[:, 11, 0] - P[:, 12, 0])
    ombro = (P[:, 11] + P[:, 12]) / 2
    quad = (P[:, 23] + P[:, 24]) / 2
    tronco = np.linalg.norm(ombro - quad, axis=1)
    r = np.nanmedian(larg / np.where(tronco > 1, tronco, np.nan))
    if np.isnan(r):
        return None, 'desconhecida'
    return float(r), ('perfil' if r < 0.3 else 'oblíqua' if r < 0.6 else 'frente/costas')


def serie_angulo(D, E, lado, usar3d=False):
    i, j, k = E['pts'][lado]
    n = len(D['t'])
    a = np.full(n, np.nan)
    for f in range(n):
        if D['vis'][f, [i, j, k]].min() < 0.4:
            continue
        if usar3d:
            P = D['p3'][f]
            v1, v2 = P[i] - P[j], P[k] - P[j]
            d = np.linalg.norm(v1) * np.linalg.norm(v2)
            a[f] = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / d, -1, 1)))) if d > 1e-9 else np.nan
        else:
            a[f] = ang2d(D['p2'][f], i, j, k)
    return 180 - a          # flexão: 0 = estendido


# ----------------------------------------------------------------------------- passo 3: repetições
def achar_reps(t, y, fps):
    from scipy.signal import find_peaks
    ok = ~np.isnan(y)
    if ok.sum() < max(10, fps):
        return [], None
    v = y[ok]
    amp = np.percentile(v, 95) - np.percentile(v, 5)
    if amp < 15:
        return [], amp
    # buracos sem detecção: liga por reta (vales falsos partiam uma repetição em duas)
    idx = np.arange(len(y))
    yy = np.interp(idx, idx[ok], y[ok])
    picos, props = find_peaks(yy, prominence=max(12.0, 0.35 * amp), distance=max(1, int(0.5 * fps)))
    reps = []
    for n, p in enumerate(picos):
        janela = int(2.5 * fps)       # a repetição não começa muito antes do pico (evita juntar a preparação)
        lv0 = max(picos[n - 1] if n > 0 else 0, p - janela)
        rv1 = min(picos[n + 1] if n + 1 < len(picos) else len(y) - 1, p + janela)
        lv = lv0 + int(np.nanargmin(yy[lv0:p + 1]))
        rv = p + int(np.nanargmin(yy[p:rv1 + 1]))
        bl, br, top = yy[lv], yy[rv], yy[p]
        exl, exr = top - bl, top - br
        if exl < 8 or exr < 8:
            continue
        ini = lv + int(np.argmax(yy[lv:p + 1] > bl + 0.1 * exl))
        f_in = ini + int(np.argmax(yy[ini:p + 1] >= top - 0.05 * exl))
        f_out = p + int(np.argmax(yy[p:rv + 1] < top - 0.05 * exr)) - 1
        f_out = max(f_out, p)
        fim = p + int(np.argmax(yy[p:rv + 1] <= br + 0.1 * exr))
        if fim <= p:
            fim = rv
        vel = np.gradient(yy, t)
        reps.append(dict(i_ini=ini, i_pico=p, i_fin=f_in, i_fout=f_out, i_fim=fim,
                         ini=t[ini], pico=t[p], fim=t[fim], max=float(top), amp=float(min(exl, exr)),
                         t_flex=t[f_in] - t[ini], t_pausa=t[f_out] - t[f_in], t_ext=t[fim] - t[f_out],
                         vel_flex=float(np.mean(np.abs(vel[ini:f_in + 1]))) if f_in > ini else None,
                         vel_ext=float(np.mean(np.abs(vel[f_out:fim + 1]))) if fim > f_out else None))
    if reps:
        med = np.median([r['amp'] for r in reps])
        for r in reps:
            r['parcial'] = r['amp'] < 0.6 * med
        # parcial no começo ou no fim costuma ser ajeitar a posição ou sair do quadro, não repetição
        while reps and reps[-1]['parcial'] and len(reps) > 1:
            reps.pop()
        while reps and reps[0]['parcial'] and len(reps) > 1:
            reps.pop(0)
    return reps, amp


# ----------------------------------------------------------------------------- passo 4: checagens por exercício
def checagens(D, E, ex, lado, reps):
    P, vis = D['p2'], D['vis']
    s = lado
    q, j, tz, calc, pe, omb, cot, pun = QUA[s], JOE[s], TOR[s], CALC[s], PE[s], OMB[s], COT[s], PUN[s]
    canela = np.nanmedian(np.linalg.norm(P[:, j] - P[:, tz], axis=1))
    coxa = np.nanmedian(np.linalg.norm(P[:, q] - P[:, j], axis=1))
    for r in reps:
        f = r['i_pico']
        Pf = P[f]
        if ex == 'agacha':
            r['tronco'] = inclin_vertical(Pf, omb, q)
            r['profundidade'] = (Pf[q][1] - Pf[j][1]) / coxa * 100 if coxa > 1 else None   # >0: quadril abaixo do joelho
            frente = np.sign(Pf[pe][0] - Pf[calc][0]) or 1                                      # para onde o pé aponta
            r['joelho_frente_pe'] = (Pf[j][0] - Pf[pe][0]) * frente / canela * 100 if canela > 1 else None
            base = np.nanmedian(P[max(0, r['i_ini'] - 5): r['i_ini'] + 1, calc, 1])
            sub = base - np.nanmin(P[r['i_ini']: r['i_fim'] + 1, calc, 1])
            r['calcanhar'] = sub / canela * 100 if canela > 1 else None
        elif ex == 'stiff':
            r['tronco'] = inclin_vertical(Pf, omb, q)
            r['joelho_flex'] = 180 - ang2d(Pf, q, j, tz)
            meio_pe = (P[r['i_ini']: r['i_fim'] + 1, calc, 0] + P[r['i_ini']: r['i_fim'] + 1, pe, 0]) / 2
            desvio = np.abs(P[r['i_ini']: r['i_fim'] + 1, pun, 0] - meio_pe)
            r['mao_desvio'] = float(np.nanmax(desvio)) / canela * 100 if canela > 1 and np.isfinite(desvio).any() else None
        elif ex == 'flexao':
            a = ang2d(Pf, omb, q, tz)
            p0, p1 = Pf[omb], Pf[tz]
            x = Pf[q][0]
            yl = p0[1] + (p1[1] - p0[1]) * (x - p0[0]) / (p1[0] - p0[0] + 1e-9)
            r['quadril'] = (180 - a) * (1 if Pf[q][1] > yl else -1)    # >0 quadril caído, <0 quadril alto
        elif ex == 'remada':
            seg = range(r['i_ini'], r['i_fim'] + 1)
            tronco = [inclin_vertical(P[f2], omb, q) for f2 in seg]
            r['tronco'] = float(np.nanmedian(tronco)) if np.isfinite(tronco).any() else None
            # impulso: quanto o tronco sobe do início da puxada até o topo (mediana de 3 quadros em cada ponta)
            t0 = np.nanmedian([inclin_vertical(P[f2], omb, q) for f2 in range(r['i_ini'], min(r['i_ini'] + 3, r['i_pico'] + 1))])
            t1 = np.nanmedian([inclin_vertical(P[f2], omb, q) for f2 in range(max(r['i_ini'], r['i_pico'] - 1), r['i_pico'] + 2)])
            r['balanco_tronco'] = float(t0 - t1) if np.isfinite(t0) and np.isfinite(t1) else None
            r['joelho_flex'] = 180 - ang2d(Pf, q, j, tz)
            r['ombro_ext'] = 180 - ang2d(Pf, q, omb, cot)     # ângulo braço-tronco no topo da puxada
        elif ex == 'rosca':
            seg = slice(r['i_ini'], r['i_fim'] + 1)
            braco = [ang2d(P[f2], q, omb, cot) for f2 in range(seg.start, seg.stop)]
            tronco = [inclin_vertical(P[f2], omb, q) for f2 in range(seg.start, seg.stop)]
            r['ombro_max'] = float(np.nanmax(braco)) if np.isfinite(braco).any() else None
            r['balanco_tronco'] = float(np.nanmax(tronco) - np.nanmin(tronco)) if np.isfinite(tronco).any() else None


# ----------------------------------------------------------------------------- textos
def textos(E, ex, res, aluno):
    reps = [r for r in res['reps']]
    hoje = res.get('data_txt') or date.today().strftime('%d/%m/%Y')
    if not reps:
        return 'Não contei repetições claras. Confira se o vídeo está de perfil e com o movimento completo.'
    mx = [r['max'] for r in reps]
    parc = sum(r['parcial'] for r in reps)
    conc_vel = 'vel_ext' if E['estende'] == 'subida' else 'vel_flex'
    conc_nome = 'subida' if E['estende'] == 'subida' else E['flexa']
    L = [f"{E['nome']}{' – ' + aluno if aluno else ''} – {hoje}",
         f"Repetições: {len(reps)}" + (f" ({parc} parcial{'is' if parc > 1 else ''})" if parc else ''),
         f"Flexão máx. do {E['junta']} (lado {res['lado']}): média {fmt(media(mx))}° (de {fmt(min(mx))}° a {fmt(max(mx))}°)",
         f"Tempo médio: {E['flexa']} {fmt(media([r['t_flex'] for r in reps]), 1)} s, pausa {fmt(media([r['t_pausa'] for r in reps]), 1)} s, "
         f"{E['estende']} {fmt(media([r['t_ext'] for r in reps]), 1)} s"]
    if res.get('vel'):
        vm = [r.get('vmc') for r in reps]
        L.append(f"Velocidade média {res['vel']['rotulo']} na {conc_nome} (m/s): " + ' | '.join(br_ for br_ in (fmt(v, 2) for v in vm)))
        L.append(f"Percurso médio {res['vel']['rotulo']}: {fmt(media([r.get('desloc_cm') for r in reps]))} cm; pico de velocidade: {fmt(max([r.get('vpico') or 0 for r in reps]), 2)} m/s")
        if res['vel']['perda'] is not None:
            L.append(f"Perda de velocidade (repetição mais rápida → última): {fmt(res['vel']['perda'])}%")
    elif res['perda_vel'] is not None:
        L.append(f"Velocidade angular na {conc_nome}: caiu {fmt(res['perda_vel'])}% da melhor repetição para a média das 2 últimas")
    if ex == 'agacha':
        L.append(f"Tronco no fundo: {fmt(media([r['tronco'] for r in reps]))}° da vertical")
        pr = [r['profundidade'] for r in reps if r.get('profundidade') is not None]
        if pr:
            abaixo = sum(p > 0 for p in pr)
            L.append(f"Profundidade: quadril abaixo da linha do joelho em {abaixo} de {len(pr)} repetições")
        ca = [r['calcanhar'] for r in reps if r.get('calcanhar') is not None]
        if ca and max(ca) > 8:
            L.append(f"Calcanhar: possível elevação em {sum(c > 8 for c in ca)} repetição(ões)")
    elif ex == 'stiff':
        L.append(f"Tronco no fundo: {fmt(media([r['tronco'] for r in reps]))}° da vertical; joelho {fmt(media([r['joelho_flex'] for r in reps]))}° de flexão")
        md = [r['mao_desvio'] for r in reps if r.get('mao_desvio') is not None]
        if md:
            L.append(f"Afastamento máx. da mão em relação ao meio do pé: {fmt(media(md))}% do comprimento da canela")
    elif ex == 'flexao':
        qd = media([r['quadril'] for r in reps])
        L.append(f"Alinhamento do corpo no fundo: {'quadril caído' if qd and qd > 8 else 'quadril alto' if qd and qd < -8 else 'corpo alinhado'} ({fmt(qd)}°)")
    elif ex == 'remada':
        L.append(f"Tronco: {fmt(media([r['tronco'] for r in reps]))}° da vertical em média; tronco sobe em média {fmt(media([r['balanco_tronco'] for r in reps]))}° do início ao topo da puxada (acima de ~10° = impulso)")
        L.append(f"Joelhos: {fmt(media([r['joelho_flex'] for r in reps]))}° de flexão")
    elif ex == 'rosca':
        L.append(f"Ombro (braço à frente do tronco): máx. médio {fmt(media([r['ombro_max'] for r in reps]))}°; balanço do tronco {fmt(media([r['balanco_tronco'] for r in reps]))}°")
    tv = [r.get('tronco_var') for r in reps if r.get('tronco_var') is not None]
    if tv and res.get('tronco_ref') is not None:
        est = sum(v < 5 for v in tv); aten = sum(5 <= v < 10 for v in tv); inst = sum(v >= 10 for v in tv)
        L.append(f"Estabilidade do tronco: inclinação de referência {fmt(res['tronco_ref'])}°; variação dentro da repetição {fmt(media(tv))}° em média "
                 f"(estável <5°: {est} | atenção 5–10°: {aten} | instável >10°: {inst})")
        L.append('Variação do tronco por repetição: ' + ' | '.join(fmt(v) + '°' for v in tv))
    q = res['qualidade']
    L.append(f"Confiabilidade: {q['nivel']} (câmera {q['vista']}, corpo detectado em {q['deteccao_pct']}% dos quadros, modelo {q['modelo']})")
    L.append('Estimativa por vídeo de uma câmera (erro típico de 3 a 11° de perfil).')
    return '\n'.join(L)


# ----------------------------------------------------------------------------- gráficos e imagens
def grafico(D, res, E, caminho):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t, y, reps = D['t'], res['y'], res['reps']
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6), dpi=150, gridspec_kw=dict(height_ratios=[2.2, 1]))
    for k, r in enumerate(reps):
        ax.axvspan(t[r['i_ini']], t[r['i_fin']], color='#0b4f8a', alpha=0.10, lw=0)
        ax.axvspan(t[r['i_fin']], t[r['i_fout']], color='#888888', alpha=0.15, lw=0)
        ax.axvspan(t[r['i_fout']], t[r['i_fim']], color='#2a9d8f', alpha=0.13, lw=0)
        ax.annotate(str(k + 1) + ('*' if r['parcial'] else ''), (r['pico'], r['max']), textcoords='offset points',
                    xytext=(0, 6), ha='center', fontsize=9, color='#0b4f8a')
    ax.plot(t, res['y_bruto'], color='#c1121f', lw=0.8, alpha=0.3, label='bruto')
    ax.plot(t, y, color='#c1121f', lw=2, label='filtrado')
    ax.set_ylabel(f"flexão do {E['junta']} (°)")
    ax.set_title(f"{E['nome']} – lado {res['lado']}  |  azul = {E['flexa']}, cinza = pausa, verde = {E['estende']}  (* parcial)",
                 fontsize=10, loc='left')
    ax.legend(loc='upper right', fontsize=8, frameon=False)
    chave = 'vel_ext' if E['estende'] == 'subida' else 'vel_flex'
    vv = [(r.get('vmc') or 0) if res.get('vel') else (r[chave] or 0) for r in reps]
    if vv:
        bx.bar(range(1, len(vv) + 1), vv, color=['#bbbbbb' if r['parcial'] else '#2a9d8f' for r in reps])
        bx.axhline(max(vv) * 0.8, color='#c1121f', lw=1, ls='--')
        bx.text(len(vv) + 0.4, max(vv) * 0.8, '−20%', color='#c1121f', fontsize=8, va='center')
    bx.set_xlabel('repetição')
    bx.set_ylabel('vel. média barra\n(m/s)' if res.get('vel') else 'vel. concêntrica\n(°/s)')
    for a in (ax, bx):
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
        a.grid(axis='y', alpha=0.25)
    ax.set_xlabel('tempo (s)')
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def ler_quadro(video, tempo, W, H):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, tempo * 1000)
    ok, img = cap.read()
    cap.release()
    return cv2.resize(img, (W, H)) if ok else None


def desenhar(img, P, vis, cadeia, cor, esp, valor=None):
    for a, b in OSSOS:
        if vis[a] > 0.4 and vis[b] > 0.4 and np.isfinite(P[[a, b]]).all():
            cv2.line(img, tuple(map(int, P[a])), tuple(map(int, P[b])), (230, 230, 230), max(1, esp // 2), cv2.LINE_AA)
    if np.isfinite(P[cadeia]).all():
        pts = [tuple(map(int, P[k])) for k in cadeia]
        cv2.polylines(img, [np.array(pts)], False, cor, esp, cv2.LINE_AA)
        # arco do ângulo
        a1 = math.degrees(math.atan2(pts[0][1] - pts[1][1], pts[0][0] - pts[1][0]))
        a2 = math.degrees(math.atan2(pts[2][1] - pts[1][1], pts[2][0] - pts[1][0]))
        if (a2 - a1) % 360 > 180:
            a1, a2 = a2, a1
        raio = int(min(np.linalg.norm(np.subtract(pts[0], pts[1])), np.linalg.norm(np.subtract(pts[2], pts[1]))) * 0.35)
        cv2.ellipse(img, pts[1], (raio, raio), 0, a1, a1 + (a2 - a1) % 360, (255, 255, 255), max(2, esp // 2), cv2.LINE_AA)
        for pnt in pts:
            cv2.circle(img, pnt, esp + 1, (255, 255, 255), -1, cv2.LINE_AA)
        if valor is not None and np.isfinite(valor):
            txt = f'{round(valor)} graus'
            org = (pts[1][0] + raio + 8, pts[1][1] + 6)
            esc = img.shape[1] / 650
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, esc, (0, 0, 0), esp + 3, cv2.LINE_AA)
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, esc, (255, 255, 255), max(1, esp - 1), cv2.LINE_AA)


def montagem_fundo(video, D, res, E, caminho):
    reps = [r for r in res['reps'] if not r['parcial']] or res['reps']
    if len(reps) < 2:
        return False
    W, H = D['W'], D['H']
    esp = max(3, W // 150)
    cadeia = E['pts'][res['lado_i']]
    pain = []
    for rot, r in (('1a repeticao', reps[0]), ('ultima repeticao', reps[-1])):
        f = r['i_pico']
        img = ler_quadro(video, D['t'][f], W, H)
        if img is None:
            return False
        visual.esqueleto(img, D['p2'][f], D['vis'][f], res['lado_i'], visual.CORAL if r.get('alertas') else visual.LIMA, esp)
        txt = f"{E['junta']}: {round(res['y'][f])} graus" if np.isfinite(res['y'][f]) else ''
        cv2.putText(img, txt, (12, H - 20), cv2.FONT_HERSHEY_SIMPLEX, W / 700, (0, 0, 0), esp + 2, cv2.LINE_AA)
        cv2.putText(img, txt, (12, H - 20), cv2.FONT_HERSHEY_SIMPLEX, W / 700, (255, 255, 255), max(1, esp - 1), cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (W, int(H * 0.07) + 10), (16, 20, 24), -1)
        cv2.putText(img, rot, (12, int(H * 0.05) + 4), cv2.FONT_HERSHEY_SIMPLEX, W / 800, (255, 255, 255), max(1, esp // 2), cv2.LINE_AA)
        pain.append(img)
    cv2.imwrite(str(caminho), np.hstack(pain), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return True


def video_anotado(video, D, res, E, caminho, lento=None):
    W, H = D['W'], D['H']
    esp = max(3, W // 150)
    lado = res['lado_i']
    cadeia, trilha_id = E['pts'][lado], E['trilha'][lado]
    reps, y, t = res['reps'], res['y'], D['t']
    fase = np.full(len(t), '', object)
    for r in reps:
        fase[r['i_ini']:r['i_fin']] = E['flexa']
        fase[r['i_fin']:r['i_fout'] + 1] = 'pausa'
        fase[r['i_fout'] + 1:r['i_fim'] + 1] = E['estende']
    fps = D['fps']
    filtro = []
    if lento:
        filtro = ['-vf', f'setpts={1 / lento:.4f}*PTS']
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', f'{fps:.3f}',
           '-i', '-', *filtro, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(caminho)]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    trilha = []
    for f in range(len(t)):
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        P = D['p2'][f]
        if D['vis'][f, trilha_id] > 0.5 and np.isfinite(P[trilha_id]).all():
            pt = tuple(map(int, P[trilha_id]))
            if trilha and math.hypot(pt[0] - trilha[-1][0], pt[1] - trilha[-1][1]) > 0.1 * max(W, H):
                trilha = []
            trilha.append(pt)
        trilha = trilha[-int(fps * 3):]
        if len(trilha) > 1:
            cv2.polylines(img, [np.array(trilha)], False, (0, 215, 255), max(2, esp // 2), cv2.LINE_AA)
        desenhar(img, P, D['vis'][f], cadeia, (54, 90, 255), esp, y[f])
        n = sum(1 for r in reps if r['i_fim'] <= f)
        cv2.rectangle(img, (0, 0), (W, int(H * 0.07) + 10), (16, 20, 24), -1)
        cab = f"{E['nome']}  |  rep. {n}/{len(reps)}" + (f"  |  {fase[f]}" if fase[f] else '')
        cv2.putText(img, cab, (12, int(H * 0.05) + 4), cv2.FONT_HERSHEY_SIMPLEX, W / 950, (255, 255, 255), max(1, esp // 2), cv2.LINE_AA)
        pr.stdin.write(img.tobytes())
    cap.release()
    pr.stdin.close()
    pr.wait()


def exportar_csv(D, res, caminho):
    t = D['t']
    with open(caminho, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, delimiter=';')
        vb = res.get('vel')
        w.writerow(['tempo_s', 'flexao_bruta', 'flexao_filtrada', 'velocidade_graus_s', 'altura_barra_cm', 'vel_barra_m_s', 'repeticao'])
        vel = np.gradient(np.where(np.isnan(res['y']), 0, res['y']), t)
        rep_de = np.zeros(len(t), int)
        for k, r in enumerate(res['reps']):
            rep_de[r['i_ini']:r['i_fim'] + 1] = k + 1
        for f in range(len(t)):
            b, y = res['y_bruto'][f], res['y'][f]
            w.writerow([f'{t[f]:.3f}'.replace('.', ','), '' if np.isnan(b) else f'{b:.1f}'.replace('.', ','),
                        '' if np.isnan(y) else f'{y:.1f}'.replace('.', ','),
                        '' if np.isnan(y) else f'{vel[f]:.0f}',
                        '' if not vb or not np.isfinite(vb['h'][f]) else f"{vb['h'][f] * 100:.1f}".replace('.', ','),
                        '' if not vb or not np.isfinite(vb['v'][f]) else f"{vb['v'][f]:.2f}".replace('.', ','), rep_de[f] or ''])


def comparar(dados, pasta_ant):
    ant = json.loads((Path(pasta_ant) / 'dados.json').read_text(encoding='utf-8'))
    if ant.get('exercicio') != dados['exercicio']:
        return 'A análise anterior é de outro exercício; não comparei.'
    def m(d, k):
        return media([r.get(k) for r in d['reps']])
    L = [f"Comparação com {ant.get('data')}:"]
    for k, rot, u in (('max', 'Flexão máx. média', '°'), ('subida', 'Tempo de subida', ' s'), ('descida', 'Tempo de descida', ' s'),
                      ('tronco', 'Tronco no fundo', '°'), ('vel_concentrica', 'Vel. concêntrica', '°/s')):
        a, b = m(ant, k), m(dados, k)
        if a is not None and b is not None:
            L.append(f"- {rot}: {fmt(a, 1)}{u} → {fmt(b, 1)}{u} ({'+' if b - a >= 0 else ''}{fmt(b - a, 1)})")
    L.append(f"- Repetições: {len(ant['reps'])} → {len(dados['reps'])}")
    return '\n'.join(L)


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--exercicio', required=True, choices=list(EXERCICIOS))
    ap.add_argument('--aluno', default='')
    ap.add_argument('--lado', choices=['esquerdo', 'direito'])
    ap.add_argument('--saida', default='analise')
    ap.add_argument('--lento', type=float, help='gera também vídeo em câmera lenta (ex.: 0.5 = metade da velocidade)')
    ap.add_argument('--comparar', help='pasta de uma análise anterior do mesmo aluno')
    ap.add_argument('--sem-video', action='store_true')
    ap.add_argument('--altura', type=float, help='altura do aluno (m ou cm): liga a velocidade da barra em m/s')
    ap.add_argument('--ponto', choices=['barra', 'ombro', 'quadril'], help='ponto usado para a velocidade (padrão: barra/mão; ombro na flexão)')
    ap.add_argument('--foco', choices=['tronco', 'velocidade'], default='tronco', help='o que o painel do vídeo destaca')
    ap.add_argument('--inteiro', action='store_true', help='não cortar o vídeo (padrão: só o trecho das repetições)')
    ap.add_argument('--data', help='data do vídeo (dd/mm/aaaa), se não for hoje')
    ap.add_argument('--marca', default='Hugo Takeshiro · Fisioterapia', help='texto do rodapé do painel')
    a = ap.parse_args()

    E = EXERCICIOS[a.exercicio]
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    D = detectar(a.video)
    fps = D['fps']
    if a.exercicio == 'remada':
        ancorar_pernas(D)
    lado, criterio = escolher_lado(D, E, a.lado)
    razao, vista = vista_camera(D)
    usar3d = vista != 'perfil' and vista != 'desconhecida'
    bruto = serie_angulo(D, E, lado, usar3d)
    limpo, n_saltos = hampel(bruto, max(2, int(0.25 * fps)))
    limpo = preencher(limpo, int(0.5 * fps))
    y = filtrar(limpo, fps)
    reps, amp = achar_reps(D['t'], y, fps)
    checagens(D, E, a.exercicio, lado, reps)
    for r in reps:
        r['alertas'] = visual.alertas(a.exercicio, r)
    limpeza = lambda serie, minimo: visual.limpar(serie, fps, hampel, preencher, filtrar, minimo)
    # pose suavizada (só para desenhar e para os ângulos ao vivo): tira a "tremedeira" do esqueleto
    p2s = D['p2'].copy()
    for k in range(33):
        for c in (0, 1):
            col = np.where(D['vis'][:, k] > 0.3, D['p2'][:, k, c], np.nan)
            if np.isfinite(col).sum() > 10:
                p2s[:, k, c] = np.where(np.isfinite(col), limpeza(col, 0.01 * max(D['W'], D['H'])), D['p2'][:, k, c])
    D['p2s'] = p2s
    ao_vivo = visual.series_ao_vivo(dict(D, p2=p2s), lado, ang2d, inclin_vertical, limpeza)
    tr = ao_vivo['tronco']
    idx_reps = np.concatenate([np.arange(r['i_ini'], r['i_fim'] + 1) for r in reps]) if reps else np.array([], int)
    tronco_ref = float(np.nanmedian(tr[idx_reps])) if len(idx_reps) and np.isfinite(tr[idx_reps]).any() else None
    for r in reps:
        w = tr[r['i_ini']:r['i_fim'] + 1]
        w = w[np.isfinite(w)]
        r['tronco_med'] = float(np.median(w)) if len(w) else None
        r['tronco_var'] = float(np.percentile(w, 95) - np.percentile(w, 5)) if len(w) > 3 else None
    ponto = a.ponto or ('ombro' if a.exercicio == 'flexao' else 'barra')
    ponto_id = {'barra': PUN, 'ombro': OMB, 'quadril': QUA}[ponto][lado]
    altura = (a.altura / 100 if a.altura and a.altura > 3 else a.altura)
    vel = visual.velocidade(D, E, lado, reps, altura, ponto_id, limpeza) if altura else None
    if vel:
        vel['rotulo'], vel['curto'] = {'barra': ('da carga', 'carga') if a.exercicio == 'rosca' else ('da barra/carga', 'barra'), 'ombro': ('do ombro', 'ombro'), 'quadril': ('do quadril', 'quadril')}[ponto]

    det_pct = round(100 * float(np.mean(~np.isnan(bruto))))
    nivel = 'alta'
    motivos = []
    if vista != 'perfil':
        nivel = 'média'; motivos.append(f'câmera {vista} (usei ângulo 3D estimado)')
    if det_pct < 85:
        nivel = 'média'; motivos.append(f'corpo detectado em {det_pct}% dos quadros')
    if det_pct < 70 or fps < 20:
        nivel = 'baixa'
    if fps < 20:
        motivos.append(f'vídeo com poucos quadros ({fps:.0f} fps)')
    if D.get('npessoas', 0) > 1:
        motivos.append('mais de uma pessoa no vídeo: confira no vídeo anotado se a análise seguiu o aluno')
    if D['modelo'] == 'lite':
        motivos.append('modelo lite (menos preciso)')
    chave_conc = 'vel_ext' if E['estende'] == 'subida' else 'vel_flex'
    vc = [r[chave_conc] for r in reps if not r['parcial'] and r[chave_conc]]
    perda_vel = (1 - media(vc[-2:]) / max(vc)) * 100 if len(vc) >= 3 else None
    res = dict(lado='esquerdo' if lado == 0 else 'direito', lado_i=lado, y=y, y_bruto=bruto, reps=reps, perda_vel=perda_vel, vel=vel,
               ponto=ponto, data_txt=a.data, tronco_ref=tronco_ref,
               qualidade=dict(nivel=nivel, motivos=motivos, vista=vista, razao_vista=r1(razao), deteccao_pct=det_pct,
                              saltos_removidos=n_saltos, pernas_corrigidas=D.get('pernas_corrigidas', 0), lado_por=criterio, modelo=D['modelo'], fps=round(fps, 1)))

    msg = textos(E, a.exercicio, res, a.aluno)
    conc_nome = E['estende'] if E['estende'] == 'subida' else E['flexa']
    extras = ('tronco_med', 'tronco_var', 'ombro_ext', 'tronco', 'profundidade', 'joelho_frente_pe', 'calcanhar', 'joelho_flex', 'mao_desvio', 'quadril', 'ombro_max', 'balanco_tronco')
    dados = dict(versao=2, exercicio=a.exercicio, nome_exercicio=E['nome'], aluno=a.aluno or None, data=(a.data or date.today().strftime('%d/%m/%Y')),
                 lado=res['lado'], junta=E['junta'], duracao_s=r1(D['t'][-1]), qualidade=res['qualidade'],
                 perda_velocidade_pct=r1(perda_vel), fase_concentrica=conc_nome,
                 reps=[{'max': r1(r['max']), 'amplitude': r1(r['amp']), 'parcial': bool(r['parcial']),
                        E['flexa']: r1(r['t_flex']), 'pausa': r1(r['t_pausa']), E['estende']: r1(r['t_ext']),
                        'vel_concentrica': r1(r[chave_conc]), 'inicio_s': r1(r['ini']), 'fim_s': r1(r['fim']),
                        **{k: r1(r[k]) for k in extras if k in r},
                        **({'percurso_cm': r1(r.get('desloc_cm')), 'vel_media_barra_m_s': None if r.get('vmc') is None else round(r['vmc'], 2),
                            'vel_pico_barra_m_s': None if r.get('vpico') is None else round(r['vpico'], 2)} if vel else {}),
                        'alertas': r['alertas']} for r in reps],
                 velocidade_barra=dict(ponto=ponto, altura_m=altura, calibracao=vel['calib'], perda_pct=r1(vel['perda'])) if vel else None,
                 resumo=msg)
    if a.comparar:
        try:
            dados['comparacao'] = comparar(dados, a.comparar)
            msg += '\n\n' + dados['comparacao']
        except Exception as e:
            msg += f'\n\n(Não consegui comparar: {e})'
    (saida / 'resumo.txt').write_text(msg + '\n', encoding='utf-8')
    (saida / 'dados.json').write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding='utf-8')
    exportar_csv(D, res, saida / 'quadros.csv')
    if np.isfinite(y).any():
        grafico(D, res, E, saida / 'grafico.png')
    montagem_fundo(a.video, D, res, E, saida / 'fundo_1_vs_ultima.jpg')
    if not a.sem_video:
        visual.video_treinador(a.video, D, res, E, a.exercicio, ao_vivo, vel, ponto_id, saida / 'video_anotado.mp4', marca=a.marca, foco=a.foco, cortar=not a.inteiro)
        if not a.inteiro and reps:      # também o vídeo original, só com o trecho do exercício
            j0, j1 = visual.janela_series(D['t'], reps)
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{j0:.2f}', '-to', f'{j1:.2f}', '-i', str(a.video),
                            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-c:a', 'aac', '-movflags', '+faststart',
                            str(saida / 'video_original_cortado.mp4')], check=False)
        if a.lento:
            visual.video_treinador(a.video, D, res, E, a.exercicio, ao_vivo, vel, ponto_id, saida / 'video_lento.mp4', lento=a.lento, marca=a.marca, foco=a.foco, cortar=not a.inteiro)
    print(msg)
    q = res['qualidade']
    print(f"\n[qualidade {q['nivel']}; vista {q['vista']} ({q['razao_vista']}); lado por {q['lado_por']}; "
          f"{q['saltos_removidos']} saltos removidos; {len(D['t'])} quadros a {fps:.0f} fps; modelo {q['modelo']}]"
          + (f"\n[atenção: {'; '.join(q['motivos'])}]" if q['motivos'] else ''))


if __name__ == '__main__':
    main()
