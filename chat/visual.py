"""Velocidade da barra/carga e vídeo do treinador (esqueleto + painel lateral).

Calibração de pixels para metros pela altura do aluno: o comprimento coxa + perna (quadril→tornozelo)
é ~0,491 da estatura (proporções de Drillis & Contini, 1966, em Winter, 2009). O segmento é medido
em todos os quadros e usa-se a mediana, o que funciona em pé, agachado ou na horizontal (flexão).
Perda de velocidade = queda da velocidade média concêntrica da repetição mais rápida para a última
(Sánchez-Medina & González-Badillo, 2011, Med Sci Sports Exerc 43(9):1725-34).
"""
import math, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONTES = '/usr/share/fonts/opentype/inter/'
_cache = {}


def fonte(peso, tam):
    k = (peso, tam)
    if k not in _cache:
        try:
            _cache[k] = ImageFont.truetype(FONTES + f'Inter-{peso}.otf', tam)
        except Exception:
            _cache[k] = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', tam)
    return _cache[k]


def br(n, d=0):
    if n is None or not np.isfinite(n):
        return '–'
    return f'{n:,.{d}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


# ----------------------------------------------------------------------------- séries
def limpar(serie, fps, hampel, preencher, filtrar, minimo, fc=5.0):
    s, _ = hampel(serie, max(2, int(0.25 * fps)), minimo=minimo)
    return filtrar(preencher(s, int(0.5 * fps)), fps, fc=fc)


def series_ao_vivo(D, lado, ang2d, inclin_vertical, limpeza):
    s = lado
    omb, cot, pun, qua, joe, tor = 11 + s, 13 + s, 15 + s, 23 + s, 25 + s, 27 + s
    P, V = D['p2'], D['vis']
    def serie(fn, pts):
        return np.array([fn(P[f]) if V[f, pts].min() > 0.4 else np.nan for f in range(len(P))])
    out = {
        'cotovelo': 180 - serie(lambda p: ang2d(p, omb, cot, pun), [omb, cot, pun]),
        'quadril': 180 - serie(lambda p: ang2d(p, omb, qua, joe), [omb, qua, joe]),
        'joelho': 180 - serie(lambda p: ang2d(p, qua, joe, tor), [qua, joe, tor]),
        'tronco': serie(lambda p: inclin_vertical(p, omb, qua), [omb, qua]),
    }
    return {k: limpeza(v, 8.0) for k, v in out.items()}


def velocidade(D, E, lado, reps, altura, ponto_id, limpeza):
    """Altura (m) e velocidade vertical (m/s) do ponto da carga; métricas por repetição."""
    P, V, t, fps = D['p2'], D['vis'], D['t'], D['fps']
    s = lado
    qua, joe, tor = 23 + s, 25 + s, 27 + s
    ok = V[:, [qua, joe, tor]].min(1) > 0.5
    perna = np.linalg.norm(P[:, qua] - P[:, joe], axis=1) + np.linalg.norm(P[:, joe] - P[:, tor], axis=1)
    perna_px = np.nanmedian(perna[ok]) if ok.sum() > 5 else np.nan
    # sem pernas no quadro (ex.: rosca filmada da cintura para cima): usa o tronco, ombro→quadril ≈ 0,288 da estatura
    omb = 11 + s
    ok_t = V[:, [omb, qua]].min(1) > 0.5
    tronco_px = np.nanmedian(np.linalg.norm(P[:, omb] - P[:, qua], axis=1)[ok_t]) if ok_t.sum() > 5 else np.nan
    if not altura:
        return None
    if np.isfinite(perna_px) and ok.mean() > 0.5:
        px_m, calib = perna_px / (0.491 * altura), 'perna'
    elif np.isfinite(tronco_px):
        px_m, calib = tronco_px / (0.288 * altura), 'tronco'
    else:
        return None
    y = np.where(V[:, ponto_id] > 0.4, P[:, ponto_id, 1], np.nan)
    y = limpeza(y, 0.02 * D['H'])
    if not np.isfinite(y).any():
        return None
    h = (np.nanmax(y) - y) / px_m                      # metros acima do ponto mais baixo
    v = np.gradient(np.where(np.isfinite(h), h, np.nanmean(h)), t)
    v[~np.isfinite(h)] = np.nan
    conc = ('i_fout', 'i_fim') if E['estende'] == 'subida' else ('i_ini', 'i_fin')
    for r in reps:
        a, b = r[conc[0]], r[conc[1]]
        seg_h = h[r['i_ini']:r['i_fim'] + 1]
        r['desloc_cm'] = float(np.nanmax(seg_h) - np.nanmin(seg_h)) * 100 if np.isfinite(seg_h).any() else None
        w = v[a:b + 1]
        r['vmc'] = float(np.nanmean(w)) if b > a and np.isfinite(w).any() else None
        r['vpico'] = float(np.nanmax(w)) if b > a and np.isfinite(w).any() else None
    vm = [r['vmc'] for r in reps if not r['parcial'] and r.get('vmc')]
    perda = (1 - vm[-1] / max(vm)) * 100 if len(vm) >= 2 and max(vm) > 0 else None
    return dict(h=h, v=v, px_m=px_m, perda=perda, calib=calib)


# ----------------------------------------------------------------------------- alertas por repetição
def alertas(ex, r):
    a = []
    if r.get('parcial'):
        a.append('amplitude menor que as outras')
    if ex == 'agacha':
        if (r.get('tronco') or 0) > 45: a.append('tronco inclinou demais')
        if (r.get('calcanhar') or 0) > 8: a.append('calcanhar saiu do chão')
    elif ex == 'stiff':
        if (r.get('mao_desvio') or 0) > 25: a.append('barra longe do corpo')
    elif ex == 'flexao':
        q = r.get('quadril') or 0
        if q > 10: a.append('quadril caiu')
        if q < -10: a.append('quadril alto')
    elif ex == 'remada':
        if (r.get('balanco_tronco') or 0) > 10: a.append('tronco subiu para puxar')
    elif ex == 'rosca':
        if (r.get('balanco_tronco') or 0) > 10: a.append('balanço do tronco')
        if (r.get('ombro_max') or 0) > 30: a.append('cotovelo foi para frente')
    return a


# ----------------------------------------------------------------------------- esqueleto no estilo "treinador"
LIMA, CORAL, CIANO, BRANCO = (50, 244, 198), (70, 90, 255), (235, 215, 60), (255, 255, 255)


def linha_pontilhada(img, p0, p1, cor, raio, passo):
    d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    for k in range(int(d // passo) + 1):
        f = k * passo / max(d, 1)
        cv2.circle(img, (int(p0[0] + (p1[0] - p0[0]) * f), int(p0[1] + (p1[1] - p0[1]) * f)), raio, cor, -1, cv2.LINE_AA)


def esqueleto(img, P, vis, lado, cor, esp, marcadores=True):
    s = lado
    omb, cot, pun, qua, joe, tor, calc, pe = (11 + s, 13 + s, 15 + s, 23 + s, 25 + s, 27 + s, 29 + s, 31 + s)
    cadeias = [(omb, cot, pun), (omb, qua), (qua, joe, tor), (tor, calc, pe, tor)]
    ok = lambda k: vis[k] > 0.4 and np.isfinite(P[k]).all()
    pt = lambda k: (int(P[k][0]), int(P[k][1]))
    for c in cadeias:
        pts = [pt(k) for k in c if ok(k)]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts)], False, (20, 20, 20), esp + 4, cv2.LINE_AA)
            cv2.polylines(img, [np.array(pts)], False, cor, esp, cv2.LINE_AA)
    for k in (omb, cot, pun, qua, joe, tor):
        if ok(k):
            cv2.circle(img, pt(k), esp + 3, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(img, pt(k), esp + 1, BRANCO, -1, cv2.LINE_AA)
    if marcadores:
        W = img.shape[1]
        r = max(10, W // 55)
        for n, k in ((1, cot), (2, qua), (3, joe)):
            if not ok(k):
                continue
            c = (pt(k)[0] + int(r * 3.2), pt(k)[1])
            cv2.line(img, pt(k), c, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.circle(img, c, r, (60, 30, 25), -1, cv2.LINE_AA)
            cv2.circle(img, c, r, cor, 2, cv2.LINE_AA)
            tam = r / 22
            (tw, th), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_DUPLEX, tam, 1)
            cv2.putText(img, str(n), (c[0] - tw // 2, c[1] + th // 2), cv2.FONT_HERSHEY_DUPLEX, tam, BRANCO, 1, cv2.LINE_AA)


# ----------------------------------------------------------------------------- painel lateral
FUNDO, FUNDO2, TINTA, MUTED, VERDE, AMARELO, VERMELHO, AZUL = ((22, 24, 30), (36, 39, 48), (240, 242, 245), (150, 156, 170),
                                                             (120, 220, 90), (245, 200, 60), (240, 90, 70), (90, 200, 230))


def cor_perda(p):
    return VERDE if p is None or p < 10 else AMARELO if p < 20 else VERMELHO


class Painel:
    def __init__(self, PW, H, E, res, vel, ao_vivo, t, ex, marca, foco='tronco', janela=None):
        self.PW, self.H, self.E, self.res, self.vel, self.av, self.t, self.ex, self.marca = PW, H, E, res, vel, ao_vivo, t, ex, marca
        self.foco = foco
        self.janela = janela or (float(t[0]), float(t[-1]))
        self.f_jan = (int(np.searchsorted(t, self.janela[0])), int(np.searchsorted(t, self.janela[1], 'right')))
        self.u = H / 100                                     # unidade de layout
        self.m = int(PW * 0.07)
        reps = res['reps']
        self.ref = res.get('tronco_ref')
        if foco == 'tronco':
            self.vrep = [r.get('tronco_var') for r in reps]
            self.unid, self.dec = '°', 0
            self.serie, self.ser_rot = ao_vivo['tronco'], 'Inclinação do tronco (°) · faixa = ±5° da sua média'
            self.vel_s = ao_vivo['tronco']
        elif vel:
            self.vrep = [r.get('vmc') for r in reps]
            self.unid, self.dec = 'm/s', 2
            self.serie, self.ser_rot = vel['h'] * 100, f"Altura {vel.get('rotulo', 'da barra')} (cm)"
            self.vel_s = vel['v']
        else:
            ch = 'vel_ext' if E['estende'] == 'subida' else 'vel_flex'
            self.vrep = [r.get(ch) for r in reps]
            self.unid, self.dec = '°/s', 0
            self.serie, self.ser_rot = res['y'], f"Flexão do {E['junta']} (°)"
            self.vel_s = np.gradient(np.where(np.isfinite(res['y']), res['y'], 0), t)
        melhor = max([v for v in self.vrep if v] or [0])
        if foco == 'tronco':      # cor pela variação do tronco: até 5° estável, 5–10° atenção, acima de 10° instável
            self.perda_rep = [None if v is None else (0 if v < 5 else 15 if v < 10 else 30) for v in self.vrep]
        else:
            self.perda_rep = [(1 - v / melhor) * 100 if v and melhor else None for v in self.vrep]
        self._fundo_grafico()

    def _fundo_grafico(self):
        u, m = self.u, self.m
        self.gx0, self.gx1 = m, self.PW - m
        self.gy0, self.gy1 = int(30 * u), int(50 * u)
        img = Image.new('RGB', (self.PW, self.H), FUNDO)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([m - 8, self.gy0 - int(3.2 * u), self.PW - m + 8, self.gy1 + int(2.2 * u)], 10, fill=FUNDO2)
        d.text((m, self.gy0 - int(2.6 * u)), self.ser_rot, font=fonte('SemiBold', int(1.6 * u)), fill=TINTA)
        s = self.serie
        reps = self.res['reps']
        if reps:      # escala pelo trecho das repetições, para um pico fora da série (sair do quadro) não achatar tudo
            a, b = reps[0]['i_ini'], reps[-1]['i_fim'] + 1
            okv = s[a:b][np.isfinite(s[a:b])]
        else:
            okv = s[np.isfinite(s)]
        if len(okv):
            pad = 0.12 * (np.percentile(okv, 99) - np.percentile(okv, 1) + 1e-6)
            self.lo, self.hi = float(np.percentile(okv, 1) - pad), float(np.percentile(okv, 99) + pad)
        else:
            self.lo, self.hi = 0.0, 1.0
        if self.foco == 'tronco' and self.ref is not None:
            self.lo, self.hi = min(self.lo, self.ref - 12), max(self.hi, self.ref + 12)
        if self.hi - self.lo < 1e-6:
            self.hi = self.lo + 1
        for r in self.res['reps']:
            x0, x1 = self.X(self.t[r['i_ini']]), self.X(self.t[r['i_fim']])
            d.rectangle([x0, self.gy0 + 4, x1, self.gy1], fill=(44, 48, 60))
        if self.foco == 'tronco' and self.ref is not None:
            ya, yb = self.Y(min(max(self.ref + 5, self.lo), self.hi)), self.Y(min(max(self.ref - 5, self.lo), self.hi))
            d.rectangle([self.gx0, ya, self.gx1, yb], fill=(40, 70, 52))
            d.line([(self.gx0, self.Y(self.ref)), (self.gx1, self.Y(self.ref))], fill=(120, 220, 90), width=1)
        pts = [(self.X(self.t[i]), self.Y(min(max(s[i], self.lo), self.hi))) for i in range(*self.f_jan) if np.isfinite(s[i])]
        if len(pts) > 1:
            d.line(pts, fill=(110, 115, 130), width=max(2, int(0.25 * u)))
        for k, r in enumerate(self.res['reps']):
            d.text((self.X(r['pico']) - 4, self.gy0 + 2), str(k + 1), font=fonte('Medium', int(1.3 * u)), fill=MUTED)
        self.base = img

    def X(self, tt):
        t0, t1 = self.janela
        return self.gx0 + (self.gx1 - self.gx0) * (tt - t0) / ((t1 - t0) or 1)

    def Y(self, v):
        return self.gy1 - (self.gy1 - self.gy0 - int(2.5 * self.u)) * (v - self.lo) / (self.hi - self.lo)

    def quadro(self, f, fase):
        u, m, PW = self.u, self.m, self.PW
        img = self.base.copy()
        d = ImageDraw.Draw(img)
        reps, t = self.res['reps'], self.t
        atual = next((k for k, r in enumerate(reps) if r['i_ini'] <= f <= r['i_fim']), None)
        feitas = sum(1 for r in reps if r['i_fim'] < f)
        # título
        d.text((m, int(3 * u)), self.E['nome'].upper(), font=fonte('Bold', int(3.3 * u)), fill=TINTA)
        sub = f"lado {self.res['lado']} · rep {min(feitas + (1 if atual is not None else 0), len(reps))} de {len(reps)}"
        d.text((m, int(7.4 * u)), sub, font=fonte('Regular', int(1.7 * u)), fill=MUTED)
        # fases
        fases = [self.E['flexa'], 'pausa', self.E['estende']]
        w = (PW - 2 * m - 2 * 6) / 3
        for k, nome in enumerate(fases):
            x = m + k * (w + 6)
            on = fase == nome
            d.rounded_rectangle([x, int(10.6 * u), x + w, int(13.4 * u)], 6, fill=(70, 76, 96) if on else FUNDO2)
            tw = d.textlength(nome, font=fonte('Medium', int(1.5 * u)))
            d.text((x + (w - tw) / 2, int(11.2 * u)), nome, font=fonte('Medium', int(1.5 * u)), fill=TINTA if on else MUTED)
        # células por repetição
        n = len(reps)
        por = min(max(n, 1), 6)
        cw = (PW - 2 * m - (por - 1) * 6) / por
        for k in range(min(n, 12)):
            lin, col = divmod(k, por)
            x, y = m + col * (cw + 6), int((15 + lin * 6.2) * u)
            ativo = k == atual
            d.rounded_rectangle([x, y, x + cw, y + int(5.4 * u)], 6, fill=FUNDO2, outline=AZUL if ativo else None, width=2)
            d.text((x + 6, y + 4), f'rep {k + 1}' + (' · var.' if self.foco == 'tronco' and k == 0 else ''), font=fonte('Regular', int(1.2 * u)), fill=MUTED)
            if k < feitas or ativo:
                val = (br(self.vrep[k], self.dec) + ('°' if self.foco == 'tronco' else '')) if k < feitas else '…'
                d.text((x + 6, y + int(1.9 * u)), val, font=fonte('Bold', int(2.3 * u)), fill=TINTA)
                if k < feitas:
                    d.rectangle([x + 6, y + int(4.6 * u), x + cw - 6, y + int(4.9 * u)], fill=cor_perda(self.perda_rep[k]))
            else:
                d.text((x + 6, y + int(1.9 * u)), '–', font=fonte('Bold', int(2.3 * u)), fill=(80, 84, 96))
        # cursor no gráfico
        x = self.X(t[f])
        d.line([(x, self.gy0), (x, self.gy1)], fill=TINTA, width=2)
        if np.isfinite(self.serie[f]):
            yy = self.Y(min(max(self.serie[f], self.lo), self.hi))
            d.ellipse([x - 6, yy - 6, x + 6, yy + 6], fill=AZUL, outline=TINTA)
        y0 = int(53.5 * u)
        if self.foco == 'tronco':
            v = self.av['tronco'][f]
            txt = (br(v) + '°') if np.isfinite(v) else '–'
            d.text((m, y0), txt, font=fonte('Bold', int(7.5 * u)), fill=TINTA)
            tw = d.textlength(txt, font=fonte('Bold', int(7.5 * u)))
            dev = v - self.ref if (self.ref is not None and np.isfinite(v)) else np.nan
            if not np.isfinite(dev):
                est, cor = '', MUTED
            elif abs(dev) < 5:
                est, cor = 'tronco estável', VERDE
            elif dev < 0:
                est, cor = f'tronco subindo {br(-dev)}°', AMARELO if dev > -10 else VERMELHO
            else:
                est, cor = f'tronco descendo {br(dev)}°', AMARELO if dev < 10 else VERMELHO
            ax = m + tw + int(1.5 * u)
            d.text((ax, y0 + int(1.6 * u)), 'da vertical', font=fonte('Medium', int(1.7 * u)), fill=MUTED)
            d.text((ax, y0 + int(3.8 * u)), est, font=fonte('SemiBold', int(1.7 * u)), fill=cor)
        # velocidade ao vivo
        v = self.vel_s[f]
        if self.foco == 'tronco':
            pass
        else:
            txt = br(abs(v), self.dec) if np.isfinite(v) else '–'
            d.text((m, y0), txt, font=fonte('Bold', int(7.5 * u)), fill=TINTA)
            tw = d.textlength(txt, font=fonte('Bold', int(7.5 * u)))
            lim = 0.05 if self.vel else 20
            estado, cor = ('subindo', VERDE) if np.isfinite(v) and v > lim else ('descendo', AZUL) if np.isfinite(v) and v < -lim else ('parado', MUTED)
            if self.unid == '°/s':      # para o ângulo, "subindo" = flexionando
                estado = 'flexionando' if estado == 'subindo' else 'estendendo' if estado == 'descendo' else estado
            ax = m + tw + int(1.5 * u)
            if estado in ('subindo', 'flexionando'):
                d.polygon([(ax, y0 + int(3.6 * u)), (ax + int(1.6 * u), y0 + int(3.6 * u)), (ax + int(0.8 * u), y0 + int(2 * u))], fill=cor)
            elif estado != 'parado':
                d.polygon([(ax, y0 + int(2 * u)), (ax + int(1.6 * u), y0 + int(2 * u)), (ax + int(0.8 * u), y0 + int(3.6 * u))], fill=cor)
            d.text((ax + int(2.2 * u), y0 + int(1.6 * u)), self.unid, font=fonte('Medium', int(1.7 * u)), fill=MUTED)
            d.text((ax + int(2.2 * u), y0 + int(3.8 * u)), ((self.vel.get('curto', 'barra') + ' ') if self.vel else '') + estado, font=fonte('Medium', int(1.6 * u)), fill=cor)
        # números da repetição atual (ou última feita)
        k = atual if atual is not None else (feitas - 1 if feitas else None)
        y1 = int(64 * u)
        d.text((m, y1), f'Rep {k + 1}' if k is not None else 'Rep –', font=fonte('SemiBold', int(1.7 * u)), fill=TINTA)
        d.line([(m, y1 + int(2.6 * u)), (PW - m, y1 + int(2.6 * u))], fill=(60, 64, 76), width=1)
        r = reps[k] if k is not None else {}
        if self.foco == 'tronco':
            imp = r.get('balanco_tronco')
            vtxt = (br(r.get('vmc'), 2) + ' m/s') if self.vel else (br(r.get('vel_ext' if self.E['estende'] == 'subida' else 'vel_flex')) + ' °/s')
            itens = [('Inclinação média', br(r.get('tronco_med')) + '°'), ('Variação na repetição', br(r.get('tronco_var')) + '°'),
                     (('Impulso do tronco' if self.ex == 'remada' else 'Tronco no fundo'),
                      br(imp if self.ex == 'remada' else r.get('tronco')) + '°'), ('Velocidade na subida', vtxt)]
        elif self.vel:
            itens = [('Percurso', br(r.get('desloc_cm')) + ' cm'), ('Vel. média subida', br(r.get('vmc'), 2) + ' m/s'),
                     ('Pico', br(r.get('vpico'), 2) + ' m/s'), (f"Tempo {self.E['estende']}", br(r.get('t_ext'), 1) + ' s')]
        else:
            itens = [('Flexão máx.', br(r.get('max')) + '°'), (f"Tempo {self.E['flexa']}", br(r.get('t_flex'), 1) + ' s'),
                     ('Pausa', br(r.get('t_pausa'), 1) + ' s'), (f"Tempo {self.E['estende']}", br(r.get('t_ext'), 1) + ' s')]
        for j, (rot, val) in enumerate(itens):
            cx, cy = m + (j % 2) * (PW - 2 * m) / 2, y1 + int((3.4 + (j // 2) * 4.4) * u)
            d.text((cx, cy), rot, font=fonte('Regular', int(1.3 * u)), fill=MUTED)
            d.text((cx, cy + int(1.6 * u)), val, font=fonte('Bold', int(2.2 * u)), fill=TINTA)
        # ao vivo: articulações numeradas
        y2 = int(77.5 * u)
        d.text((m, y2), 'Ao vivo', font=fonte('SemiBold', int(1.7 * u)), fill=TINTA)
        linhas = [(1, 'Cotovelo', self.av['cotovelo'][f]), (2, 'Quadril', self.av['quadril'][f]),
                  (3, 'Joelho', self.av['joelho'][f]), (None, 'Tronco', self.av['tronco'][f])]
        for j, (num, rot, val) in enumerate(linhas):
            cy = y2 + int((2.6 + j * 2.4) * u)
            rr = int(0.8 * u)
            if num:
                d.ellipse([m, cy, m + 2 * rr, cy + 2 * rr], fill=(36, 40, 72), outline=(120, 230, 70), width=2)
                d.text((m + rr, cy + rr), str(num), font=fonte('Bold', int(1.1 * u)), fill=TINTA, anchor='mm')
            d.text((m + int(2.4 * u), cy), rot, font=fonte('Regular', int(1.5 * u)), fill=MUTED)
            vtxt = br(val) + '°'
            d.text((PW - m, cy), vtxt, font=fonte('SemiBold', int(1.6 * u)), fill=TINTA, anchor='ra')
        # dica
        al = r.get('alertas') if r else None
        dica = ('Ajustar: ' + al[0]) if al else ('Boa execução' if r else '')
        y3 = int(91 * u)
        if dica:
            d.text((m, y3), dica, font=fonte('SemiBold', int(1.6 * u)), fill=VERMELHO if al else VERDE)
        d.text((m, int(96.2 * u)), self.marca, font=fonte('Regular', int(1.25 * u)), fill=MUTED)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ----------------------------------------------------------------------------- vídeo
def janela_series(t, reps, margem=0.7):
    """Trecho do vídeo com o exercício: de pouco antes da 1ª repetição a pouco depois da última."""
    if not reps:
        return float(t[0]), float(t[-1])
    return max(float(t[0]), reps[0]['ini'] - margem), min(float(t[-1]), reps[-1]['fim'] + margem)


def video_treinador(video, D, res, E, ex, ao_vivo, vel, ponto_id, caminho, lento=None, marca='Estimativa por vídeo', foco='tronco', cortar=True):
    W, H, t, fps = D['W'], D['H'], D['t'], D['fps']
    PW = max(int(0.85 * min(W, H)), 440)
    if H < 760:                      # painel precisa de altura para ficar legível
        esc = 760 / H
    else:
        esc = 1.0
    Ho = int(round(H * esc / 2) * 2)
    Wv = int(round(W * esc / 2) * 2)
    PW = int(round(max(int(0.85 * min(Wv, Ho)), 440) / 2) * 2)
    jan = janela_series(t, res['reps']) if cortar else (float(t[0]), float(t[-1]))
    painel = Painel(PW, Ho, E, res, vel, ao_vivo, t, ex, marca, foco, jan)
    f0, f1 = painel.f_jan
    POSE = D.get('p2s', D['p2'])        # pose suavizada para o desenho acompanhar sem tremer
    ref = res.get('tronco_ref')
    lado = res['lado_i']
    reps = res['reps']
    fase = np.full(len(t), '', object)
    for r in reps:
        fase[r['i_ini']:r['i_fin']] = E['flexa']
        fase[r['i_fin']:r['i_fout'] + 1] = 'pausa'
        fase[r['i_fout'] + 1:r['i_fim'] + 1] = E['estende']
    rep_de = np.full(len(t), -1)
    for k, r in enumerate(reps):
        rep_de[r['i_ini']:r['i_fim'] + 1] = k
    # linha de prumo no meio do pé (referência para o caminho da barra)
    s = lado
    meio_pe = np.nanmedian((D['p2'][:, 29 + s, 0] + D['p2'][:, 31 + s, 0]) / 2) * esc
    pe_y = np.nanmedian(np.maximum(D['p2'][:, 29 + s, 1], D['p2'][:, 31 + s, 1])) * esc
    filtro = ['-vf', f'setpts={1 / lento:.4f}*PTS'] if lento else []
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{Wv + PW}x{Ho}', '-r', f'{fps:.3f}',
           '-i', '-', *filtro, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(caminho)]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    esp = max(3, Wv // 140)
    for f in range(len(t)):
        ok, img = cap.read()
        if not ok:
            break
        if f < f0:
            continue
        if f >= f1:
            break
        img = cv2.resize(img, (Wv, Ho), interpolation=cv2.INTER_AREA)
        img = cv2.addWeighted(img, 0.82, np.zeros_like(img), 0, 0)      # escurece um pouco para as linhas saltarem
        P = POSE[f] * esc
        vis = D['vis'][f]
        if ex in ('agacha', 'stiff') and np.isfinite(meio_pe):
            linha_pontilhada(img, (meio_pe, int(Ho * 0.08)), (meio_pe, pe_y), (200, 200, 200), max(1, esp // 3), esp * 3)
        k = rep_de[f]
        if k >= 0 and vis[ponto_id] > 0.4:       # caminho da barra na repetição atual
            for g in range(reps[k]['i_ini'], f + 1, max(1, int(fps / 15))):
                if D['vis'][g, ponto_id] > 0.4 and np.isfinite(D['p2'][g, ponto_id]).all():
                    q = D['p2'][g, ponto_id] * esc
                    cv2.circle(img, (int(q[0]), int(q[1])), max(2, esp // 2), BRANCO, -1, cv2.LINE_AA)
        ruim = k >= 0 and bool(reps[k].get('alertas'))
        if foco == 'tronco' and ref is not None and vis[11 + s] > 0.4 and vis[23 + s] > 0.4 and np.isfinite(P[[11 + s, 23 + s]]).all():
            # linha-fantasma: onde o tronco deveria estar (sua inclinação média), saindo do quadril
            qx, qy = P[23 + s]
            comp = np.linalg.norm(P[11 + s] - P[23 + s])
            lado_x = 1 if P[11 + s][0] >= qx else -1
            ex_, ey_ = qx + lado_x * comp * math.sin(math.radians(ref)), qy - comp * math.cos(math.radians(ref))
            linha_pontilhada(img, (qx, qy), (ex_, ey_), (255, 255, 255), max(2, esp // 2), esp * 2)

        esqueleto(img, P, vis, lado, CORAL if ruim else LIMA, esp)
        if foco == 'tronco' and ref is not None and vis[11 + s] > 0.4 and vis[23 + s] > 0.4 and np.isfinite(P[[11 + s, 23 + s]]).all():
            atual_t = ao_vivo['tronco'][f]      # tronco mais grosso, colorido pelo desvio da sua média
            dev = abs(atual_t - ref) if np.isfinite(atual_t) else 0
            cor_t = LIMA if dev < 5 else (60, 200, 245) if dev < 10 else CORAL
            a_, b_ = (int(P[23 + s][0]), int(P[23 + s][1])), (int(P[11 + s][0]), int(P[11 + s][1]))
            cv2.line(img, a_, b_, (20, 20, 20), esp + 8, cv2.LINE_AA)
            cv2.line(img, a_, b_, cor_t, esp + 3, cv2.LINE_AA)
            for pnt in (a_, b_):
                cv2.circle(img, pnt, esp + 3, (25, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(img, pnt, esp + 1, BRANCO, -1, cv2.LINE_AA)
        if vis[ponto_id] > 0.4 and np.isfinite(P[ponto_id]).all():
            cv2.circle(img, (int(P[ponto_id][0]), int(P[ponto_id][1])), esp * 3, CIANO, max(2, esp // 2), cv2.LINE_AA)
        cv2.putText(img, f'{f + 1:04d}', (12, Ho - 14), cv2.FONT_HERSHEY_SIMPLEX, Ho / 1600, (200, 200, 200), 1, cv2.LINE_AA)
        quadro = np.hstack([img, painel.quadro(f, fase[f])])
        pr.stdin.write(quadro.tobytes())
    cap.release()
    pr.stdin.close()
    pr.wait()
