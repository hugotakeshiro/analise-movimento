# Análise de série por vídeo

Página que analisa no próprio celular um vídeo de uma série de exercício filmada de perfil (agachamento, rosca, flexão de braço, stiff). Conta as repetições, estima a flexão da articulação, o tempo de descida e de subida e a perda de ritmo no fim da série. O vídeo não sai do aparelho: só o resumo em texto é enviado.

- Endereço (com o GitHub Pages ligado): https://hugotakeshiro.github.io/analise-movimento/
- Para o botão de teclado do bot (envio direto do resumo): https://hugotakeshiro.github.io/analise-movimento/?envio=bot
- Código para o bot do Telegram: pasta `bot/` (Python com python-telegram-bot ou aiogram 3, e Node.js).
- Modelo de pose: MediaPipe Pose Landmarker (lite), rodando no navegador.

Estimativa com uma câmera só: o ângulo pode errar de 3 a 11 graus e só é confiável filmando de perfil.

## Versão 2 (dez/2026)

- Modelo de pose: tenta o *full* do servidor do Google e cai para o *lite* local sem internet boa. O script do chat usa o *heavy* (`models/pose_landmarker_heavy.task`).
- Sinal limpo com filtro de Hampel (tira saltos do esqueleto) e Butterworth passa-baixa de fase zero a 4 Hz (Winter, *Biomechanics and Motor Control of Human Movement*, 4ª ed., 2009).
- Contagem por picos com proeminência, com repetições parciais marcadas; fases de descida, pausa e subida; velocidade angular da fase concêntrica e perda de velocidade ao longo da série.
- Segue uma pessoa só (a maior do vídeo), mesmo com outras pessoas ao fundo.
- Lado escolhido pela profundidade (o mais perto da câmera); vista da câmera detectada (perfil, oblíqua, frente) com aviso de confiabilidade e ângulo 3D quando não está de perfil.
- `chat/analisar.py` + `chat/visual.py`: velocidade da barra em m/s (calibrada pela altura do aluno), perda de velocidade e "vídeo do treinador" com esqueleto e painel lateral. Versão para rodar fora do navegador, com vídeo anotado (esqueleto, arco do ângulo, trajetória), câmera lenta, CSV quadro a quadro, imagem do fundo da 1ª × última repetição e comparação com análise anterior.

Referências de código aberto usadas como guia (nenhum código copiado): Kinovea (kinovea.org), Sports2D (Pagnon & Kim, 2024, *JOSS* 9(101):6849), FormCheck (github.com/ctsc/FormCheck), OpenCap (Uhlrich et al., 2023, *PLOS Comput Biol* 19(10):e1011462).

### Página: velocidade e vídeo do treinador (dez/2026)

- Campo opcional de altura: com ele, a página mede a velocidade em m/s (quadril no agachamento, mão na rosca e no terra/stiff, ombro na flexão), o percurso em cm e a perda de velocidade da repetição mais rápida para a última (Sánchez-Medina & González-Badillo, 2011, *Med Sci Sports Exerc* 43(9):1725-34).
- "Vídeo do treinador" depois da análise: esqueleto verde-limão (vermelho na repetição com alerta), marcadores 1-2-3, caminho pontilhado da carga, linha de prumo e painel lateral. "Salvar vídeo" grava o resultado no aparelho (MP4 no iPhone; WebM em alguns Android).
- Correções: buracos de detecção não partem mais uma repetição em duas; parciais no começo/fim do vídeo são descartadas; o tempo do modelo continua crescendo entre vídeos analisados em sequência.
