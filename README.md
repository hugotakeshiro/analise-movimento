# Análise de série por vídeo

Página que analisa no próprio celular um vídeo de uma série de exercício filmada de perfil (agachamento, rosca, flexão de braço, stiff). Conta as repetições, estima a flexão da articulação, o tempo de descida e de subida e a perda de ritmo no fim da série. O vídeo não sai do aparelho: só o resumo em texto é enviado.

- Endereço (com o GitHub Pages ligado): https://hugotakeshiro.github.io/analise-movimento/
- Para o botão de teclado do bot (envio direto do resumo): https://hugotakeshiro.github.io/analise-movimento/?envio=bot
- Código para o bot do Telegram: pasta `bot/` (Python com python-telegram-bot ou aiogram 3, e Node.js).
- Modelo de pose: MediaPipe Pose Landmarker (lite), rodando no navegador.

Estimativa com uma câmera só: o ângulo pode errar de 3 a 11 graus e só é confiável filmando de perfil.
