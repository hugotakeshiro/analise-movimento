# Análise de série por vídeo - trecho para bot em Python com aiogram 3.
# Cole no arquivo principal e inclua o router ANTES do router que manda texto para a IA.
import json, datetime, os
from aiogram import Router, F, Bot
from aiogram.filters import Command
from aiogram.types import Message, KeyboardButton, ReplyKeyboardMarkup, WebAppInfo

ANALISE_URL = "https://hugotakeshiro.github.io/analise-movimento/?envio=bot"
ARQUIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analises_serie.jsonl")
HUGO_CHAT_ID = os.environ.get("HUGO_CHAT_ID")  # opcional
analise_router = Router()

@analise_router.message(Command("analise"))
async def analise(message: Message):
    teclado = ReplyKeyboardMarkup(keyboard=[[KeyboardButton(text="Analisar série", web_app=WebAppInfo(url=ANALISE_URL))]],
                                  resize_keyboard=True, one_time_keyboard=True)
    await message.answer("Toque em Analisar série, escolha o vídeo gravado de perfil e, no fim, toque em Enviar ao bot.", reply_markup=teclado)

@analise_router.message(F.web_app_data)
async def recebe_analise(message: Message, bot: Bot):
    try:
        dados = json.loads(message.web_app_data.data)
    except Exception:
        await message.answer("Não consegui ler a análise. Tente enviar de novo.")
        return
    user = message.from_user
    registro = {"recebido_em": datetime.datetime.now().isoformat(timespec="seconds"), "chat_id": message.chat.id,
                "usuario": user.full_name if user else None, **dados}
    with open(ARQUIVO, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")
    await message.answer(f"Recebi sua análise: {len(dados.get('reps') or [])} repetições. Obrigado!")
    if HUGO_CHAT_ID and str(message.chat.id) != str(HUGO_CHAT_ID):
        texto = dados.get("resumo") or json.dumps(dados, ensure_ascii=False)[:3500]
        await bot.send_message(int(HUGO_CHAT_ID), f"Análise de {user.full_name if user else 'cliente'}:\n{texto}")

# No arquivo principal: dp.include_router(analise_router)  (antes dos outros routers)
