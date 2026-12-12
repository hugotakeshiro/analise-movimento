# Análise de série por vídeo - trecho para bot em Python com python-telegram-bot (versão 20 ou mais nova).
# Cole no arquivo principal do bot e registre os dois handlers ANTES do handler de texto que chama a IA.
import json, datetime, os
from telegram import Update, KeyboardButton, ReplyKeyboardMarkup, WebAppInfo
from telegram.ext import CommandHandler, MessageHandler, ContextTypes, filters

ANALISE_URL = "https://hugotakeshiro.github.io/analise-movimento/?envio=bot"
ARQUIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analises_serie.jsonl")
HUGO_CHAT_ID = os.environ.get("HUGO_CHAT_ID")  # opcional: seu chat id, para receber as análises dos clientes

async def analise(update: Update, context: ContextTypes.DEFAULT_TYPE):
    botao = KeyboardButton("Analisar série", web_app=WebAppInfo(url=ANALISE_URL))
    await update.message.reply_text(
        "Toque em Analisar série, escolha o vídeo gravado de perfil e, no fim, toque em Enviar ao bot.",
        reply_markup=ReplyKeyboardMarkup([[botao]], resize_keyboard=True, one_time_keyboard=True))

async def recebe_analise(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.effective_message
    try:
        dados = json.loads(msg.web_app_data.data)
    except Exception:
        await msg.reply_text("Não consegui ler a análise. Tente enviar de novo.")
        return
    user = update.effective_user
    registro = {"recebido_em": datetime.datetime.now().isoformat(timespec="seconds"),
                "chat_id": update.effective_chat.id,
                "usuario": user.full_name if user else None, **dados}
    with open(ARQUIVO, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")
    reps = dados.get("reps") or []
    await msg.reply_text(f"Recebi sua análise: {len(reps)} repetições. Obrigado!")
    if HUGO_CHAT_ID and str(update.effective_chat.id) != str(HUGO_CHAT_ID):
        texto = dados.get("resumo") or json.dumps(dados, ensure_ascii=False)[:3500]
        quem = user.full_name if user else "cliente"
        await context.bot.send_message(chat_id=int(HUGO_CHAT_ID), text=f"Análise de {quem}:\n{texto}")

# Onde o bot monta a Application (app = ApplicationBuilder()...build()), adicione ANTES dos outros handlers:
# app.add_handler(CommandHandler("analise", analise))
# app.add_handler(MessageHandler(filters.StatusUpdate.WEB_APP_DATA, recebe_analise))
