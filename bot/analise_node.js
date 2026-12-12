// Análise de série por vídeo - trecho para bot em Node.js.
// Serve para node-telegram-bot-api (bot.onText / bot.on). Para Telegraf, veja o fim do arquivo.
const fs = require('fs');
const path = require('path');
const ANALISE_URL = 'https://hugotakeshiro.github.io/analise-movimento/?envio=bot';
const ARQUIVO = path.join(__dirname, 'analises_serie.jsonl');
const HUGO_CHAT_ID = process.env.HUGO_CHAT_ID; // opcional

function registrarAnalise(bot) {
  bot.onText(/^\/analise/, (msg) => {
    bot.sendMessage(msg.chat.id, 'Toque em Analisar série, escolha o vídeo gravado de perfil e, no fim, toque em Enviar ao bot.', {
      reply_markup: { keyboard: [[{ text: 'Analisar série', web_app: { url: ANALISE_URL } }]], resize_keyboard: true, one_time_keyboard: true }
    });
  });
  bot.on('message', async (msg) => {
    if (!msg.web_app_data) return; // só trata o resumo vindo da página
    let dados;
    try { dados = JSON.parse(msg.web_app_data.data); } catch (e) { return bot.sendMessage(msg.chat.id, 'Não consegui ler a análise. Tente enviar de novo.'); }
    const nome = [msg.from && msg.from.first_name, msg.from && msg.from.last_name].filter(Boolean).join(' ') || 'cliente';
    const registro = { recebido_em: new Date().toISOString(), chat_id: msg.chat.id, usuario: nome, ...dados };
    fs.appendFileSync(ARQUIVO, JSON.stringify(registro) + '\n', 'utf8');
    await bot.sendMessage(msg.chat.id, `Recebi sua análise: ${(dados.reps || []).length} repetições. Obrigado!`);
    if (HUGO_CHAT_ID && String(msg.chat.id) !== String(HUGO_CHAT_ID)) {
      await bot.sendMessage(HUGO_CHAT_ID, `Análise de ${nome}:\n${dados.resumo || JSON.stringify(dados).slice(0, 3500)}`);
    }
  });
}
module.exports = { registrarAnalise };
// Uso (node-telegram-bot-api): depois de criar o bot, chame registrarAnalise(bot).
// IMPORTANTE: no handler que manda mensagens para a IA, ignore mensagens com msg.web_app_data.

// Telegraf, equivalente:
// bot.command('analise', ctx => ctx.reply('Toque em Analisar série...', { reply_markup: { keyboard: [[{ text: 'Analisar série', web_app: { url: ANALISE_URL } }]], resize_keyboard: true, one_time_keyboard: true } }));
// bot.on('web_app_data', ctx => { const dados = JSON.parse(ctx.webAppData.data.text()); /* gravar como acima */ });
// Registre os dois ANTES de bot.on('text', ...) da IA.
