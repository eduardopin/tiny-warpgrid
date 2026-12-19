# Conectar Alexa Echo diretamente ao Gemma / Llama local no KickPi K2B

Por padrão, parear a Alexa via **Bluetooth** usa a Echo Dot como **alto-falante** (o K2B fala nela). Para que você diga **"Alexa, pergunta pro Gemma..."** e a própria Alexa consulte seu modelo local no KickPi K2B (e ainda controle a K2 Plus, TV TCL, YouTube e clima), use o endpoint **`POST /api/alexa`** já embutido no K2B + **Tailscale Funnel** (HTTPS gratuito, sem abrir porta no roteador).

## Passo 1 — Expor HTTPS seguro no KickPi K2B (1 comando, grátis)
No K2B (depois de aprovar o login do Tailscale):
```bash
sudo tailscale funnel --bg 8080
```
Isso gera uma URL HTTPS fixa do tipo:
`https://kickpi-k2b-v2.<seu-tailnet>.ts.net/api/alexa`

## Passo 2 — Criar sua Skill pessoal (grátis, 3 min, nunca precisa publicar)
1. Acesse [developer.amazon.com/alexa/console/ask](https://developer.amazon.com/alexa/console/ask) com a **mesma conta Amazon da sua Echo Dot**.
2. Clique em **Create Skill**:
   - Nome: `Gemma Local`
   - Idioma: **Portuguese (BR)**
   - Model: **Custom** · Hosting: **Provision your own** · Template: **Start from scratch**
3. Em **Invocation -> Skill Invocation Name**, coloque: `gemma` (ou `casa local`).
4. Em **Interaction Model -> JSON Editor**, cole o JSON abaixo e clique em **Save** + **Build Model**:
```json
{
  "interactionModel": {
    "languageModel": {
      "invocationName": "gemma",
      "intents": [
        {
          "name": "AskLocalAIIntent",
          "slots": [
            { "name": "query", "type": "AMAZON.SearchQuery" }
          ],
          "samples": [
            "{query}",
            "pergunta {query}",
            "me diz {query}",
            "faz {query}"
          ]
        },
        { "name": "AMAZON.CancelIntent", "samples": [] },
        { "name": "AMAZON.HelpIntent", "samples": [] },
        { "name": "AMAZON.StopIntent", "samples": [] }
      ]
    }
  }
}
```
5. Em **Endpoint -> Service Endpoint Type**, marque **HTTPS**:
   - **Default Region**: `https://kickpi-k2b-v2.<seu-tailnet>.ts.net/api/alexa`
   - **SSL certificate type**: *My development endpoint is a sub-domain of a domain that has a wildcard certificate from a certificate authority* (compatível com Let's Encrypt do Tailscale Funnel!).
   - Clique em **Save Endpoints**.
6. Na aba **Test**, ative **Development** — imediatamente a sua Echo Dot física já reconhece!

## Como usar por voz na Echo Dot
- *"Alexa, abre Gemma"* -> entra em modo conversa contínua com seu modelo local no K2B!
- *"Alexa, pede pro Gemma como está a impressora K2 Plus"* -> responde na hora!
- *"Alexa, pede pro Gemma colocar jazz no YouTube na TV"* -> liga o YouTube na TV TCL!
- **Proteção contra timeout de 8s da Alexa**: se uma pergunta complexa no Gemma levar mais de `6,4 s`, a Alexa confirma na hora e o K2B termina em background e **fala a resposta completa via Bluetooth (`bluealsa`) na sua Echo Dot!**
