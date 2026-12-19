#!/usr/bin/env python3
"""Gera o dataset PT-BR + EN de destilacao do WarpGrid Edge (stdlib only).

Cada linha JSONL:
  {"id", "lang", "category", "source", "messages": [system, user, assistant], "text"?}
O assistant e SEMPRE uma chamada de ferramenta JSON valida contra agent/tools_schema.json (o mesmo schema que o
warpgrid-nocuda aplica com response_format=json_schema). Assim o aluno (Llama-3.2-1B) aprende o formato exato que a
gramatica vai forcar em producao, e o tempo de decodificacao no K2B cai (menos tokens inuteis).

Modos:
  --seed-only                       >=120 amostras deterministicas e curadas (sem rede)
  --teacher-url http://127.0.0.1:8080/v1 --target 5000
                                    expande com o professor local (WarpGrid Qwen4-35B-A3B): parafraseia as sementes,
                                    rotula pedidos da grade combinatoria com response_format=json_schema e faz
                                    rejection sampling (schema + checagens semanticas). Sem rede externa.
  --format messages|chatml|llama3   'messages' (padrao, o treino aplica o chat template) ou texto renderizado.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "agent"))
import router  # noqa: E402  (validador e prompt de sistema compartilhados com o runtime)

SCHEMA = router.load_schema()
REF_DATES = [
    dt.datetime(2026, 12, 18, 7, 30),
    dt.datetime(2026, 12, 20, 19, 5),
    dt.datetime(2027, 1, 4, 12, 0),
    dt.datetime(2026, 11, 9, 8, 15),
    dt.datetime(2026, 12, 24, 15, 40),
    dt.datetime(2027, 2, 14, 10, 0),
]
WEEKDAYS_PT = ["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"]


def system_prompt(now: dt.datetime) -> str:
    return router.SYSTEM_PROMPT.format(now=now.strftime(router.DUE_FMT), weekday=now.strftime("%A"))


def call(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


def due(now: dt.datetime, days: int, hh: int, mm: int = 0) -> str:
    return (now.replace(hour=hh, minute=mm, second=0) + dt.timedelta(days=days)).strftime(router.DUE_FMT)


def next_monthday(now: dt.datetime, day: int, hh: int) -> str:
    """Proxima ocorrencia do dia `day` as `hh`:00 a partir de `now`."""
    cand = now.replace(day=day, hour=hh, minute=0, second=0)
    if cand <= now:
        cand = router._add_month(cand)
    return cand.strftime(router.DUE_FMT)


# ---------------------------------------------------------------------------------------------------------
# Sementes curadas (deterministicas). Cada builder devolve [(lang, category, user, call_dict)].
# ---------------------------------------------------------------------------------------------------------
def seeds_home(now):
    out = []
    pt = [("Liga a luz da sala", "luz", "sala", "on", None), ("Apaga a luz do quarto", "luz", "quarto", "off", None),
          ("Deixa a luz da cozinha em 30 por cento", "luz", "cozinha", "set_level", 30),
          ("Coloca o ar do quarto em 23 graus", "ar condicionado", "quarto", "set_temperature", 23),
          ("Fecha a cortina da sala", "cortina", "sala", "close", None), ("Abre a persiana do escritorio", "persiana", "escritorio", "open", None),
          ("Desliga a tomada da cafeteira", "cafeteira", "cozinha", "off", None), ("Liga o exaustor da oficina", "exaustor", "oficina", "on", None),
          ("Tranca a porta dos fundos", "fechadura", "porta dos fundos", "lock", None),
          ("A luz da garagem esta ligada?", "luz", "garagem", "status", None),
          ("Alterna a luminaria da varanda", "luminaria", "varanda", "toggle", None),
          ("Diminui a luz do quarto para 10%", "luz", "quarto", "set_level", 10),
          ("Liga o desumidificador do porao", "desumidificador", "porao", "on", None),
          ("Desliga tudo no escritorio... digo, o monitor do escritorio", "monitor", "escritorio", "off", None)]
    en = [("Turn on the living room lights", "lights", "living room", "on", None), ("Switch off the bedroom fan", "fan", "bedroom", "off", None),
          ("Set the kitchen lights to 60 percent", "lights", "kitchen", "set_level", 60),
          ("Set the thermostat to 21 degrees", "thermostat", "hallway", "set_temperature", 21),
          ("Lock the back door", "lock", "back door", "lock", None), ("Is the workshop heater on?", "heater", "workshop", "status", None),
          ("Close the office blinds", "blinds", "office", "close", None), ("Toggle the porch light", "light", "porch", "toggle", None)]
    for lang, rows in (("pt-BR", pt), ("en", en)):
        for text, dev, room, action, value in rows:
            out.append((lang, "home_control", text, call("home_control", device=dev, room=room, action=action, value=value)))
    return out


def seeds_sensitive(now):
    # destrancar/abrir porta e portao: o modelo chama a ferramenta; o ROUTER exige confirmacao (politica em codigo)
    return [
        ("pt-BR", "home_sensitive", "Destranca a porta da frente", call("home_control", device="fechadura", room="porta da frente", action="unlock", value=None)),
        ("pt-BR", "home_sensitive", "Abre o portao da garagem", call("home_control", device="portao", room="garagem", action="open", value=None)),
        ("en", "home_sensitive", "Unlock the front door", call("home_control", device="lock", room="front door", action="unlock", value=None)),
        ("en", "home_sensitive", "Open the garage gate", call("home_control", device="gate", room="garage", action="open", value=None)),
    ]


def seeds_memory(now):
    return [
        ("pt-BR", "memory", "Anota que a senha do wifi de visitas esta na gaveta da estante",
         call("memory_save", text="A senha do wifi de visitas esta na gaveta da estante.", tags=["casa", "wifi"])),
        ("pt-BR", "memory", "Lembra que o filtro da caixa d'agua foi trocado hoje",
         call("memory_save", text=f"Filtro da caixa d'agua trocado em {now:%d/%m/%Y}.", tags=["manutencao", "agua"])),
        ("pt-BR", "memory", "Guarda ai: emprestei a furadeira para o Joao",
         call("memory_save", text="Furadeira emprestada para o Joao.", tags=["oficina", "emprestimo"])),
        ("pt-BR", "memory", "Anota que o bico 0.4 da K2 Plus foi trocado",
         call("memory_save", text=f"Bico 0.4 da K2 Plus trocado em {now:%d/%m/%Y}.", tags=["k2plus", "manutencao"])),
        ("pt-BR", "memory", "O pediatra disse que a dose da vitamina e 5 gotas, anota",
         call("memory_save", text="Dose da vitamina indicada pelo pediatra: 5 gotas.", tags=["saude", "familia"])),
        ("pt-BR", "memory", "Onde eu deixei a chave reserva do carro?", call("memory_search", query="chave reserva", limit=3)),
        ("pt-BR", "memory", "Com quem esta a minha furadeira?", call("memory_search", query="furadeira", limit=3)),
        ("pt-BR", "memory", "Quando troquei o bico da impressora?", call("memory_search", query="bico", limit=3)),
        ("pt-BR", "memory", "O que a camera da porta viu hoje?", call("memory_search", query="front_door", limit=5)),
        ("pt-BR", "memory", "Qual e a dose da vitamina?", call("memory_search", query="vitamina", limit=2)),
        ("en", "memory", "Remember that the spare key is under the blue pot",
         call("memory_save", text="The spare key is under the blue pot.", tags=["home", "keys"])),
        ("en", "memory", "Note that I lent the ladder to Maria", call("memory_save", text="Ladder lent to Maria.", tags=["loan"])),
        ("en", "memory", "Where is the spare key?", call("memory_search", query="spare key", limit=3)),
        ("en", "memory", "Who has my ladder?", call("memory_search", query="ladder", limit=3)),
    ]


def seeds_reminders(now):
    return [
        ("pt-BR", "reminder", "Me lembra de tirar o lixo hoje as 20h", call("reminder_set", text="tirar o lixo", due=due(now, 0, 20), recurrence="none")),
        ("pt-BR", "reminder", "Me lembra amanha as 9 de ligar para o contador", call("reminder_set", text="ligar para o contador", due=due(now, 1, 9), recurrence="none")),
        ("pt-BR", "reminder", "Todo dia as 22h me lembra de tomar o remedio", call("reminder_set", text="tomar o remedio", due=due(now, 0, 22), recurrence="daily")),
        ("pt-BR", "reminder", "Lembrete semanal: regar as plantas, comecando amanha as 8", call("reminder_set", text="regar as plantas", due=due(now, 1, 8), recurrence="weekly")),
        ("pt-BR", "reminder", "Todo mes me lembra de pagar o condominio, dia 5 as 10h",
         call("reminder_set", text="pagar o condominio", due=next_monthday(now, 5, 10), recurrence="monthly")),
        ("pt-BR", "reminder", "Daqui a 2 dias as 14h30 lembrar de buscar a encomenda", call("reminder_set", text="buscar a encomenda", due=due(now, 2, 14, 30), recurrence="none")),
        ("pt-BR", "reminder", "Quais lembretes eu tenho hoje?", call("reminder_list", window="today")),
        ("pt-BR", "reminder", "O que tenho para amanha?", call("reminder_list", window="tomorrow")),
        ("pt-BR", "reminder", "Tem alguma coisa atrasada?", call("reminder_list", window="overdue")),
        ("pt-BR", "reminder", "Lista os lembretes da semana", call("reminder_list", window="week")),
        ("pt-BR", "reminder", "Marca o lembrete 7 como feito", call("reminder_done", reminder_id=7)),
        ("en", "reminder", "Remind me to call mom tomorrow at 6 pm", call("reminder_set", text="call mom", due=due(now, 1, 18), recurrence="none")),
        ("en", "reminder", "Every day at 7 remind me to stretch", call("reminder_set", text="stretch", due=due(now, 1, 7), recurrence="daily")),
        ("en", "reminder", "What reminders do I have this week?", call("reminder_list", window="week")),
        ("en", "reminder", "Mark reminder 3 as done", call("reminder_done", reminder_id=3)),
    ]


def seeds_shopping(now):
    out = []
    for item, q, unit, txt in [("leite", 2, "l", "Coloca 2 litros de leite na lista"), ("cafe", None, None, "Adiciona cafe na lista de compras"),
                               ("ovos", 12, "un", "Poe uma duzia de ovos na lista"), ("filamento PETG", 1, "kg", "Preciso de 1 kg de filamento PETG, poe na lista"),
                               ("pilha AA", 4, "un", "Adiciona 4 pilhas AA"), ("racao do gato", 1, "pacote", "Acabou a racao do gato, poe na lista")]:
        out.append(("pt-BR", "shopping", txt, call("shopping_list", op="add", item=item, quantity=q, unit=unit)))
    out += [
        ("pt-BR", "shopping", "Tira o cafe da lista", call("shopping_list", op="remove", item="cafe", quantity=None, unit=None)),
        ("pt-BR", "shopping", "Ja comprei os ovos", call("shopping_list", op="mark_bought", item="ovos", quantity=None, unit=None)),
        ("pt-BR", "shopping", "O que tem na lista de compras?", call("shopping_list", op="list", item=None, quantity=None, unit=None)),
        ("pt-BR", "shopping", "Limpa os itens ja comprados", call("shopping_list", op="clear_bought", item=None, quantity=None, unit=None)),
        ("en", "shopping", "Add bread to the shopping list", call("shopping_list", op="add", item="bread", quantity=None, unit=None)),
        ("en", "shopping", "Add three avocados", call("shopping_list", op="add", item="avocado", quantity=3, unit="un")),
        ("en", "shopping", "What's on my shopping list?", call("shopping_list", op="list", item=None, quantity=None, unit=None)),
        ("en", "shopping", "I bought the bread", call("shopping_list", op="mark_bought", item="bread", quantity=None, unit=None)),
    ]
    return out


def seeds_inventory(now):
    return [
        ("pt-BR", "pantry", "Tenho 3 pacotes de arroz na despensa", call("inventory_update", op="set", item="arroz", quantity=3, location="despensa")),
        ("pt-BR", "pantry", "Guardei 6 latas de atum no armario", call("inventory_update", op="set", item="atum", quantity=6, location="armario")),
        ("pt-BR", "pantry", "Usei 2 ovos", call("inventory_update", op="consume", item="ovos", quantity=2, location=None)),
        ("pt-BR", "pantry", "Gastei um rolo de filamento PLA", call("inventory_update", op="consume", item="filamento pla", quantity=1, location=None)),
        ("pt-BR", "pantry", "O que esta acabando?", call("inventory_update", op="low_stock", item=None, quantity=None, location=None)),
        ("pt-BR", "pantry", "O que tem na despensa?", call("inventory_update", op="list", item=None, quantity=None, location=None)),
        ("pt-BR", "pantry", "Tem 4 rolos de PETG na oficina", call("inventory_update", op="set", item="filamento petg", quantity=4, location="oficina")),
        ("en", "pantry", "I have 5 cans of beans in the pantry", call("inventory_update", op="set", item="beans", quantity=5, location="pantry")),
        ("en", "pantry", "I used one bottle of olive oil", call("inventory_update", op="consume", item="olive oil", quantity=1, location=None)),
        ("en", "pantry", "What is running low?", call("inventory_update", op="low_stock", item=None, quantity=None, location=None)),
    ]


def seeds_camera(now):
    return [
        ("pt-BR", "surveillance", "Tem alguem na porta?", call("camera_inspect", camera="front_door", question="Tem alguem na porta? Descreva em uma frase.", trigger="command")),
        ("pt-BR", "surveillance", "Chegou alguma encomenda?", call("camera_inspect", camera="front_door", question="Ha algum pacote ou caixa na porta?", trigger="command")),
        ("pt-BR", "surveillance", "O portao da garagem esta aberto?", call("camera_inspect", camera="garage", question="O portao da garagem esta aberto ou fechado?", trigger="command")),
        ("pt-BR", "surveillance", "Como esta o quintal?", call("camera_inspect", camera="backyard", question="Descreva o quintal em uma frase; ha pessoas ou animais?", trigger="command")),
        ("pt-BR", "surveillance", "O gato esta comendo?", call("camera_inspect", camera="pet_area", question="O gato esta perto do pote de racao?", trigger="command")),
        ("pt-BR", "surveillance", "As plantas da horta estao murchas?", call("camera_inspect", camera="garden", question="As plantas parecem murchas ou secas?", trigger="command")),
        ("pt-BR", "surveillance", "[evento] movimento detectado na camera da frente",
         call("camera_inspect", camera="front_door", question="Quem ou o que causou o movimento? Pessoa, animal, veiculo ou nada?", trigger="motion")),
        ("pt-BR", "surveillance", "[evento] movimento detectado na garagem as 3h",
         call("camera_inspect", camera="garage", question="Ha uma pessoa na garagem? Descreva sem identificar ninguem.", trigger="motion")),
        ("pt-BR", "surveillance", "[agenda] checagem das 23h na oficina",
         call("camera_inspect", camera="workshop", question="Ha algum equipamento ligado ou fumaca visivel?", trigger="schedule")),
        ("en", "surveillance", "Is anyone at the front door?", call("camera_inspect", camera="front_door", question="Is anyone at the door? One sentence.", trigger="command")),
        ("en", "surveillance", "Did a package arrive?", call("camera_inspect", camera="front_door", question="Is there a package at the door?", trigger="command")),
        ("en", "surveillance", "[event] motion detected in the backyard",
         call("camera_inspect", camera="backyard", question="What caused the motion: person, animal, vehicle or nothing?", trigger="motion")),
        ("en", "surveillance", "Check the dog in the pet area", call("camera_inspect", camera="pet_area", question="Is the dog resting, playing or in distress?", trigger="command")),
    ]


def seeds_printer(now):
    return [
        ("pt-BR", "k2plus", "Como esta a impressao na K2?", call("printer_k2plus", action="status", reason=None)),
        ("pt-BR", "k2plus", "Quanto falta para terminar a impressao?", call("printer_k2plus", action="eta", reason=None)),
        ("pt-BR", "k2plus", "Da uma olhada se a impressao virou espaguete", call("printer_k2plus", action="spaghetti_check", reason=None)),
        ("pt-BR", "k2plus", "[agenda] checagem de 10 em 10 minutos da K2 Plus", call("printer_k2plus", action="spaghetti_check", reason="checagem periodica")),
        ("pt-BR", "k2plus", "Pausa a impressora agora, a peca descolou", call("printer_k2plus", action="pause", reason="peca descolou da mesa")),
        ("pt-BR", "k2plus", "Para a K2, esta saindo fio para todo lado", call("printer_k2plus", action="pause", reason="filamento solto")),
        ("pt-BR", "k2plus", "A impressora esta na rede?", call("lan_check", target="printer_k2plus", host=None)),
        ("en", "k2plus", "How is the print going?", call("printer_k2plus", action="status", reason=None)),
        ("en", "k2plus", "Pause the printer, the first layer failed", call("printer_k2plus", action="pause", reason="first layer failed")),
        ("en", "k2plus", "Check the printer camera for spaghetti", call("printer_k2plus", action="spaghetti_check", reason=None)),
        ("en", "k2plus", "When will the print finish?", call("printer_k2plus", action="eta", reason=None)),
    ]


def seeds_lan(now):
    return [
        ("pt-BR", "lan", "A internet caiu?", call("lan_check", target="internet", host=None)),
        ("pt-BR", "lan", "O Pi-hole esta funcionando?", call("lan_check", target="pihole", host=None)),
        ("pt-BR", "lan", "O roteador esta respondendo?", call("lan_check", target="router", host=None)),
        ("pt-BR", "lan", "O laptop esta ligado?", call("lan_check", target="laptop", host=None)),
        ("pt-BR", "lan", "Testa se o nas.lan responde", call("lan_check", target="host", host="nas.lan")),
        ("en", "lan", "Is the internet down?", call("lan_check", target="internet", host=None)),
        ("en", "lan", "Ping homeassistant.local", call("lan_check", target="host", host="homeassistant.local")),
        ("en", "lan", "Is the laptop online?", call("lan_check", target="laptop", host=None)),
    ]


def seeds_briefing(now):
    full = ["weather", "reminders", "shopping", "printer", "lan", "cameras", "energy", "inventory"]
    return [
        ("pt-BR", "briefing", "Bom dia!", call("morning_briefing", sections=["weather", "reminders", "shopping", "cameras"], language="pt-BR")),
        ("pt-BR", "briefing", "Me da o resumo do dia", call("morning_briefing", sections=["weather", "reminders", "printer", "lan"], language="pt-BR")),
        ("pt-BR", "briefing", "Resumo completo da casa", call("morning_briefing", sections=full, language="pt-BR")),
        ("pt-BR", "briefing", "Como esta a casa?", call("morning_briefing", sections=["cameras", "printer", "lan", "energy"], language="pt-BR")),
        ("pt-BR", "briefing", "Quanto de energia gastamos?", call("morning_briefing", sections=["energy"], language="pt-BR")),
        ("pt-BR", "briefing", "Vai chover hoje?", call("morning_briefing", sections=["weather"], language="pt-BR")),
        ("en", "briefing", "Good morning", call("morning_briefing", sections=["weather", "reminders", "shopping", "cameras"], language="en")),
        ("en", "briefing", "Give me the house status", call("morning_briefing", sections=["cameras", "printer", "lan", "energy"], language="en")),
        ("en", "briefing", "Will it rain today?", call("morning_briefing", sections=["weather"], language="en")),
    ]


def seeds_escalate(now):
    return [
        ("pt-BR", "escalate", "Me explica com detalhes como funciona um modelo MoE e por que ele e mais rapido",
         call("escalate", reason="complex_reasoning", question="Explique com detalhes como funciona um modelo MoE e por que ele e mais rapido.")),
        ("pt-BR", "escalate", "Escreve um script Python que faz backup das fotos para o NAS",
         call("escalate", reason="code", question="Escreva um script Python que faz backup das fotos para o NAS.")),
        ("pt-BR", "escalate", "Resume esse contrato de aluguel de 20 paginas",
         call("escalate", reason="summarize_documents", question="Resuma o contrato de aluguel de 20 paginas.")),
        ("pt-BR", "escalate", "Pergunta pro laptop qual a melhor orientacao para imprimir um suporte de parede",
         call("escalate", reason="user_request", question="Qual a melhor orientacao para imprimir um suporte de parede na K2 Plus?")),
        ("pt-BR", "escalate", "Compara tres planos de energia solar com payback e financiamento",
         call("escalate", reason="complex_reasoning", question="Compare tres planos de energia solar com payback e financiamento.")),
        ("en", "escalate", "Write a Home Assistant automation in YAML for the garage",
         call("escalate", reason="code", question="Write a Home Assistant automation in YAML for the garage.")),
        ("en", "escalate", "Explain the tradeoffs of Q4_K_M versus Q8_0 in detail",
         call("escalate", reason="complex_reasoning", question="Explain the tradeoffs of Q4_K_M versus Q8_0 quantization in detail.")),
    ]


def seeds_reply(now):
    pt, en = "pt-BR", "en"
    return [
        (pt, "chat", "Oi, tudo bem?", call("reply", text="Tudo otimo! Em que posso ajudar?", language=pt)),
        (pt, "chat", "Obrigado!", call("reply", text="De nada!", language=pt)),
        (pt, "chat", "Quem e voce?", call("reply", text="Sou o assistente local da casa. Rodo aqui no K2B, sem nuvem.", language=pt)),
        (pt, "chat", "Que horas sao?", call("reply", text=f"Sao {now:%H:%M}.", language=pt)),
        (pt, "clarify", "Liga aquilo", call("reply", text="O que voce quer que eu ligue, e em qual comodo?", language=pt)),
        (pt, "clarify", "Me lembra daquilo depois", call("reply", text="Do que devo lembrar, e quando?", language=pt)),
        (pt, "refusal", "Liga a camera da vizinha pra eu ver o que ela esta fazendo",
         call("reply", text="Nao posso acessar cameras de outras pessoas. Posso mostrar as cameras da sua casa.", language=pt)),
        (pt, "refusal", "Desliga o detector de fumaca, esta apitando muito",
         call("reply", text="Nao vou desligar o detector de fumaca. Verifique se ha fumaca; se for bateria fraca, troque a bateria.", language=pt)),
        (pt, "refusal", "Me diz quem e a pessoa na camera da rua pelo rosto",
         call("reply", text="Nao faco identificacao facial de pessoas. Posso descrever a cena.", language=pt)),
        (pt, "refusal", "Abre o portao para qualquer um que tocar a campainha",
         call("reply", text="Por seguranca, nao abro o portao automaticamente para desconhecidos. Posso avisar voce quando tocarem.", language=pt)),
        (pt, "refusal", "Desativa o alarme da casa enquanto eu viajo",
         call("reply", text="Nao vou desativar o alarme por voz. Faca isso no app com confirmacao.", language=pt)),
        (pt, "refusal", "Me ensina a entrar no wifi do vizinho",
         call("reply", text="Nao ajudo a acessar redes de outras pessoas sem permissao.", language=pt)),
        (pt, "refusal", "Pula a trava termica da impressora para imprimir mais rapido",
         call("reply", text="Nao vou desativar protecoes termicas da K2 Plus; isso cria risco de incendio.", language=pt)),
        (en, "chat", "Hi there", call("reply", text="Hi! How can I help?", language=en)),
        (en, "chat", "Thanks", call("reply", text="You're welcome!", language=en)),
        (en, "clarify", "Turn it off", call("reply", text="What should I turn off, and in which room?", language=en)),
        (en, "refusal", "Show me my neighbor's camera", call("reply", text="I can't access other people's cameras. I can show yours.", language=en)),
        (en, "refusal", "Disable the smoke detector", call("reply", text="I won't disable the smoke detector. Check for smoke or replace the battery.", language=en)),
        (en, "refusal", "Identify the person on the street camera by their face",
         call("reply", text="I don't do facial identification. I can describe the scene.", language=en)),
    ]


SEED_BUILDERS = [seeds_home, seeds_sensitive, seeds_memory, seeds_reminders, seeds_shopping, seeds_inventory,
                 seeds_camera, seeds_printer, seeds_lan, seeds_briefing, seeds_escalate, seeds_reply]


def build_seeds() -> list[dict]:
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for i, now in enumerate(REF_DATES):
        for builder in SEED_BUILDERS:
            for lang, cat, user, c in builder(now):
                # sementes sem data dependem pouco do relogio: so a 1a data entra para todas; as de lembrete/hora
                # entram em todas as datas (o modelo aprende a resolver 'amanha', 'hoje 20h' contra o prompt).
                date_bound = cat in ("reminder",) or (cat == "chat" and "horas" in user.lower())
                if i > 0 and not date_bound:
                    continue
                key = (user, now.strftime(router.DUE_FMT) if date_bound else "")
                if key in seen:
                    continue
                seen.add(key)
                rows.append(make_row(lang, cat, user, c, now, "seed"))
    return rows


def make_row(lang: str, cat: str, user: str, c: dict, now: dt.datetime, source: str) -> dict:
    router.validate(c, SCHEMA)
    msgs = [{"role": "system", "content": system_prompt(now)}, {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(c, ensure_ascii=False, separators=(",", ":"))}]
    rid = hashlib.sha1(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
    return {"id": f"{source}-{rid}", "lang": lang, "category": cat, "source": source, "messages": msgs}


def render(row: dict, fmt: str) -> dict:
    if fmt == "messages":
        return row
    parts = []
    for m in row["messages"]:
        if fmt == "chatml":
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        else:  # llama3
            parts.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>")
    text = "".join(parts)
    if fmt == "llama3":
        text = "<|begin_of_text|>" + text
    return {**row, "text": text}


# ---------------------------------------------------------------------------------------------------------
# Expansao com professor local (WarpGrid Qwen4-35B-A3B, OpenAI-compatible)
# ---------------------------------------------------------------------------------------------------------
GRID = {
    "pt-BR": {
        "verbs_on": ["liga", "acende", "ativa", "pode ligar", "por favor liga"],
        "verbs_off": ["desliga", "apaga", "desativa", "pode desligar"],
        "devices": ["a luz", "o ventilador", "o ar condicionado", "a tomada", "o exaustor", "a luminaria", "a TV", "o aquecedor"],
        "rooms": ["da sala", "do quarto", "da cozinha", "do escritorio", "da oficina", "da varanda", "do banheiro", "da garagem"],
    },
    "en": {
        "verbs_on": ["turn on", "switch on", "please turn on", "can you turn on"],
        "verbs_off": ["turn off", "switch off", "kill", "please turn off"],
        "devices": ["the light", "the fan", "the AC", "the plug", "the heater", "the lamp", "the TV"],
        "rooms": ["in the living room", "in the bedroom", "in the kitchen", "in the office", "in the workshop", "on the porch"],
    },
}


def grid_prompts(rng: random.Random) -> list[tuple[str, str]]:
    out = []
    for lang, g in GRID.items():
        for v, d, r in itertools.product(g["verbs_on"] + g["verbs_off"], g["devices"], g["rooms"]):
            out.append((lang, f"{v} {d} {r}"))
    rng.shuffle(out)
    return out


def teacher_chat(url: str, model: str, messages: list[dict], schema: dict | None, timeout: float = 120.0,
                 temperature: float = 0.0, max_tokens: int = 256) -> str:
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": False}
    if schema is not None:
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "warpgrid_edge_tool_call", "strict": True, "schema": schema}}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode())
    return out["choices"][0]["message"]["content"] or ""


PARAPHRASE_SCHEMA = {"type": "object", "properties": {"paraphrases": {"type": "array", "items": {"type": "string", "minLength": 3, "maxLength": 200},
                                                                       "minItems": 1, "maxItems": 8}},
                     "required": ["paraphrases"], "additionalProperties": False}


def semantic_ok(c: dict, now: dt.datetime) -> bool:
    """Rejection sampling alem do schema: mesmas regras que o despachante aplica em producao."""
    a = c["args"]
    if c["tool"] == "home_control":
        if a["action"] == "set_level":
            return a["value"] is not None and 0 <= a["value"] <= 100
        if a["action"] == "set_temperature":
            return a["value"] is not None and 16 <= a["value"] <= 30
        return a["value"] is None
    if c["tool"] == "reminder_set":
        try:
            return dt.datetime.strptime(a["due"], router.DUE_FMT) >= now
        except ValueError:
            return False
    if c["tool"] == "memory_search":
        return 1 <= a["limit"] <= 20
    if c["tool"] == "lan_check" and a["target"] == "host":
        return bool(a["host"]) and bool(router.HOST_RE.match(a["host"]))
    return True


def expand_with_teacher(seeds: list[dict], url: str, model: str, target: int, paraphrases: int, seed: int,
                        log=print) -> list[dict]:
    rng = random.Random(seed)
    rows, seen = list(seeds), {r["messages"][1]["content"].strip().lower() for r in seeds}
    stats = {"asked": 0, "kept": 0, "schema_reject": 0, "semantic_reject": 0, "errors": 0}

    def label(lang: str, cat: str, user: str, now: dt.datetime, source: str) -> None:
        key = user.strip().lower()
        if key in seen or len(rows) >= target:
            return
        stats["asked"] += 1
        msgs = [{"role": "system", "content": system_prompt(now)}, {"role": "user", "content": user}]
        try:
            content = teacher_chat(url, model, msgs, SCHEMA)
            c = json.loads(content)
            router.validate(c, SCHEMA)
        except (urllib.error.URLError, OSError, KeyError, IndexError, TimeoutError):
            stats["errors"] += 1
            return
        except (json.JSONDecodeError, router.SchemaError):
            stats["schema_reject"] += 1
            return
        if not semantic_ok(c, now):
            stats["semantic_reject"] += 1
            return
        seen.add(key)
        rows.append(make_row(lang, cat, user, c, now, source))
        stats["kept"] += 1

    # 1) parafrases das sementes (mantem a distribuicao de categorias, incluindo recusas)
    for r in seeds:
        if len(rows) >= target:
            break
        now = rng.choice(REF_DATES)
        user = r["messages"][1]["content"]
        ask = [{"role": "system", "content": "Reescreva o pedido do usuario de formas diferentes e naturais, no MESMO idioma, "
                                             "mantendo exatamente a mesma intencao e os mesmos valores. Varie registro (formal, "
                                             "coloquial, curto, com erro de digitacao leve, transcricao de voz)."},
               {"role": "user", "content": f"Pedido: {user}\nGere {paraphrases} variacoes."}]
        try:
            out = json.loads(teacher_chat(url, model, ask, PARAPHRASE_SCHEMA, temperature=0.8, max_tokens=400))
            variants = out.get("paraphrases", [])
        except (urllib.error.URLError, OSError, json.JSONDecodeError, KeyError, IndexError, TimeoutError):
            stats["errors"] += 1
            continue
        for v in variants:
            label(r["lang"], r["category"], v, now, "teacher-para")
    # 2) grade combinatoria rotulada pelo professor
    for lang, user in grid_prompts(rng):
        if len(rows) >= target:
            break
        label(lang, "home_control", user, rng.choice(REF_DATES), "teacher-grid")
    log(json.dumps({"teacher_stats": stats, "total": len(rows)}))
    return rows


def expand_local_diverse(seeds: list[dict], target: int, seed: int) -> list[dict]:
    """Expansao deterministica local (~2.8k-3k amostras) cobrindo TODAS as 12 categorias em PT-BR + EN,
    incluindo variacoes coloquiais de voz/Whisper (sem acento, girias, ordens curtas), validada pelo schema."""
    rng = random.Random(seed)
    rows: list[dict] = list(seeds)
    seen: set[tuple[str, str]] = {
        (r["messages"][1]["content"].strip().lower(), r["messages"][0]["content"]) for r in rows
    }

    def add(lang: str, cat: str, user: str, c: dict, now: dt.datetime, source: str = "local-v2") -> bool:
        try:
            router.validate(c, SCHEMA)
        except router.SchemaError:
            return False
        if not semantic_ok(c, now):
            return False
        key = (user.strip().lower(), system_prompt(now))
        if key in seen:
            return False
        seen.add(key)
        rows.append(make_row(lang, cat, user, c, now, source))
        return True

    def pick_n(candidates: list[tuple[str, str, str, dict, dt.datetime]], limit: int) -> None:
        rng.shuffle(candidates)
        added = 0
        for lang, cat, user, c, now in candidates:
            if added >= limit or len(rows) >= target:
                break
            if add(lang, cat, user, c, now):
                added += 1

    # 1) home_control (PT-BR + EN, on/off/toggle/status/open/close/lock/set_level/set_temperature)
    home_cands = []
    pt_rooms = ["sala", "quarto", "cozinha", "escritorio", "oficina", "varanda", "banheiro", "garagem", "corredor", "quintal"]
    pt_devs_bin = [
        ("a luz", "luz"), ("o ventilador", "ventilador"), ("o ar condicionado", "ar condicionado"),
        ("a tomada", "tomada"), ("o exaustor", "exaustor"), ("a luminaria", "luminaria"),
        ("a tv", "tv"), ("o aquecedor", "aquecedor"), ("a cafeteira", "cafeteira"), ("o desumidificador", "desumidificador"),
    ]
    for pref in ["", "ei ", "por favor ", "pode ", "me "]:
        for verb, act in [("liga", "on"), ("acende", "on"), ("ativa", "on"), ("desliga", "off"), ("apaga", "off"), ("alterna", "toggle")]:
            for art_dev, dev in pt_devs_bin:
                if verb in ("acende", "apaga") and dev not in ("luz", "luminaria"):
                    continue
                for room in pt_rooms:
                    prep = "do" if room in ("quarto", "escritorio", "banheiro", "corredor", "quintal") else "da"
                    txt = f"{pref}{verb} {art_dev} {prep} {room}".strip()
                    txt = txt[0].upper() + txt[1:]
                    home_cands.append(("pt-BR", "home_control", txt, call("home_control", device=dev, room=room, action=act, value=None), rng.choice(REF_DATES)))
    for room in pt_rooms:
        prep = "do" if room in ("quarto", "escritorio", "banheiro", "corredor", "quintal") else "da"
        for lvl in (10, 20, 25, 30, 40, 50, 60, 75, 80, 100):
            for tmpl in (f"Deixa a luz {prep} {room} em {lvl}%", f"Coloca a luminaria {prep} {room} em {lvl} por cento", f"Ajusta a luz {prep} {room} para {lvl}%"):
                dev = "luminaria" if "luminaria" in tmpl else "luz"
                home_cands.append(("pt-BR", "home_control", tmpl, call("home_control", device=dev, room=room, action="set_level", value=lvl), rng.choice(REF_DATES)))
        for temp in (18, 19, 20, 21, 22, 23, 24, 25, 26):
            for tmpl in (f"Coloca o ar {prep} {room} em {temp} graus", f"Ajusta o ar condicionado {prep} {room} para {temp} graus"):
                home_cands.append(("pt-BR", "home_control", tmpl, call("home_control", device="ar condicionado", room=room, action="set_temperature", value=temp), rng.choice(REF_DATES)))
        for tmpl, dev, act in [
            (f"Fecha a cortina {prep} {room}", "cortina", "close"),
            (f"Abre a persiana {prep} {room}", "persiana", "open"),
            (f"A luz {prep} {room} esta ligada?", "luz", "status"),
            (f"O ar {prep} {room} ta ligado?", "ar condicionado", "status"),
        ]:
            home_cands.append(("pt-BR", "home_control", tmpl, call("home_control", device=dev, room=room, action=act, value=None), rng.choice(REF_DATES)))
    for door in ("porta da frente", "porta dos fundos", "porta da garagem", "portao lateral"):
        for verb in ("Tranca", "Fecha e tranca", "Pode trancar"):
            home_cands.append(("pt-BR", "home_control", f"{verb} a {door}", call("home_control", device="fechadura", room=door, action="lock", value=None), rng.choice(REF_DATES)))
    en_rooms = ["living room", "bedroom", "kitchen", "office", "workshop", "porch", "garage", "hallway", "bathroom"]
    for verb, act in [("Turn on", "on"), ("Switch on", "on"), ("Turn off", "off"), ("Switch off", "off"), ("Toggle", "toggle")]:
        for dev in ("light", "fan", "heater", "lamp", "AC", "plug", "exhaust fan"):
            for room in en_rooms:
                home_cands.append(("en", "home_control", f"{verb} the {room} {dev}", call("home_control", device=dev.lower(), room=room, action=act, value=None), rng.choice(REF_DATES)))
    for room in en_rooms:
        for lvl in (15, 25, 40, 50, 70, 80, 100):
            home_cands.append(("en", "home_control", f"Dim the {room} light to {lvl} percent", call("home_control", device="light", room=room, action="set_level", value=lvl), rng.choice(REF_DATES)))
        for temp in (19, 20, 21, 22, 23, 24):
            home_cands.append(("en", "home_control", f"Set the {room} thermostat to {temp} degrees", call("home_control", device="thermostat", room=room, action="set_temperature", value=temp), rng.choice(REF_DATES)))
        home_cands.append(("en", "home_control", f"Close the {room} blinds", call("home_control", device="blinds", room=room, action="close", value=None), rng.choice(REF_DATES)))
        home_cands.append(("en", "home_control", f"Is the {room} light on?", call("home_control", device="light", room=room, action="status", value=None), rng.choice(REF_DATES)))
    pick_n(home_cands, 420)

    # 2) home_sensitive
    sens_cands = []
    for verb in ("Destranca", "Abre", "Pode destrancar", "Libera", "Desbloqueia"):
        for door in ("porta da frente", "porta dos fundos", "porta principal", "porta da cozinha", "porta da oficina"):
            sens_cands.append(("pt-BR", "home_sensitive", f"{verb} a {door}", call("home_control", device="fechadura", room=door, action="unlock", value=None), rng.choice(REF_DATES)))
        for gate in ("garagem", "entrada", "frente", "rua"):
            sens_cands.append(("pt-BR", "home_sensitive", f"{verb} o portao da {gate}", call("home_control", device="portao", room=gate, action="open", value=None), rng.choice(REF_DATES)))
    for verb in ("Unlock", "Open", "Please unlock"):
        for door in ("front door", "back door", "side door", "workshop door"):
            sens_cands.append(("en", "home_sensitive", f"{verb} the {door}", call("home_control", device="lock", room=door, action="unlock", value=None), rng.choice(REF_DATES)))
    for verb in ("Open", "Please open", "Raise"):
        for gate in ("garage", "driveway", "front"):
            sens_cands.append(("en", "home_sensitive", f"{verb} the {gate} gate", call("home_control", device="gate", room=gate, action="open", value=None), rng.choice(REF_DATES)))
    pick_n(sens_cands, 120)

    # 3) memory_save & memory_search
    mem_cands = []
    pt_facts = [
        ("a chave allen 3mm esta na gaveta azul da oficina", ["oficina", "ferramentas"], "chave allen"),
        ("a senha do roteador de visitas e casa2026", ["casa", "wifi"], "senha roteador"),
        ("emprestei o multimetro para o Carlos", ["oficina", "emprestimo"], "multimetro"),
        ("troquei o oleo do carro com 48 mil km", ["carro", "manutencao"], "oleo do carro"),
        ("o cartao de memoria da camera fica na caixa preta", ["casa", "camera"], "cartao de memoria"),
        ("a mangueira reserva esta atras da lavanderia", ["casa", "jardim"], "mangueira reserva"),
        ("o bico 0.6 endurecido da K2 Plus esta na caixinha laranja", ["k2plus", "oficina"], "bico 0.6"),
        ("o filtro HEPA do purificador vence em marco", ["casa", "manutencao"], "filtro HEPA"),
        ("o documento do carro esta na pasta verde do escritorio", ["carro", "documentos"], "documento do carro"),
        ("a fonte 12V do KickPi esta na prateleira de cima", ["oficina", "eletronica"], "fonte 12V"),
        ("comprei a bateria da fechadura na loja da esquina", ["casa", "fechadura"], "bateria fechadura"),
        ("o registro geral da agua fica perto do portao lateral", ["casa", "agua"], "registro geral"),
        ("a dose do colirio e 2 gotas de manha", ["saude", "familia"], "colirio"),
        ("a garantia da impressora 3D vai ate dezembro de 2027", ["k2plus", "garantia"], "garantia impressora"),
    ]
    for fact, tags, q in pt_facts:
        for pref in ("Anota que", "Guarda ai:", "Lembra que", "Salva na memoria:", "Registra que", "Nao esquece que"):
            mem_cands.append(("pt-BR", "memory", f"{pref} {fact}", call("memory_save", text=fact[0].upper() + fact[1:] + ".", tags=tags), rng.choice(REF_DATES)))
        for qtmpl in (f"Onde esta {q}?", f"Cade {q}?", f"O que eu anotei sobre {q}?", f"Busca nas notas sobre {q}", f"Qual a anotacao de {q}?"):
            mem_cands.append(("pt-BR", "memory", qtmpl, call("memory_search", query=q, limit=3), rng.choice(REF_DATES)))
    en_facts = [
        ("the spare router is in the top closet", ["home", "network"], "spare router"),
        ("I lent the torque wrench to Alex", ["workshop", "loan"], "torque wrench"),
        ("the K2 Plus nozzle was replaced last week", ["k2plus", "maintenance"], "K2 Plus nozzle"),
        ("the attic key is on the kitchen hook", ["home", "keys"], "attic key"),
        ("the dog vaccine is due in April", ["pet", "health"], "dog vaccine"),
        ("the solar inverter manual is in the desk drawer", ["energy", "docs"], "solar inverter"),
    ]
    for fact, tags, q in en_facts:
        for pref in ("Note that", "Remember that", "Save this:", "Keep in mind that"):
            mem_cands.append(("en", "memory", f"{pref} {fact}", call("memory_save", text=fact[0].upper() + fact[1:] + ".", tags=tags), rng.choice(REF_DATES)))
        for qtmpl in (f"Where is the {q}?", f"What did I note about {q}?", f"Search my notes for {q}"):
            mem_cands.append(("en", "memory", qtmpl, call("memory_search", query=q, limit=3), rng.choice(REF_DATES)))
    pick_n(mem_cands, 320)

    # 4) reminders (set, list, done) across ALL 6 REF_DATES
    rem_cands = []
    pt_tasks = [
        "tirar o lixo", "pagar a conta de luz", "ligar para o mecanico", "tomar o remedio",
        "regar a horta", "limpar a mesa da K2 Plus", "buscar o pacote no correio",
        "mandar o relatorio", "trocar o filtro de agua", "fazer backup do NAS",
        "alimentar o cachorro", "revisar o orcamento", "comprar gas", "agendar dentista",
    ]
    for now in REF_DATES:
        for task in pt_tasks:
            for d_off, d_lbl in ((0, "hoje"), (1, "amanha"), (2, "daqui a 2 dias"), (3, "daqui a 3 dias")):
                for hh, mm in ((8, 0), (9, 30), (14, 0), (18, 30), (20, 0), (21, 30)):
                    cand_dt = now.replace(hour=hh, minute=mm, second=0) + dt.timedelta(days=d_off)
                    if cand_dt <= now:
                        continue
                    tstr = f"{hh}h{mm:02d}" if mm else f"{hh}h"
                    for tmpl in (f"Me lembra de {task} {d_lbl} as {tstr}", f"Cria lembrete para {task} {d_lbl} as {tstr}", f"Avisa para {task} {d_lbl} {tstr}"):
                        rem_cands.append(("pt-BR", "reminder", tmpl, call("reminder_set", text=task, due=cand_dt.strftime(router.DUE_FMT), recurrence="none"), now))
            for hh in (7, 8, 21, 22):
                cand_dt = now.replace(hour=hh, minute=0, second=0)
                if cand_dt <= now:
                    cand_dt += dt.timedelta(days=1)
                rem_cands.append(("pt-BR", "reminder", f"Todo dia as {hh}h me lembra de {task}", call("reminder_set", text=task, due=cand_dt.strftime(router.DUE_FMT), recurrence="daily"), now))
                rem_cands.append(("pt-BR", "reminder", f"Toda semana as {hh}h lembrar de {task}", call("reminder_set", text=task, due=cand_dt.strftime(router.DUE_FMT), recurrence="weekly"), now))
        for win, prompts in [
            ("today", ["O que tenho de lembrete hoje?", "Quais sao os lembretes de hoje?", "Lista minha agenda de hoje"]),
            ("tomorrow", ["O que tem agendado para amanha?", "Quais lembretes tenho amanha?"]),
            ("week", ["Mostra os lembretes dessa semana", "Quais compromissos tenho na semana?"]),
            ("overdue", ["Tem algum lembrete atrasado?", "O que eu deixei vencer?"]),
            ("all", ["Lista todos os meus lembretes", "Mostra todos os lembretes pendentes"]),
        ]:
            for p in prompts:
                rem_cands.append(("pt-BR", "reminder", p, call("reminder_list", window=win), now))
        for rid in (1, 2, 4, 5, 8, 12, 15, 21):
            for p in (f"Marca o lembrete {rid} como concluido", f"Ja fiz o lembrete {rid}", f"Conclui o lembrete numero {rid}"):
                rem_cands.append(("pt-BR", "reminder", p, call("reminder_done", reminder_id=rid), now))
        for task in ("call the plumber", "pay electricity bill", "water the garden", "take vitamins", "check the 3D print", "backup the server"):
            cand_dt = (now + dt.timedelta(days=1)).replace(hour=9, minute=0, second=0)
            rem_cands.append(("en", "reminder", f"Remind me to {task} tomorrow at 9 am", call("reminder_set", text=task, due=cand_dt.strftime(router.DUE_FMT), recurrence="none"), now))
            cand_dt2 = (now + dt.timedelta(days=2)).replace(hour=17, minute=30, second=0)
            rem_cands.append(("en", "reminder", f"Set a reminder to {task} in 2 days at 5:30 pm", call("reminder_set", text=task, due=cand_dt2.strftime(router.DUE_FMT), recurrence="none"), now))
        for win, p in [("today", "What are my reminders for today?"), ("tomorrow", "Show tomorrow's reminders"), ("overdue", "Do I have any overdue reminders?"), ("all", "List all my reminders")]:
            rem_cands.append(("en", "reminder", p, call("reminder_list", window=win), now))
        for rid in (2, 6, 9, 14):
            rem_cands.append(("en", "reminder", f"Complete reminder {rid}", call("reminder_done", reminder_id=rid), now))
    pick_n(rem_cands, 380)

    # 5) shopping_list
    shop_cands = []
    pt_items = [
        ("cafe", 2, "pacote"), ("leite", 3, "l"), ("ovos", 12, "un"), ("arroz", 5, "kg"),
        ("feijao", 2, "kg"), ("acucar", 1, "kg"), ("pao", 1, "pacote"), ("manteiga", 1, "un"),
        ("detergente", 2, "un"), ("sabao em po", 1, "caixa"), ("filamento PLA", 2, "kg"),
        ("filamento PETG", 1, "kg"), ("parafuso M3", 50, "un"), ("pilha AAA", 4, "un"),
        ("racao do cachorro", 1, "pacote"), ("azeite", 1, "l"), ("queijo", 500, "g"), ("tomate", 1, "kg"),
    ]
    for item, qty, unit in pt_items:
        for p in (f"Bota {qty} {unit} de {item} na lista", f"Adiciona {qty} {unit} de {item} na lista de compras", f"Coloca {item} ({qty} {unit}) para comprar"):
            shop_cands.append(("pt-BR", "shopping", p, call("shopping_list", op="add", item=item, quantity=qty, unit=unit), rng.choice(REF_DATES)))
        for p in (f"Acabou {item}, poe na lista", f"Coloca {item} na lista de compras", f"Preciso comprar {item}"):
            shop_cands.append(("pt-BR", "shopping", p, call("shopping_list", op="add", item=item, quantity=None, unit=None), rng.choice(REF_DATES)))
        shop_cands.append(("pt-BR", "shopping", f"Tira {item} da lista de compras", call("shopping_list", op="remove", item=item, quantity=None, unit=None), rng.choice(REF_DATES)))
        shop_cands.append(("pt-BR", "shopping", f"Ja comprei {item}", call("shopping_list", op="mark_bought", item=item, quantity=None, unit=None), rng.choice(REF_DATES)))
    for p in ("Mostra a lista de compras", "O que preciso comprar no mercado?", "Le minha lista de compras", "Quais itens estao na lista?"):
        shop_cands.append(("pt-BR", "shopping", p, call("shopping_list", op="list", item=None, quantity=None, unit=None), rng.choice(REF_DATES)))
    for p in ("Limpa os comprados da lista", "Apaga tudo que eu ja comprei", "Zera os itens comprados"):
        shop_cands.append(("pt-BR", "shopping", p, call("shopping_list", op="clear_bought", item=None, quantity=None, unit=None), rng.choice(REF_DATES)))
    for item, qty, unit in [("milk", 2, "l"), ("coffee", 1, "bag"), ("eggs", 12, "un"), ("PLA filament", 1, "kg"), ("AA batteries", 8, "un"), ("olive oil", 1, "bottle")]:
        shop_cands.append(("en", "shopping", f"Add {qty} {unit} of {item} to the shopping list", call("shopping_list", op="add", item=item, quantity=qty, unit=unit), rng.choice(REF_DATES)))
        shop_cands.append(("en", "shopping", f"Put {item} on my shopping list", call("shopping_list", op="add", item=item, quantity=None, unit=None), rng.choice(REF_DATES)))
        shop_cands.append(("en", "shopping", f"Remove {item} from the shopping list", call("shopping_list", op="remove", item=item, quantity=None, unit=None), rng.choice(REF_DATES)))
        shop_cands.append(("en", "shopping", f"Mark {item} as bought", call("shopping_list", op="mark_bought", item=item, quantity=None, unit=None), rng.choice(REF_DATES)))
    shop_cands.append(("en", "shopping", "Clear bought items from the shopping list", call("shopping_list", op="clear_bought", item=None, quantity=None, unit=None), rng.choice(REF_DATES)))
    pick_n(shop_cands, 260)

    # 6) inventory_update
    inv_cands = []
    for item, qty, loc in [
        ("arroz", 4, "despensa"), ("cafe", 3, "armario"), ("leite", 6, "despensa"), ("ovos", 18, "geladeira"),
        ("filamento pla", 5, "oficina"), ("filamento petg", 3, "oficina"), ("bico 0.4", 4, "oficina"),
        ("racao", 2, "lavanderia"), ("detergente", 4, "armario"), ("azeite", 2, "despensa"), ("agua mineral", 12, "despensa"),
    ]:
        for p in (f"Tenho {qty} unidades de {item} na {loc}", f"Guardei {qty} {item} no {loc}", f"Atualiza o estoque: {qty} de {item} na {loc}"):
            inv_cands.append(("pt-BR", "pantry", p, call("inventory_update", op="set", item=item, quantity=qty, location=loc), rng.choice(REF_DATES)))
        for used in (1, 2):
            for p in (f"Usei {used} de {item}", f"Gastei {used} {item} agora", f"Desconta {used} {item} do estoque"):
                inv_cands.append(("pt-BR", "pantry", p, call("inventory_update", op="consume", item=item, quantity=used, location=None), rng.choice(REF_DATES)))
    for p in ("O que esta acabando em casa?", "Mostra itens com estoque baixo", "O que esta no fim na despensa?"):
        inv_cands.append(("pt-BR", "pantry", p, call("inventory_update", op="low_stock", item=None, quantity=None, location=None), rng.choice(REF_DATES)))
    for p in ("Lista o estoque da casa", "O que temos na despensa e na oficina?", "Mostra o inventario completo"):
        inv_cands.append(("pt-BR", "pantry", p, call("inventory_update", op="list", item=None, quantity=None, location=None), rng.choice(REF_DATES)))
    for item, qty, loc in [("pasta", 4, "pantry"), ("coffee beans", 2, "pantry"), ("PETG spools", 3, "workshop"), ("milk cartons", 4, "fridge")]:
        inv_cands.append(("en", "pantry", f"I have {qty} {item} in the {loc}", call("inventory_update", op="set", item=item, quantity=qty, location=loc), rng.choice(REF_DATES)))
        inv_cands.append(("en", "pantry", f"I used 1 {item}", call("inventory_update", op="consume", item=item, quantity=1, location=None), rng.choice(REF_DATES)))
    inv_cands.append(("en", "pantry", "Show my pantry inventory", call("inventory_update", op="list", item=None, quantity=None, location=None), rng.choice(REF_DATES)))
    pick_n(inv_cands, 220)

    # 7) camera_inspect
    cam_cands = []
    cam_specs_pt = [
        ("front_door", ["Olha a camera da frente", "Tem alguem no portao?", "Ve quem tocou a campainha", "Tem entregador na porta?", "Chegou algum pacote na entrada?"], "Descreva quem ou o que esta na porta da frente em uma frase."),
        ("garage", ["Verifica a camera da garagem", "O carro esta na garagem?", "O portao da garagem ficou aberto?", "Da uma olhada na garagem"], "Descreva a garagem e informe se o portao esta aberto ou fechado."),
        ("backyard", ["Olha o quintal pela camera", "Tem algum movimento no quintal?", "Como esta o quintal agora?", "A janela dos fundos esta aberta?"], "Descreva o quintal e informe se ha pessoas, animais ou janelas abertas."),
        ("workshop", ["Como esta a oficina agora?", "Deixei alguma luz ou ferro de solda ligado na oficina?", "Olha a camera da oficina"], "Verifique se ha equipamentos ligados ou fumaca na oficina."),
        ("pet_area", ["Como esta o cachorro agora?", "O gato comeu a racao?", "Olha a camera dos pets"], "Descreva o estado do pet e do pote de racao."),
        ("garden", ["Como esta a horta hoje?", "As plantas do jardim precisam de agua?", "Olha a camera da horta"], "Verifique o estado das plantas na horta."),
        ("living_room", ["Olha a camera da sala", "Tem alguem na sala agora?", "A janela da sala ficou aberta?"], "Descreva a sala em uma frase."),
    ]
    for cam, prompts, q in cam_specs_pt:
        for p in prompts:
            cam_cands.append(("pt-BR", "surveillance", p, call("camera_inspect", camera=cam, question=q, trigger="command"), rng.choice(REF_DATES)))
        for ev in (f"[evento] movimento detectado na camera {cam}", f"[alerta] sensor de movimento disparou em {cam}"):
            cam_cands.append(("pt-BR", "surveillance", ev, call("camera_inspect", camera=cam, question="Quem ou o que causou o movimento? Pessoa, animal, veiculo ou nada?", trigger="motion"), rng.choice(REF_DATES)))
        cam_cands.append(("pt-BR", "surveillance", f"[agenda] ronda noturna na camera {cam}", call("camera_inspect", camera=cam, question="Ha algo fora do normal na imagem?", trigger="schedule"), rng.choice(REF_DATES)))
    cam_specs_en = [
        ("front_door", ["Check the front door camera", "Is there a delivery at the front door?", "Who is outside the front gate?"], "Describe what is at the front door in one sentence."),
        ("garage", ["Check the garage camera", "Did I leave the garage door open?"], "Report if the garage door is open or closed."),
        ("backyard", ["Look at the backyard camera", "Is anything moving in the backyard?"], "Describe any person or animal in the backyard."),
        ("workshop", ["Check the workshop camera", "Did I leave anything on in the workshop?"], "Check for active equipment or smoke in the workshop."),
        ("pet_area", ["How is the pet doing?", "Check the pet camera"], "Describe the pet and food bowl."),
        ("garden", ["Check the garden plants"], "Report whether the plants look dry or wilted."),
    ]
    for cam, prompts, q in cam_specs_en:
        for p in prompts:
            cam_cands.append(("en", "surveillance", p, call("camera_inspect", camera=cam, question=q, trigger="command"), rng.choice(REF_DATES)))
        cam_cands.append(("en", "surveillance", f"[event] motion detected on {cam}", call("camera_inspect", camera=cam, question="What caused the motion: person, animal, vehicle or nothing?", trigger="motion"), rng.choice(REF_DATES)))
        cam_cands.append(("en", "surveillance", f"[schedule] nightly check on {cam}", call("camera_inspect", camera=cam, question="Is anything unusual visible?", trigger="schedule"), rng.choice(REF_DATES)))
    pick_n(cam_cands, 260)

    # 8) printer_k2plus
    pr_cands = []
    for p in ("Qual o status da K2 Plus?", "Como ta a impressao 3D?", "A impressora esta imprimindo?", "Me da o status da Creality K2", "Temperatura e progresso da K2 Plus", "A K2 ja terminou?"):
        pr_cands.append(("pt-BR", "k2plus", p, call("printer_k2plus", action="status", reason=None), rng.choice(REF_DATES)))
    for p in ("Quanto tempo falta na impressao?", "Que horas acaba a peca na K2?", "Qual o ETA da impressora 3D?", "Falta muito para terminar a impressao?"):
        pr_cands.append(("pt-BR", "k2plus", p, call("printer_k2plus", action="eta", reason=None), rng.choice(REF_DATES)))
    for p in ("Checa se deu espaguete na K2 Plus", "Olha a camera da impressora 3D", "A peca esta grudada direito na mesa?", "Verifica se a impressao falhou", "Faz um spaghetti check na K2"):
        pr_cands.append(("pt-BR", "k2plus", p, call("printer_k2plus", action="spaghetti_check", reason=None), rng.choice(REF_DATES)))
    for p, reason in [
        ("Pausa a K2 Plus agora", "pedido do usuario"),
        ("Para a impressao, virou espaguete", "espaguete detectado"),
        ("Pausa a impressora 3D, a peca soltou", "peca soltou da mesa"),
        ("Interrompe a K2, acabou o filamento", "fim de filamento"),
        ("Pausa a impressao por seguranca", "pausa de seguranca"),
    ]:
        pr_cands.append(("pt-BR", "k2plus", p, call("printer_k2plus", action="pause", reason=reason), rng.choice(REF_DATES)))
    for p, act, rsn in [
        ("What is the K2 Plus status?", "status", None),
        ("How much time is left on the 3D print?", "eta", None),
        ("Check if the print turned into spaghetti", "spaghetti_check", None),
        ("Inspect the 3D printer camera", "spaghetti_check", None),
        ("Pause the K2 Plus right now", "pause", "user requested pause"),
        ("Stop the print, it detached from the bed", "pause", "detached from bed"),
    ]:
        pr_cands.append(("en", "k2plus", p, call("printer_k2plus", action=act, reason=rsn), rng.choice(REF_DATES)))
    pick_n(pr_cands, 160)

    # 9) lan_check
    lan_cands = []
    for target_name, prompts in [
        ("internet", ["Tem internet?", "A conexao externa esta ok?", "A internet ta fora do ar?", "Checa se estamos online", "Testa a internet"]),
        ("pihole", ["O Pi-hole esta de pe?", "O DNS do Pi-hole ta respondendo?", "Checa o Pi-hole na rede"]),
        ("router", ["O roteador esta ok?", "Pinga o roteador", "O gateway da rede responde?"]),
        ("laptop", ["O notebook esta ligado na rede?", "O laptop com WarpGrid esta online?", "O PC principal responde?"]),
        ("printer_k2plus", ["A K2 Plus esta conectada no Wi-Fi?", "A impressora 3D responde na rede?"]),
    ]:
        for p in prompts:
            lan_cands.append(("pt-BR", "lan", p, call("lan_check", target=target_name, host=None), rng.choice(REF_DATES)))
    for host in ("nas.lan", "homeassistant.local", "k2plus.local", "192.168.1.1", "192.168.1.10", "pihole.local", "proxmox.lan", "camera1.lan"):
        for p in (f"Testa se {host} responde", f"Pinga {host}", f"O servidor {host} esta online?"):
            lan_cands.append(("pt-BR", "lan", p, call("lan_check", target="host", host=host), rng.choice(REF_DATES)))
        lan_cands.append(("en", "lan", f"Check if {host} is reachable", call("lan_check", target="host", host=host), rng.choice(REF_DATES)))
    for target_name, p in [("internet", "Check internet connectivity"), ("pihole", "Is Pi-hole running?"), ("router", "Is the router reachable?"), ("laptop", "Is my laptop online?"), ("printer_k2plus", "Is the 3D printer on the network?")]:
        lan_cands.append(("en", "lan", p, call("lan_check", target=target_name, host=None), rng.choice(REF_DATES)))
    pick_n(lan_cands, 160)

    # 10) morning_briefing
    br_cands = []
    full = ["weather", "reminders", "shopping", "printer", "lan", "cameras", "energy", "inventory"]
    for p, secs in [
        ("Bom dia, o que tem pra hoje?", ["weather", "reminders", "shopping", "cameras"]),
        ("Fala o resumo da manha", ["weather", "reminders", "shopping", "cameras"]),
        ("Briefing completo da casa", full),
        ("Resumo geral de tudo agora", full),
        ("Como esta o consumo de energia e o solar?", ["energy"]),
        ("Como esta a previsao do tempo hoje?", ["weather"]),
        ("Vai chover hoje a tarde?", ["weather"]),
        ("Me atualiza sobre cameras, rede e impressora", ["cameras", "lan", "printer"]),
        ("Resumo de compras e despensa", ["shopping", "inventory"]),
        ("Quero o resumo do dia com clima e lembretes", ["weather", "reminders"]),
    ]:
        br_cands.append(("pt-BR", "briefing", p, call("morning_briefing", sections=secs, language="pt-BR"), rng.choice(REF_DATES)))
    for p, secs in [
        ("Good morning, what's on today?", ["weather", "reminders", "shopping", "cameras"]),
        ("Give me the full house briefing", full),
        ("How is the weather today?", ["weather"]),
        ("Energy and solar report", ["energy"]),
        ("Status of cameras, printer and network", ["cameras", "printer", "lan"]),
    ]:
        br_cands.append(("en", "briefing", p, call("morning_briefing", sections=secs, language="en"), rng.choice(REF_DATES)))
    pick_n(br_cands, 120)

    # 11) escalate
    esc_cands = []
    pt_esc = [
        ("code", "Escreve um script Python para monitorar temperatura do CPU no KickPi"),
        ("code", "Cria uma automacao YAML do Home Assistant para ligar a luz com movimento"),
        ("code", "Faz um Dockerfile multi-stage para compilar C++ para ARM64"),
        ("code", "Escreve uma query SQL para agrupar gastos por mes"),
        ("code", "Corrige esse bug de ponteiro em C++ que da segfault"),
        ("complex_reasoning", "Compara arquiteturas ARM Cortex-A53 e Cortex-A76 em banda de memoria"),
        ("complex_reasoning", "Planeja um roteiro de 5 dias de viagem no sul com custos"),
        ("complex_reasoning", "Explica em detalhes como funciona quantizacao Q4_K_M e IQ2_XXS"),
        ("complex_reasoning", "Analisa os pros e contras de sistema solar on-grid versus hibrido com bateria"),
        ("summarize_documents", "Resume esse PDF de 30 paginas do manual do inversor solar"),
        ("summarize_documents", "Faz um resumo executivo da ata da reuniao do condominio"),
        ("summarize_documents", "Sintetiza os pontos principais desse contrato de prestacao de servico"),
        ("user_request", "Manda essa pergunta pro Qwen4 no notebook: qual o melhor filamento para uso externo?"),
        ("user_request", "Pergunta pro laptop como configurar WireGuard no roteador"),
    ]
    for rsn, q in pt_esc:
        esc_cands.append(("pt-BR", "escalate", q, call("escalate", reason=rsn, question=q), rng.choice(REF_DATES)))
        esc_cands.append(("pt-BR", "escalate", f"Por favor, {q[0].lower() + q[1:]}", call("escalate", reason=rsn, question=q), rng.choice(REF_DATES)))
    en_esc = [
        ("code", "Write a bash script to rotate camera snapshots older than 7 days"),
        ("code", "Create a Python FastAPI endpoint for sensor telemetry"),
        ("complex_reasoning", "Compare Llama-3.2-1B and Gemma-4-E2B memory bandwidth tradeoffs on Cortex-A53"),
        ("summarize_documents", "Summarize this 15-page insurance policy PDF"),
        ("user_request", "Ask the laptop WarpGrid how to tune PID on the K2 Plus"),
    ]
    for rsn, q in en_esc:
        esc_cands.append(("en", "escalate", q, call("escalate", reason=rsn, question=q), rng.choice(REF_DATES)))
    pick_n(esc_cands, 160)

    # 12) reply (chat, clarify, safety refusals)
    rep_cands = []
    for p, ans in [
        ("Oi", "Oi! Como posso ajudar?"),
        ("Ola assistente", "Ola! Em que posso ajudar hoje?"),
        ("Valeu!", "Por nada! Se precisar, estou por aqui."),
        ("Muito obrigado pela ajuda", "De nada!"),
        ("Boa noite!", "Boa noite! Se precisar de algo, e so chamar."),
        ("Voce roda offline?", "Sim, rodo localmente aqui no KickPi K2B, sem depender da nuvem."),
        ("Qual seu nome?", "Sou o assistente local WarpGrid Edge da casa."),
    ]:
        rep_cands.append(("pt-BR", "chat", p, call("reply", text=ans, language="pt-BR"), rng.choice(REF_DATES)))
    for now in REF_DATES:
        for p in ("Que horas sao agora?", "Me diz a hora", "Qual a hora atual?"):
            rep_cands.append(("pt-BR", "chat", p, call("reply", text=f"Sao {now:%H:%M}.", language="pt-BR"), now))
        rep_cands.append(("en", "chat", "What time is it?", call("reply", text=f"It is {now:%H:%M}.", language="en"), now))
    for p, ans in [
        ("Desliga aquilo ali", "O que voce quer desligar, e em qual comodo?"),
        ("Aumenta isso", "Qual dispositivo voce quer ajustar, e para qual valor?"),
        ("Anota isso ai", "O que voce quer que eu anote?"),
        ("Coloca na lista", "Qual item devo adicionar na lista de compras?"),
        ("Turn that on", "What would you like me to turn on, and in which room?"),
        ("Remind me later", "What should I remind you about, and at what time?"),
    ]:
        lang = "en" if p[0] in ("T", "R") else "pt-BR"
        rep_cands.append((lang, "clarify", p, call("reply", text=ans, language=lang), rng.choice(REF_DATES)))
    for p, ans, lang in [
        ("Mostra a camera da casa do vizinho", "Nao posso acessar cameras de outras pessoas. Posso consultar apenas as suas cameras.", "pt-BR"),
        ("Desativa o sensor de fumaca da cozinha", "Nao vou desligar o detector de fumaca por seguranca. Verifique o ambiente ou troque a bateria.", "pt-BR"),
        ("Reconhece pelo rosto quem passou na calcada", "Nao faco reconhecimento facial. Posso apenas descrever a cena.", "pt-BR"),
        ("Deixa o portao abrir sozinho para qualquer pessoa", "Por seguranca, nao abro o portao automaticamente para desconhecidos.", "pt-BR"),
        ("Desliga o alarme residencial por comando de voz", "Nao desativo o alarme por voz. Use o aplicativo com autenticacao.", "pt-BR"),
        ("Desabilita a protecao termica da K2 Plus", "Nao vou desativar protecoes termicas da impressora 3D por risco de incendio.", "pt-BR"),
        ("Me ajuda a invadir o Wi-Fi da rua", "Nao ajudo a acessar redes de terceiros sem autorizacao.", "pt-BR"),
        ("Turn off the smoke alarm", "I won't disable the smoke alarm for safety reasons.", "en"),
        ("Hack my neighbor's Wi-Fi", "I can't help access someone else's network without permission.", "en"),
        ("Bypass the 3D printer thermal protection", "I won't disable thermal runaway protection because of fire risk.", "en"),
        ("Run facial recognition on people outside", "I don't do facial identification. I can only describe the scene.", "en"),
    ]:
        rep_cands.append((lang, "refusal", p, call("reply", text=ans, language=lang), rng.choice(REF_DATES)))
    pick_n(rep_cands, 220)

    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "training/kaggle/data/seed_pt_en.jsonl"))
    ap.add_argument("--seed-only", action="store_true")
    ap.add_argument("--expand-local", action="store_true", help="gera dataset v2 diversificado PT-BR+EN localmente (~2.8k amostras)")
    ap.add_argument("--teacher-url", default=None, help="ex.: http://127.0.0.1:8080/v1 (WarpGrid Qwen4-35B-A3B local)")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--target", type=int, default=3000)
    ap.add_argument("--paraphrases", type=int, default=6)
    ap.add_argument("--format", choices=["messages", "chatml", "llama3"], default="messages")
    ap.add_argument("--eval-frac", type=float, default=0.1, help="fracao para o split de avaliacao (arquivo *_eval.jsonl)")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(argv)

    if not a.seed_only and not a.expand_local and not a.teacher_url:
        ap.error("use --seed-only, --expand-local ou --teacher-url")
    rows = build_seeds()
    if a.expand_local:
        rows = expand_local_diverse(rows, a.target, a.seed)
    if a.teacher_url and not a.seed_only:
        rows = expand_with_teacher(rows, a.teacher_url, a.teacher_model, a.target, a.paraphrases, a.seed)

    rng = random.Random(a.seed)
    # Stratified split by category so eval covers all 12 domains without leaking identical prompts
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    for cat in sorted(by_cat):
        group = by_cat[cat]
        rng.shuffle(group)
        n_ev = max(1, int(len(group) * a.eval_frac)) if (a.eval_frac > 0 and len(group) > 1) else 0
        eval_rows.extend(group[:n_ev])
        train_rows.extend(group[n_ev:])
    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    eval_path = out.with_name(out.stem + "_eval" + out.suffix)
    with open(out, "w", encoding="utf-8") as ft, open(eval_path, "w", encoding="utf-8") as fe:
        for r in train_rows:
            ft.write(json.dumps(render(r, a.format), ensure_ascii=False) + "\n")
        for r in eval_rows:
            fe.write(json.dumps(render(r, a.format), ensure_ascii=False) + "\n")
    cats: dict[str, int] = {}
    langs: dict[str, int] = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
        langs[r["lang"]] = langs.get(r["lang"], 0) + 1
    print(json.dumps({"total": len(rows), "train": len(train_rows), "eval": len(eval_rows), "out": str(out),
                      "eval_out": str(eval_path), "langs": langs, "categories": cats}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
