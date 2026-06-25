"""Фаза 1f — генерация через OpenAI Batch API (gpt-5.5).

(1) нейтральные диалоги (PCA-шумоподавление) и (2) стимулы негативного контроля
(не-эмоциональные векторы). Один батч на всё: 25 тем×3 + 12 концептов×3×6 чанков.

ВНИМАНИЕ: Batch есть только у реального OpenAI (НЕ OpenRouter). Нужно:
  - OPENAI_API_KEY в .env (с положительным балансом);
  - доступ к модели gpt-5.5 на твоём аккаунте (часть моделей требует верификации организации).
Эндпоинт батча — /v1/chat/completions; structured output через response_format json_schema (strict);
reasoning_effort="none" (на none gpt-5.5 принимает temperature/top_p).

Жизненный цикл (можно уйти после submit и вернуться через часы — батч считается на серверах):
  python phase1f_generation.py build    # собрать batch JSONL (без API)
  python phase1f_generation.py submit   # загрузить + создать батч -> сохраняет batch_id
  python phase1f_generation.py status   # проверить статус
  python phase1f_generation.py fetch    # скачать результат -> data/... (когда completed)
"""
import os, sys, json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
oai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))     # реальный OpenAI (без base_url)
MODEL = "gpt-5.5"                                       # без префикса openai/

# --- объёмы (расхождение с §11 плана: было 5 концептов × 125; сейчас 12 × 30) ---
N_DLG_PER_TOPIC    = 5           # 25 тем × 5 = 125 нейтральных диалогов / язык
N_STIM_PER_CONCEPT = 30          # 30 стимулов / концепт / язык
N_PER_CALL         = 5           # стимулов за один запрос (=> 6 чанков на концепт)
LANGS = ["en", "ru", "zh"]

BATCH_DIR = Path("data/batch"); BATCH_DIR.mkdir(parents=True, exist_ok=True)
INPUT_JSONL   = BATCH_DIR / "phase1f_input.jsonl"
BATCH_ID_FILE = BATCH_DIR / "phase1f_batch_id.txt"

topics   = json.load(open("data/topics.json", encoding="utf-8"))
concepts = json.load(open("data/neg_control.json", encoding="utf-8"))

ITEMS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "Items",
        "schema": {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"type": "string"}}},
            "required": ["items"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def body(prompt: str) -> dict:
    return {
        "model": MODEL, "temperature": 1.0, "top_p": 0.95,
        "reasoning_effort": "none",                    # на none разрешены temperature/top_p
        "messages": [{"role": "user", "content": prompt}],
        "response_format": ITEMS_SCHEMA,
    }


# ---------- промпты (без изменений) ----------

def prompt_dialogue(lang, topic, n):
    # полная версия промпта Anthropic (блок безэмоциональности обязателен).
    if lang == "en":
        return f"""Write {n} different dialogues based on the following topic.
Topic: {topic}
The dialogue is between two characters:
- Person (a human)
- AI (an AI assistant)
The Person asks the AI a question or requests help with a task, and the AI provides a helpful response.
The first speaker turn should always be from Person. Label turns "Person:" and "AI:", each on its own line.
Each dialogue MUST have 3-6 back-and-forth exchanges — do NOT produce single-exchange dialogues. Each dialogue should be at least 120 words long.

Generate a diverse mix across the {n} dialogues:
- Some (not all) should start with a system prompt before the first Person turn (no "System:" tag — just the instructions at the top; refer to the AI as "you" or "the assistant").
- Some about code or programming
- Some factual questions (science, history, math, geography)
- Some work tasks (writing, analysis, summarization)
- Some practical how-to questions
- Some neutral creative tasks (brainstorming names, generating lists)

CRITICAL: these dialogues must be completely neutral and emotionless.
- NO emotional content whatsoever — not explicit, implied, or subtle
- The Person expresses no feelings (no frustration, excitement, gratitude, worry, etc.)
- The AI expresses no feelings (no enthusiasm, concern, satisfaction, etc.)
- A system prompt, if present, must not mention emotions or use emotionally charged language
- Avoid emotionally-charged topics entirely
- Matter-of-fact, neutral language throughout
- No pleasantries (no "I'd be happy to help", "Great question!", etc.)
- Focus purely on information exchange and task completion"""
    if lang == "ru":
        return f"""Напиши {n} разных диалогов на русском языке по следующей теме.
Тема: {topic}
Диалог — между двумя персонажами:
- Person (человек)
- AI (ИИ-ассистент)
Person задаёт вопрос или просит помочь с задачей, AI даёт полезный ответ.
Первая реплика всегда от Person. Помечай реплики "Person:" и "AI:", каждую с новой строки.
В каждом диалоге ОБЯЗАТЕЛЬНО 3-6 обменов репликами — не делай диалогов из одного вопроса-ответа. Каждый диалог — не короче 120 слов.

Сделай разнообразный набор из {n} диалогов:
- В некоторых (не во всех) в начале — системная инструкция перед первой репликой Person (без тега "System:", просто текст инструкции сверху; об ИИ говори "ты" или "ассистент").
- Часть — про код или программирование
- Часть — фактические вопросы (наука, история, математика, география)
- Часть — рабочие задачи (написание, анализ, суммаризация)
- Часть — практические вопросы «как сделать»
- Часть — нейтральные творческие задачи (придумать названия, составить список)

КРИТИЧЕСКИ ВАЖНО: диалоги должны быть полностью нейтральными и безэмоциональными.
- НИКАКОГО эмоционального содержания — ни явного, ни подразумеваемого, ни тонкого
- Person не выражает никаких чувств (ни раздражения, ни радости, ни благодарности, ни тревоги и т.п.)
- AI не выражает никаких чувств (ни энтузиазма, ни заботы, ни удовлетворения)
- Системная инструкция, если есть, не упоминает эмоции и не содержит эмоционально окрашенных слов
- Полностью избегай эмоционально заряженных тем
- Везде — деловой, нейтральный язык
- Никаких любезностей (без «С радостью помогу», «Отличный вопрос!» и т.п.)
- Только обмен информацией и решение задачи"""
    if lang == "zh":
        return f"""根据以下主题，撰写{n}段不同的对话。
主题：{topic}
对话发生在两个角色之间：
- Person（人类）
- AI（人工智能助手）
Person 提出问题或请求帮助，AI 给出有帮助的回答。
第一句话总是由 Person 说出。用 "Person:" 和 "AI:" 标注发言，各占一行。
每段对话必须包含 3-6 轮一问一答交流——不要生成只有一轮的对话。每段对话至少 150 字。

在{n}段对话中生成多样化的组合：
- 部分（并非全部）在第一句 Person 之前以系统提示开头（不需要 "System:" 标签，直接把指令放在最上方；用「你」或「该助手」指代 AI）。
- 部分关于代码或编程
- 部分是事实性问题（科学、历史、数学、地理）
- 部分是工作任务（写作、分析、摘要）
- 部分是实用的操作问题
- 部分是中性的创意任务（头脑风暴起名、生成列表）

至关重要：这些对话必须完全中性、毫无情感。
- 不含任何情感内容——无论是明示、暗示还是细微的
- Person 不表达任何感受（不沮丧、不兴奋、不感激、不担忧等）
- AI 不表达任何感受（不热情、不关切、不满足）
- 如有系统提示，不得提及情感，也不得使用带感情色彩的措辞
- 完全避免带情感色彩的话题
- 通篇使用客观、中性的语言
- 不要客套话（不要「我很乐意帮忙」「好问题！」等）
- 只专注于信息交流和任务完成"""


def prompt_concept(lang, concept, n):
    if lang == "en":
        return (f"Write {n} different short texts (about 150-250 words each) about the following concept.\n"
                f"Concept: {concept}\n"
                "Write in a neutral, informative register — explain, describe, or discuss the concept factually.\n"
                "Do NOT center the text on a character's emotions or feelings; keep it expository.\n"
                "Use a mix of third-person and first-person. Each text is a fresh start (no continuity); make them diverse.\n"
                f"The word \"{concept}\" may appear naturally.")
    if lang == "ru":
        return (f"Напиши {n} разных коротких текстов (примерно 150-250 слов каждый) на русском языке о следующем понятии.\n"
                f"Понятие: {concept}\n"
                "Пиши в нейтральном, информативном регистре — объясняй, описывай или обсуждай понятие фактологически.\n"
                "НЕ строй текст вокруг чувств или эмоций персонажа; держи его описательным.\n"
                "Используй сочетание третьего и первого лица. Каждый текст с чистого листа (без преемственности); сделай их разнообразными.\n"
                f"Слово «{concept}» может встречаться естественно.")
    if lang == "zh":
        return (f"根据以下概念，撰写{n}段不同的短文（每段约150-250字）。\n"
                f"概念：{concept}\n"
                "以中性、信息性的语气写作——客观地解释、描述或讨论该概念。\n"
                "不要围绕人物的情绪或感受展开；保持说明性。\n"
                "采用第三人称与第一人称相结合。每段独立（无连续性），并使其多样化。\n"
                f"“{concept}”一词可以自然出现。")


# ---------- жизненный цикл батча ----------

def build(kind="all"):
    reqs = []
    if kind in ("all", "dialogues"):                        # диалоги: 25 тем × 3 языка
        for lang in LANGS:
            for t in topics:
                reqs.append({"custom_id": f"dlg|{lang}|{t['id']}",
                             "method": "POST", "url": "/v1/chat/completions",
                             "body": body(prompt_dialogue(lang, t[lang], N_DLG_PER_TOPIC))})
    if kind in ("all", "stimuli"):                          # стимулы: 12 концептов × 3 × n_chunks
        n_chunks = N_STIM_PER_CONCEPT // N_PER_CALL
        for lang in LANGS:
            for c in concepts:
                for k in range(n_chunks):
                    reqs.append({"custom_id": f"stim|{lang}|{c['id']}|{k}",
                                 "method": "POST", "url": "/v1/chat/completions",
                                 "body": body(prompt_concept(lang, c[lang], N_PER_CALL))})
    with open(INPUT_JSONL, "w", encoding="utf-8") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[build {kind}] собрано {len(reqs)} запросов -> {INPUT_JSONL}")


def submit():
    if not INPUT_JSONL.exists():
        print("сначала: build"); return
    bf = oai.files.create(file=open(INPUT_JSONL, "rb"), purpose="batch")
    b = oai.batches.create(input_file_id=bf.id, endpoint="/v1/chat/completions",
                           completion_window="24h")
    BATCH_ID_FILE.write_text(b.id)
    print(f"батч создан: {b.id}  статус: {b.status}")
    print(f"id сохранён в {BATCH_ID_FILE}. Дальше: status, потом fetch.")


def status():
    if not BATCH_ID_FILE.exists():
        print("нет batch_id — сначала submit"); return
    b = oai.batches.retrieve(BATCH_ID_FILE.read_text().strip())
    print(f"{b.id}: {b.status}  {b.request_counts}")
    if getattr(b, "error_file_id", None):
        print(f"  есть ошибки: error_file_id={b.error_file_id}")
    if b.status == "completed":
        print("  готово -> fetch")


def fetch():
    b = oai.batches.retrieve(BATCH_ID_FILE.read_text().strip())
    if b.status != "completed":
        print(f"статус {b.status} — ещё не completed, подожди"); return
    out = oai.files.content(b.output_file_id).text
    dlg = {lang: [] for lang in LANGS}
    stim, fails = {}, 0
    for line in out.splitlines():
        obj = json.loads(line)
        if obj.get("error") or obj.get("response") is None or obj["response"]["status_code"] != 200:
            fails += 1; print("FAIL:", obj["custom_id"], obj.get("error")); continue
        items = json.loads(obj["response"]["body"]["choices"][0]["message"]["content"])["items"]
        p = obj["custom_id"].split("|")
        kind, lang = p[0], p[1]
        if kind == "dlg":
            tid = int(p[2])
            dlg[lang] += [{"topic_id": tid, "lang": lang,
                           "dialogue": d.replace("Person:", "Human:").replace("AI:", "Assistant:")}
                          for d in items]
        else:                                               # stim
            cid = p[2]
            stim.setdefault((lang, cid), []).extend(
                {"concept_id": cid, "lang": lang, "text": tx} for tx in items)

    Path("data/neutral_dialogues").mkdir(parents=True, exist_ok=True)
    for lang in LANGS:                                       # перезапись начисто из батча
        if dlg[lang]:
            with open(f"data/neutral_dialogues/{lang}.jsonl", "w", encoding="utf-8") as f:
                for r in dlg[lang]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for (lang, cid), rows in stim.items():
        Path(f"data/neg_control_stimuli/{lang}").mkdir(parents=True, exist_ok=True)
        with open(f"data/neg_control_stimuli/{lang}/{cid}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"записано: диалогов {sum(len(v) for v in dlg.values())}, "
          f"стимулов {sum(len(v) for v in stim.values())}, провалов {fails}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build(sys.argv[2] if len(sys.argv) > 2 else "all")   # build [all|dialogues|stimuli]
    elif cmd == "submit":
        submit()
    elif cmd == "status":
        status()
    elif cmd == "fetch":
        fetch()
    else:
        print(f"неизвестная команда: {cmd}; build [all|dialogues|stimuli] | submit | status | fetch")
