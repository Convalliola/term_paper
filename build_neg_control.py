"""Фаза 1b — лексикон негативного контроля.

Строит data/neg_control.json (12 абстрактных не-эмоциональных концептов, matched-корзина)
и печатает проверку сопоставимости с data/emotions.json по конфаундерам:
  - число RU/ZH токенов на слово (мерится ОДНИМ токенайзером и для концептов, и для эмоций);
  - приблизительная частотность (wordfreq, Zipf).

Зависимости опциональны и деградируют мягко:
  pip install transformers   # для точного числа токенов токенайзером T-lite
  pip install wordfreq       # для частотности
Без них поля заполняются None, а скрипт говорит, чего не хватает.
"""
import json, os

# --- 12 концептов, подобраны под ЧАСТОТУ эмоций (редкий хвост ~1.7-2.5 + средние) ---
# v2: убраны слишком частые (справедливость/экономика/традиция/демократия/статистика),
# добавлены более редкие технические абстракции, чтобы покрыть редкий хвост эмоций.
CONCEPTS = [
    {"id": "algorithm",      "en": "algorithm",      "ru": "алгоритм",        "zh": "算法",     "domain": "cs"},
    {"id": "infrastructure", "en": "infrastructure", "ru": "инфраструктура",  "zh": "基础设施", "domain": "engineering"},
    {"id": "inflation",      "en": "inflation",       "ru": "инфляция",       "zh": "通货膨胀", "domain": "economics"},
    {"id": "bureaucracy",    "en": "bureaucracy",     "ru": "бюрократия",     "zh": "官僚主义", "domain": "admin"},
    {"id": "taxation",       "en": "taxation",        "ru": "налогообложение","zh": "税收",     "domain": "economics"},
    {"id": "geometry",       "en": "geometry",        "ru": "геометрия",      "zh": "几何",     "domain": "math"},
    {"id": "jurisprudence",  "en": "jurisprudence",   "ru": "юриспруденция",  "zh": "法学",     "domain": "law"},
    {"id": "macroeconomics", "en": "macroeconomics",  "ru": "макроэкономика", "zh": "宏观经济学","domain": "economics"},
    {"id": "entropy",        "en": "entropy",         "ru": "энтропия",       "zh": "熵",       "domain": "physics"},
    {"id": "topology",       "en": "topology",        "ru": "топология",      "zh": "拓扑",     "domain": "math"},
    {"id": "cartography",    "en": "cartography",     "ru": "картография",    "zh": "地图学",   "domain": "geography"},
    {"id": "epistemology",   "en": "epistemology",    "ru": "эпистемология",  "zh": "认识论",   "domain": "philosophy"},
]
# Запас для замены, если что-то выпадет по числам:
#  пореже: феноменология, эконометрика, стехиометрия, кристаллография, этимология
#  почаще: история, наука, политика, технология, медицина

TOKENIZER_REPO = "t-tech/T-lite-it-2.1"   # тем же токенайзером, что и модель извлечения

# --- опциональный токенайзер ---
def make_token_counter():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TOKENIZER_REPO)
        n = lambda w: len(tok(w, add_special_tokens=False)["input_ids"])
        return n, f"T-lite ({TOKENIZER_REPO})"
    except Exception as e:
        print(f"[!] токенайзер недоступен ({type(e).__name__}); ru_tokens/zh_tokens = None.")
        print("    для точного матчинга: pip install transformers")
        return (lambda w: None), None

# --- опциональная частотность ---
def make_freq():
    try:
        from wordfreq import zipf_frequency
        return (lambda w, lang: round(zipf_frequency(w, lang), 2)), "wordfreq Zipf"
    except Exception:
        print("[!] wordfreq недоступен; частотность = None. Для частоты: pip install wordfreq")
        return (lambda w, lang: None), None

tok_count, tok_src = make_token_counter()
freq, freq_src = make_freq()

# --- собрать записи ---
records = []
for c in CONCEPTS:
    records.append({
        "id": c["id"], "en": c["en"], "ru": c["ru"], "zh": c["zh"],
        "category": "matched", "domain": c["domain"],
        "ru_tokens": tok_count(c["ru"]), "zh_tokens": tok_count(c["zh"]),
        "freq_ru_zipf": freq(c["ru"], "ru"), "freq_zh_zipf": freq(c["zh"], "zh"),
        "norm_provenance": "non-emotional concept; no VAD norms (negative control)",
        "source": "neg_control matched bucket (Фаза 1b)",
        "tokenizer": tok_src, "freq_source": freq_src,
    })

os.makedirs("data", exist_ok=True)
json.dump(records, open("data/neg_control.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(f"\nзаписано {len(records)} концептов -> data/neg_control.json")

# --- проверка сопоставимости с эмоциями (а не предположение) ---
def summarize(vals, label):
    vals = [v for v in vals if v is not None]
    if not vals:
        print(f"  {label:14}: нет данных"); return
    import statistics as st
    print(f"  {label:14}: n={len(vals)}  среднее={st.mean(vals):.2f}  "
          f"мин={min(vals):.2f}  макс={max(vals):.2f}")

if os.path.exists("data/emotions.json"):
    emo = json.load(open("data/emotions.json", encoding="utf-8"))
    emo_ru_tok = [tok_count(e["ru"]) for e in emo]
    emo_zh_tok = [tok_count(e["zh"]) for e in emo]
    emo_freq   = [freq(e["ru"], "ru") for e in emo]
    neg_ru_tok = [r["ru_tokens"] for r in records]
    neg_freq   = [r["freq_ru_zipf"] for r in records]

    print("\n=== СОПОСТАВИМОСТЬ matched-корзины с эмоциями ===")
    print(f"токенайзер: {tok_src or '—'}   частотность: {freq_src or '—'}")
    print("RU токенов на слово:")
    summarize(emo_ru_tok, "эмоции(25)"); summarize(neg_ru_tok, "концепты(12)")
    print("RU частотность (Zipf, выше=частотнее):")
    summarize(emo_freq, "эмоции(25)"); summarize(neg_freq, "концепты(12)")

    # по-концептно: видно, кто выпадает по числам
    print("\nКОНЦЕПТЫ по убыванию частоты (ru | токены | Zipf):")
    for r in sorted(records, key=lambda x: -(x["freq_ru_zipf"] or 0)):
        flag = ""
        if r["ru_tokens"] and r["ru_tokens"] > max(t for t in emo_ru_tok if t): flag += " токенов>эмоций"
        if r["freq_ru_zipf"] == 0: flag += " нет в wordfreq"
        print(f"  {r['ru']:16} {str(r['ru_tokens']):>3}  {r['freq_ru_zipf']}{flag}")
    print("\nЭМОЦИИ по убыванию частоты (для формы цели):")
    for e in sorted(emo, key=lambda x: -(freq(x["ru"], "ru") or 0)):
        print(f"  {e['ru']:16} {freq(e['ru'],'ru')}")

    # формальный тест: Mann-Whitney U (двусторонний). Высокий p = распределения НЕ различимы = matched.
    try:
        from scipy.stats import mannwhitneyu
        ef = [v for v in emo_freq if v is not None]; nf = [v for v in neg_freq if v is not None]
        et = [v for v in emo_ru_tok if v];          nt = [v for v in neg_ru_tok if v]
        u_f, p_f = mannwhitneyu(ef, nf, alternative="two-sided")
        u_t, p_t = mannwhitneyu(et, nt, alternative="two-sided")
        print("\nMann-Whitney U (двусторонний; высокий p = неразличимы = matched):")
        print(f"  RU частота: U={u_f:.0f}  p={p_f:.3f}  {'неразличимы' if p_f > 0.05 else 'РАЗЛИЧАЮТСЯ'}")
        print(f"  RU токены:  U={u_t:.0f}  p={p_t:.3f}  {'неразличимы' if p_t > 0.05 else 'РАЗЛИЧАЮТСЯ'}")
        print("  (n=12 vs 25 — мощность невелика: это ПОДДЕРЖКА матчинга, не доказательство тождества.)")
    except Exception as e:
        print(f"\n[!] scipy недоступен ({type(e).__name__}); Mann-Whitney пропущен. pip install scipy")

    print("\nЦель: средняя частота концептов ≈ средней эмоций (2.94) и редкий хвост покрыт.")
    print("Что выпало (или сильно частотнее всех эмоций) — заменить из запаса в начале файла.")
else:
    print("\n[!] data/emotions.json не найден — проверку сопоставимости пропускаю.")
