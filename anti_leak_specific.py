"""Анти-утечка для D1 (спец-эмоции): фильтрует и СЛОВО концепта, и его перифразу (план §1a-bis, стр.510).

Префикс ключа → concept_id по ПОЗИЦИИ (генерация шла в порядке emotions_specific.json; подстрочный
матчинг ненадёжен — RU-перифраза chouchang содержит «тоск»). Два уровня:
  LEAK (авто-удаление): в истории встречается word-form leak_term концепта (стем/транслитерация).
  REVIEW (флаг): история дословно повторяет перифразу-глоссу (только en/ru, фраза ≥4 слов).
Выход: generated_stories_specific_clean.json + leaks_specific.json + review_specific.json + метрика.
"""
import json, unicodedata as ud

LAT2CYR = {"a": "а", "e": "е", "o": "о", "c": "с", "p": "р", "x": "х", "y": "у", "k": "к",
           "m": "м", "h": "н", "t": "т", "b": "в", "n": "п"}

stories = json.load(open("generated_stories_specific.json", encoding="utf-8"))
spec = json.load(open("data/emotions_specific.json", encoding="utf-8"))
ids = [c["id"] for c in spec]
LANGS = ["en", "ru", "zh"]
leak_terms = {c["id"]: c["leak_terms"] for c in spec}
gloss = {c["id"]: {l: c[l] for l in LANGS} for c in spec}


def norm(s, lang):
    s = "".join(ch for ch in ud.normalize("NFD", s) if not ud.combining(ch))
    if lang == "ru":
        s = "".join(LAT2CYR.get(ch, ch) for ch in s)
    return s.lower()


def ordered_prefixes(lang):
    seen, sset = [], set()
    for k in stories[lang]:
        p = k.split(" | ")[0]
        if p not in sset:
            sset.add(p); seen.append(p)
    return seen


# позиционный маппинг префикс → concept_id
pref2id = {}
for lang in LANGS:
    pref = ordered_prefixes(lang)
    assert len(pref) == len(ids) == 9, f"{lang}: ждём 9 концептов, получили {len(pref)}"
    pref2id[lang] = dict(zip(pref, ids))

leaks, review = [], []
clean = {lang: {} for lang in LANGS}
per = {}                                                  # (lang,concept) -> [n_total, n_leak, n_review]
for lang in LANGS:
    for key, texts in stories[lang].items():
        cid = pref2id[lang][key.split(" | ")[0]]
        terms = [norm(t, lang) for t in leak_terms[cid].get(lang, [])]
        gl = norm(gloss[cid][lang], lang)
        gl_phrase = lang in ("en", "ru") and len(gl.split()) >= 4
        st = per.setdefault((lang, cid), [0, 0, 0])
        kept = []
        for idx, txt in enumerate(texts):
            st[0] += 1
            nt = norm(txt, lang)
            hit = [t for t in terms if t and t in nt]
            if hit:
                leaks.append({"lang": lang, "concept": cid, "key": key, "idx": idx, "terms": hit})
                st[1] += 1
                continue
            if gl_phrase and gl in nt:
                review.append({"lang": lang, "concept": cid, "key": key, "idx": idx})
                st[2] += 1
            kept.append(txt)
        if kept:
            clean[lang][key] = kept

json.dump(clean, open("generated_stories_specific_clean.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(leaks, open("leaks_specific.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(review, open("review_specific.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ── метрика ──
tot = sum(len(v) for L in stories for v in stories[L].values())
keptn = sum(len(v) for L in clean for v in clean[L].values())
print(f"всего историй: {tot}  | LEAK (удалено): {len(leaks)}  | REVIEW (флаг): {len(review)}  | чистых: {keptn}")
print("\nутечки по (концепт × язык)  [LEAK / всего]:")
print(f"{'концепт':<16}{'en':>10}{'ru':>10}{'zh':>10}")
for cid in ids:
    row = "".join(f"{per.get((l,cid),[0,0,0])[1]:>4}/{per.get((l,cid),[0,0,0])[0]:<5}" for l in LANGS)
    print(f"{cid:<16}{row}")
print("\n→ generated_stories_specific_clean.json, leaks_specific.json, review_specific.json")
