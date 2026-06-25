"""QC для Фазы 1f: нейтральные диалоги (и стимулы нег-контроля).

Проверяет то, что реально влияет на извлечение и на PCA-шумоподавление:
  - длина в ТОКЕНАХ T-lite (то же мерило, что mean-pool с 50-го токена в Фазе 2b);
  - доля диалогов с кодом (``` ) — чтобы код не доминировал в нейтральном наборе;
  - число обменов (реплик Assistant).
Флажит слишком короткие (нечего усреднять с токена 50) и перекос по коду.

Запуск: python qc_neutral_dialogues.py
"""
import json, glob, os, statistics as st

POOL_START = 50                  # mean-pool начинается с этого токена (Фаза 2b)
MIN_TOKENS = POOL_START + 10     # короче — mean-pool вырождается (критично)
D6_FLOOR   = 120                 # практический пол длины (как у генерации историй, D6)
CODE_WATCH = 1 / 3               # доля кода, выше которой стоит подкрутить промпт


def make_tok():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("t-tech/T-lite-it-2.1")
        return (lambda s: len(tok(s, add_special_tokens=False)["input_ids"])), "токены T-lite"
    except Exception:
        print("[!] transformers нет — длину считаю по словам (грубо). pip install transformers")
        return (lambda s: len(s.split())), "слова (грубо)"


ntoks, unit = make_tok()


def summarize(vals, label):
    print(f"  {label:14}: n={len(vals)} среднее={st.mean(vals):.0f} "
          f"медиана={st.median(vals):.0f} мин={min(vals)} макс={max(vals)}")


def qc_dialogues():
    files = sorted(glob.glob("data/neutral_dialogues/*.jsonl"))
    if not files:
        print("нет data/neutral_dialogues/*.jsonl — пропуск"); return
    print(f"=== НЕЙТРАЛЬНЫЕ ДИАЛОГИ (длина: {unit}) ===")
    for f in files:
        lang = os.path.basename(f).split(".")[0]
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        texts = [r["dialogue"] for r in rows]
        lens = [ntoks(t) for t in texts]
        code = sum(1 for t in texts if "```" in t)
        exch = [t.count("Assistant:") for t in texts]      # реплики ассистента ≈ число обменов
        print(f"\n[{lang}] диалогов: {len(rows)}")
        summarize(lens, "длина")
        print(f"  обменов        : среднее={st.mean(exch):.1f} мин={min(exch)} макс={max(exch)}")
        cf = code / len(rows)
        print(f"  с кодом (```)  : {code}/{len(rows)} = {cf:.0%}  "
              f"{'выше 1/3 — подкрутить промпт' if cf > CODE_WATCH else 'ok'}")
        crit = sum(1 for L in lens if L < MIN_TOKENS)
        short = sum(1 for L in lens if L < D6_FLOOR)
        if crit:  print(f"  КРИТИЧНО короче {MIN_TOKENS} ток.: {crit} (нечего mean-pool'ить с 50)")
        if short: print(f"  короче пола D6 ({D6_FLOOR} ток.): {short} (тонко, можно регенерить)")


def qc_stimuli():
    files = sorted(glob.glob("data/neg_control_stimuli/*/*.jsonl"))
    if not files:
        return
    print(f"\n=== СТИМУЛЫ НЕГ-КОНТРОЛЯ (длина: {unit}) ===")
    by_lang = {}
    for f in files:
        lang = f.split(os.sep)[-2]
        for l in open(f, encoding="utf-8"):
            by_lang.setdefault(lang, []).append(ntoks(json.loads(l)["text"]))
    for lang, lens in sorted(by_lang.items()):
        print(f"\n[{lang}] стимулов: {len(lens)}")
        summarize(lens, "длина")
        crit = sum(1 for L in lens if L < MIN_TOKENS)
        if crit: print(f"  КРИТИЧНО короче {MIN_TOKENS} ток.: {crit}")


if __name__ == "__main__":
    qc_dialogues()
    qc_stimuli()
