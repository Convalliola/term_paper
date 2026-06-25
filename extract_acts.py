"""Фаза 2 — массовая экстракция активаций (2a зонд токенизатора + 2b/2c mean-pool).

Повторяет пилот 1d (test.ipynb) ОДИН-в-ОДИН по методу измерения:
  • plain transformers, output_hidden_states[L]  (L=24 — это hidden_states[24], как в пилоте,
    НЕ model.layers[24]; на этом индексе и выбран слой в Фазе 1d);
  • каждый текст рендерим как user-сообщение (add_generation_prompt=False, enable_thinking=False);
  • вектор = среднее по токенам [PREFIX_LEN+50 : n_tok−SUFFIX_LEN]  (mean-pool с 50-го токена истории).

Масштаб против пилота: 2 модели × 3 языка × 3 класса стимулов
  emotion     — 25 эмоций × ~125 историй   (data/generated_stories_clean.json)
  neg_control — 12 концептов × 30 стимулов  (data/neg_control_stimuli/{lang}/{id}.jsonl)
  neutral     — 1 набор × 125 диалогов      (data/neutral_dialogues/{lang}.jsonl)

L5 (план §Фаза 2c): полный корпус извлекаем ТОЛЬКО на основном слое (24); полоса {24,28,32}
извлекается позже только для промптов эксп. 6 — не здесь.

T4 (план §2): ID спец-токенов между моделями сдвинуты на 1 (im_start_id Qwen3 == eos_id T-lite).
Константы токенизатора хранятся ПО-МОДЕЛЬНО и никогда не переиспользуются между моделями.

Выход: activations/{model}/{lang}/{class}/{name}.npy  (float32, shape (n, 4096)) + manifest.json.
Резюмируемо: уже существующие .npy пропускаются — потеря инстанса стоит минут, не часов.

Запуск:
  python extract_acts.py --probe-only          # только Фаза 2a (зонд + ассерты), без модели на GPU
  python extract_acts.py                        # обе модели, все языки/классы
  python extract_acts.py --model qwen3_8b       # одна модель (если жмёт VRAM — гонять по очереди)
  python extract_acts.py --classes emotion      # только истории
"""
import argparse, glob, json, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:                                    # прогресс-бар; мягкий фолбэк, если tqdm не стоит
    from tqdm.auto import tqdm
except Exception:
    class tqdm:                         # минимальная заглушка с тем же интерфейсом
        def __init__(self, total=None, **k): self.total = total
        def update(self, n=1): pass
        def set_postfix_str(self, s): pass
        def close(self): pass
        @staticmethod
        def write(s): print(s)

# ── КОНФИГ ───────────────────────────────────────────────────────────────────
MODELS = {"qwen3_8b": "Qwen/Qwen3-8B", "t_lite": "t-tech/T-lite-it-2.1"}
LANGS  = ["en", "ru", "zh"]
CLASSES = ["emotion", "neg_control", "neutral"]
TOKEN_OFFSET = 50                      # mean-pool с 50-го токена контента (как у Anthropic / пилот 1d)
SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"   # T1: ожидаемый хвост generation prompt
_MARKER = ""                      # символа нет в шаблоне — режем точный префикс/суффикс контента

DATA = "data"
OUT  = "activations"


def main_layer() -> int:
    """Основной слой из Фазы 1d. Падаем на 24, если файла нет рядом."""
    for p in ("layer_choice.json", "layer_choice_pylot/layer_choice.json"):
        if os.path.exists(p):
            return int(json.load(open(p))["best_layer"])
    return 24


# ── ДАННЫЕ ───────────────────────────────────────────────────────────────────
def _ordered_prefixes(stories, lang):
    seen, out = set(), []
    for k in stories[lang]:
        p = k.split(" | ")[0]
        if p not in seen:
            seen.add(p); out.append(p)
    return out


def emotion_texts(lang):
    """{emotion_id: [тексты]}. Ключи историй ru/zh — переведённые (и склонённые) имена эмоций,
    поэтому id восстанавливаем по ПОРЯДКУ вставки (тот же вложенный цикл генерации на всех языках).
    Сверяем порядок там, где можем (en==id, zh==gloss) — это страхует ru-выравнивание по позиции."""
    stories = json.load(open(f"{DATA}/generated_stories_clean.json", encoding="utf-8"))
    emos = json.load(open(f"{DATA}/emotions.json", encoding="utf-8"))
    ids = [e["id"] for e in emos]
    pref = _ordered_prefixes(stories, lang)
    assert len(pref) == len(ids) == 25, f"{lang}: ждём 25 эмоций, получили {len(pref)}"
    if lang == "en":
        assert pref == ids, "en: порядок ключей разошёлся с emotions.json — СТОП"
    if lang == "zh":
        assert pref == [e["zh"] for e in emos], "zh: порядок ключей разошёлся — СТОП"
    pref2id = dict(zip(pref, ids))                       # позиционное соответствие
    out = {e: [] for e in ids}
    for k, texts in stories[lang].items():
        out[pref2id[k.split(" | ")[0]]].extend(texts)
    return out


def neg_control_texts(lang):
    out = {}
    for f in sorted(glob.glob(f"{DATA}/neg_control_stimuli/{lang}/*.jsonl")):
        cid = os.path.basename(f)[:-6]
        out[cid] = [json.loads(l)["text"] for l in open(f, encoding="utf-8")]
    return out


def neutral_texts(lang):
    rows = [json.loads(l) for l in open(f"{DATA}/neutral_dialogues/{lang}.jsonl", encoding="utf-8")]
    return {"neutral": [r["dialogue"] for r in rows]}


LOADERS = {"emotion": emotion_texts, "neg_control": neg_control_texts, "neutral": neutral_texts}


# ── ФАЗА 2a: ПО-МОДЕЛЬНЫЕ КОНСТАНТЫ ТОКЕНИЗАТОРА ─────────────────────────────
def probe(tok, repo):
    """Считаем границы контента (mean-pool) + позицию измерения эксп. 6, по-модельно (T4)."""
    # generation prompt — для ассерта T1 и primary_pos (эксп. 6, понадобится позже)
    gen = tok.apply_chat_template([{"role": "user", "content": "Привет!"}],
                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert gen.endswith(SUFFIX), f"{repo}: шаблон не заканчивается ожидаемым SUFFIX — СТОП, разбираться (T1)"
    gen_ids = tok(gen, add_special_tokens=False)["input_ids"]

    # документ (user-сообщение) — для границ mean-pool историй/стимулов/диалогов
    doc = tok.apply_chat_template([{"role": "user", "content": _MARKER}],
                                  tokenize=False, add_generation_prompt=False, enable_thinking=False)
    pre, suf = doc.split(_MARKER)
    c = {
        "prefix_len": len(tok(pre, add_special_tokens=False)["input_ids"]),
        "suffix_len": len(tok(suf, add_special_tokens=False)["input_ids"]),
        "primary_pos": len(gen_ids) - 1,                       # эксп. 6: последний токен промпта
        "im_start_id": tok.convert_tokens_to_ids("<|im_start|>"),
        "eos_id": tok.eos_token_id,
        "vocab_size": tok.vocab_size,
    }
    print(f"  [{repo}] prefix_len={c['prefix_len']} suffix_len={c['suffix_len']} "
          f"primary_pos={c['primary_pos']} im_start_id={c['im_start_id']} eos_id={c['eos_id']} "
          f"vocab={c['vocab_size']}")
    return c


# ── ФАЗА 2b: ИЗВЛЕЧЕНИЕ ОДНОГО ВЕКТОРА (mean-pool с токена 50) ────────────────
@torch.no_grad()
def vec(model, tok, c, text, layer):
    prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                     tokenize=False, add_generation_prompt=False, enable_thinking=False)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    hs = model(**inputs, output_hidden_states=True).hidden_states   # len 37; hs[L]=выход слоя L (+1 сдвиг)
    n = inputs.input_ids.shape[1]
    start = c["prefix_len"] + TOKEN_OFFSET
    end   = n - c["suffix_len"]
    if end - start < 1:                              # вырожденно короткий — берём весь контент (D6-страховка)
        start, end = c["prefix_len"], max(c["prefix_len"] + 1, n - c["suffix_len"])
        c["_short"] = c.get("_short", 0) + 1
    return hs[layer][0, start:end, :].mean(0).float().cpu().numpy()


# ── ФАЗА 2c: ДРАЙВЕР ─────────────────────────────────────────────────────────
def run(model_keys, langs, classes, layer):
    os.makedirs(OUT, exist_ok=True)
    manifest = {"layer": layer, "token_offset": TOKEN_OFFSET, "consts": {}, "shapes": {}, "short_pool": {}}
    for mkey in model_keys:
        repo = MODELS[mkey]
        print(f"\n=== {mkey} ({repo}) ===")
        tok = AutoTokenizer.from_pretrained(repo)
        c = probe(tok, repo)                          # Фаза 2a — по-модельно, НИКОГДА не делим между моделями
        manifest["consts"][mkey] = {k: v for k, v in c.items() if not k.startswith("_")}

        # собираем работу заранее (общий бар + ETA; готовые .npy пропускаем — резюмируемость)
        jobs = []                                     # (lang, cls, name, texts, dst)
        for lang in langs:
            for cls in classes:
                for name, texts in LOADERS[cls](lang).items():
                    dst = f"{OUT}/{mkey}/{lang}/{cls}/{name}.npy"
                    if os.path.exists(dst):
                        manifest["shapes"][dst] = list(np.load(dst).shape)
                    else:
                        jobs.append((lang, cls, name, texts, dst))
        total = sum(len(j[3]) for j in jobs)
        print(f"  к извлечению: {len(jobs)} групп / {total} векторов "
              f"(готовых файлов пропущено: {len(manifest['shapes'])})")

        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        bar = tqdm(total=total, unit="vec", desc=mkey, dynamic_ncols=True, mininterval=5)
        for lang, cls, name, texts, dst in jobs:
            bar.set_postfix_str(f"{lang}/{cls}/{name}")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            vecs = []
            for t in texts:
                vecs.append(vec(model, tok, c, t, layer))
                bar.update(1)
            arr = np.stack(vecs).astype(np.float32)
            np.save(dst, arr)
            manifest["shapes"][dst] = list(arr.shape)
            tqdm.write(f"  {lang}/{cls}/{name:<16} {arr.shape}")
        bar.close()
        if c.get("_short"):
            manifest["short_pool"][mkey] = c["_short"]
            print(f"  {mkey}: вырожденно коротких текстов (взят весь контент): {c['_short']}")
        del model
        torch.cuda.empty_cache()

    json.dump(manifest, open(f"{OUT}/manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    total = sum(s[0] for s in manifest["shapes"].values())
    print(f"\nГотово. Файлов: {len(manifest['shapes'])}, векторов всего: {total}. "
          f"manifest → {OUT}/manifest.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=[*MODELS, "all"], default="all")
    ap.add_argument("--lang", choices=[*LANGS, "all"], default="all")
    ap.add_argument("--classes", nargs="+", choices=CLASSES, default=CLASSES)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--probe-only", action="store_true", help="только Фаза 2a (зонд токенизаторов)")
    a = ap.parse_args()

    layer = a.layer if a.layer is not None else main_layer()
    print(f"Основной слой: {layer}  (hidden_states[{layer}], как в пилоте 1d)")

    if a.probe_only:
        print("\n=== Фаза 2a — зонд токенизаторов ===")
        for repo in MODELS.values():
            probe(AutoTokenizer.from_pretrained(repo), repo)
        print("\nT4: ID у моделей различаются (сдвиг на 1) — это норма. "
              "im_start_id Qwen3 численно == eos_id T-lite: константы по-модельно, не смешивать.")
    else:
        mkeys = list(MODELS) if a.model == "all" else [a.model]
        langs = LANGS if a.lang == "all" else [a.lang]
        run(mkeys, langs, a.classes, layer)
