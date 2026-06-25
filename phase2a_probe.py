"""Фаза 2a — полный зонд токенизатора (T1/T4). GPU не нужен, только токенизаторы.

Закрывает три пункта плана (§Фаза 2a, строки 712–723):
  1) enable_thinking=False + assert: оба generation prompt заканчиваются
     '<|im_start|>assistant\n<think>\n\n</think>\n\n';
  2) по-модельные позиции измерения эксп. 6:
       primary    — последний токен промпта (аналог токена-двоеточия Anthropic),
       robustness — '\n' сразу после '<|im_start|>assistant' (граничный токен v1);
  3) ДИФ полной последовательности токенов чат-шаблона на 3 примерах сообщений —
     граница стабильна, но СЕРЕДИНА шаблона может различаться (это и объясняет, почему
     primary_pos у моделей разный: 15 vs 14). Сравниваем СТРОКИ токенов (а не ID:
     ID сдвинуты на 1 — T4 — и сравнивать их между моделями бессмысленно).

T4: im_start_id Qwen3 (151644) численно == eos_id T-lite (151644). Константы по-модельно,
никогда не переиспользуются между моделями.

Выход: results/tokenizer_probe.json  +  читаемый диф в stdout.
Запуск:  python phase2a_probe.py
"""
import json, os
from transformers import AutoTokenizer

REPOS = {"qwen3_8b": "Qwen/Qwen3-8B", "t_lite": "t-tech/T-lite-it-2.1"}
SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
ASSISTANT_HEAD = "<|im_start|>assistant\n"          # до '\n' робастной позиции включительно

# 3 примера сообщений (план §2a): одиночный user, system+user, многоходовой
EXAMPLES = [
    [{"role": "user", "content": "Привет!"}],
    [{"role": "system", "content": "You are a helpful assistant."},
     {"role": "user", "content": "Hello"}],
    [{"role": "user", "content": "2+2?"},
     {"role": "assistant", "content": "4"},
     {"role": "user", "content": "А 3+3?"}],
]


def probe_consts(tok, repo):
    gen = tok.apply_chat_template(EXAMPLES[0], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False)
    assert gen.endswith(SUFFIX), f"{repo}: generation prompt не заканчивается SUFFIX — СТОП (T1)"
    ids = tok(gen, add_special_tokens=False)["input_ids"]
    head = gen.split(ASSISTANT_HEAD)[0] + ASSISTANT_HEAD     # '...<|im_start|>assistant\n'
    robustness_pos = len(tok(head, add_special_tokens=False)["input_ids"]) - 1
    return {
        "primary_pos": len(ids) - 1,                         # последний токен промпта
        "robustness_pos": robustness_pos,                    # '\n' после '<|im_start|>assistant'
        "im_start_id": tok.convert_tokens_to_ids("<|im_start|>"),
        "eos_id": tok.eos_token_id,
        "gen_prompt_n_tokens": len(ids),
    }


def template_diff():
    """Сравнить СТРОКИ токенов чат-шаблона между моделями на 3 примерах."""
    toks = {k: AutoTokenizer.from_pretrained(r) for k, r in REPOS.items()}
    out = []
    for i, msgs in enumerate(EXAMPLES):
        seqs = {}
        for k, tk in toks.items():
            text = tk.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
            ids = tk(text, add_special_tokens=False)["input_ids"]
            seqs[k] = tk.convert_ids_to_tokens(ids)
        a, b = seqs["qwen3_8b"], seqs["t_lite"]
        identical = a == b
        first_diff = None
        if not identical:
            for j in range(min(len(a), len(b))):
                if a[j] != b[j]:
                    first_diff = j
                    break
            if first_diff is None:
                first_diff = min(len(a), len(b))             # один — префикс другого
        out.append({"example": i, "n_qwen3_8b": len(a), "n_t_lite": len(b),
                    "identical_token_strings": identical, "first_diff_index": first_diff,
                    "tokens_qwen3_8b": a, "tokens_t_lite": b})
    return out


def show_diff(d):
    print(f"\n--- пример {d['example']}: токенов Qwen3={d['n_qwen3_8b']}  T-lite={d['n_t_lite']}  "
          f"{'ИДЕНТИЧНЫ' if d['identical_token_strings'] else 'РАЗЛИЧАЮТСЯ'} ---")
    if d["identical_token_strings"]:
        return
    j = d["first_diff_index"]
    lo, hi = max(0, j - 2), j + 3
    print(f"  первое расхождение на индексе {j}; контекст [{lo}:{hi}]:")
    print(f"    Qwen3 : {d['tokens_qwen3_8b'][lo:hi]}")
    print(f"    T-lite: {d['tokens_t_lite'][lo:hi]}")


def main():
    report = {"consts": {}, "template_diff": []}
    print("=== Фаза 2a — по-модельные константы (T1/T4) ===")
    for key, repo in REPOS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        c = probe_consts(tok, repo)
        report["consts"][key] = c
        print(f"  [{key}] primary_pos={c['primary_pos']} robustness_pos={c['robustness_pos']} "
              f"im_start_id={c['im_start_id']} eos_id={c['eos_id']} (gen={c['gen_prompt_n_tokens']} ток.)")
    print("\nT4: ID между моделями сдвинуты на 1 (im_start_id Qwen3 == eos_id T-lite = 151644). "
          "Константы по-модельно, не смешивать.")

    print("\n=== Диф полной последовательности токенов шаблона (3 примера) ===")
    report["template_diff"] = template_diff()
    for d in report["template_diff"]:
        show_diff(d)

    os.makedirs("results", exist_ok=True)
    json.dump(report, open("results/tokenizer_probe.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\nЗонд 2a сохранён → results/tokenizer_probe.json")
    print("   primary_pos/robustness_pos фиксированы по-модельно для эксп. 6; диф показывает, "
          "ГДЕ середина шаблонов различается (источник разницы primary_pos 15 vs 14).")


if __name__ == "__main__":
    main()
