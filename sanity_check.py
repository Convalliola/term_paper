"""Фаза 0 — верификация конфигов моделей (Критика 1 §3.14). НЕ требует GPU/torch.

Сверяет hidden_size / num_hidden_layers с разделом 2 плана; печатает vocab_size и eos_token_id
(они МЕЖДУ моделями различаются — это норма: T-lite −247 слов словаря, сдвиг ID токенов T4).
Бонусом — превью проверки чат-шаблона T1 (enable_thinking=False) из Фазы 2a.

Запуск:  python sanity_check.py
"""
from transformers import AutoConfig, AutoTokenizer

EXPECTED = {"hidden_size": 4096, "num_hidden_layers": 36}    # раздел 2 плана
REPOS = ["Qwen/Qwen3-8B", "t-tech/T-lite-it-2.1"]
SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"      # T1, Фаза 2a

ok = True
for repo in REPOS:
    print(f"=== {repo} ===")
    cfg = AutoConfig.from_pretrained(repo)
    for k, v in EXPECTED.items():
        got = getattr(cfg, k, None)
        match = got == v
        ok &= match
        print(f"  {k}: {got}  (ожидалось {v})  {'OK' if match else 'НЕ СОВПАЛО'}")
    print(f"  vocab_size={cfg.vocab_size}  eos_token_id={cfg.eos_token_id}  (между моделями различаются — норма)")

    # T1 (превью для Фазы 2a): чат-шаблон с enable_thinking=False
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        text = tok.apply_chat_template(
            [{"role": "user", "content": "Привет"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        end_ok = text.endswith(SUFFIX)
        print(f"  чат-шаблон → ожидаемый суффикс: {'OK' if end_ok else 'отличается (разобрать в Фазе 2a)'}")
        if not end_ok:
            print(f"    фактический хвост: {text[-70:]!r}")
    except Exception as e:
        print(f"  чат-шаблон: пропущено ({type(e).__name__}: {e})")
    print()

print("ИТОГ:", "конфиги совпадают с планом — можно к Фазе 1d/2"
      if ok else "РАСХОЖДЕНИЕ — остановиться и обновить раздел 2 плана")
